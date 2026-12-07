//! Single-sequence Llama 2 forward pass, with reusable activations and a KV cache.

use crate::checkpoint::{Checkpoint, Config, invalid, product};
use std::io;

fn dot(x: &[f32], y: &[f32]) -> f32 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

fn matvec(out: &mut [f32], x: &[f32], weights: &[f32]) {
    debug_assert_eq!(weights.len(), out.len() * x.len());
    for (val, row) in out.iter_mut().zip(weights.chunks_exact(x.len())) {
        *val = dot(x, row);
    }
}

fn rmsnorm(out: &mut [f32], x: &[f32], weights: &[f32]) {
    let scale = (dot(x, x) / x.len() as f32 + 1e-5).sqrt().recip();
    for ((val, x), weight) in out.iter_mut().zip(x).zip(weights) {
        *val = weight * (scale * x);
    }
}

fn add(x: &mut [f32], y: &[f32]) {
    for (x, y) in x.iter_mut().zip(y) {
        *x += y;
    }
}

fn rotary(x: &mut [f32], rotation: &[(f32, f32)]) {
    for (pair, &(sin, cos)) in x.chunks_exact_mut(2).zip(rotation.iter().cycle()) {
        let (a, b) = (pair[0], pair[1]);
        pair[0] = a * cos - b * sin;
        pair[1] = a * sin + b * cos;
    }
}

pub(crate) fn softmax(values: &mut [f32], temperature: f32) {
    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for x in values.iter_mut() {
        *x = ((*x - max) / temperature).exp();
        sum += *x;
    }
    for x in values {
        *x /= sum;
    }
}

fn zeros(len: usize) -> io::Result<Vec<f32>> {
    let mut buffer = Vec::new();
    buffer.try_reserve_exact(len).map_err(io::Error::other)?;
    buffer.resize(len, 0.0);
    Ok(buffer)
}

pub(crate) struct Inference<'a> {
    checkpoint: &'a Checkpoint,
    pos: usize,
    capacity: usize,
    x: Vec<f32>,
    branch: Vec<f32>,
    projected: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    query: Vec<f32>,
    keys: Vec<f32>,
    values: Vec<f32>,
    scores: Vec<f32>,
    logits: Vec<f32>,
    rotary_frequency: Vec<f32>,
    rotation: Vec<(f32, f32)>,
}

impl<'a> Inference<'a> {
    pub fn new(checkpoint: &'a Checkpoint, capacity: usize) -> io::Result<Self> {
        let cfg = checkpoint.config;
        if capacity == 0 || capacity > cfg.context {
            return Err(invalid(
                "KV cache capacity is outside the checkpoint context",
            ));
        }
        let cache_len = product(&[cfg.layers, capacity, cfg.kv_dim()])?;
        let head_size = cfg.head_size();
        Ok(Self {
            checkpoint,
            pos: 0,
            capacity,
            x: zeros(cfg.dim)?,
            branch: zeros(cfg.dim)?,
            projected: zeros(cfg.dim)?,
            gate: zeros(cfg.hidden)?,
            up: zeros(cfg.hidden)?,
            query: zeros(cfg.dim)?,
            keys: zeros(cache_len)?,
            values: zeros(cache_len)?,
            scores: zeros(capacity)?,
            logits: zeros(cfg.vocab)?,
            rotary_frequency: (0..head_size)
                .step_by(2)
                .map(|i| 10_000_f32.powf(i as f32 / head_size as f32).recip())
                .collect(),
            rotation: vec![(0.0, 1.0); head_size / 2],
        })
    }

    /// Advance one position. `prefill` callers can skip the vocabulary projection.
    pub fn step(&mut self, token: usize, project_logits: bool) -> io::Result<&mut [f32]> {
        let model = self.checkpoint;
        let Config {
            dim,
            layers,
            heads,
            kv_heads,
            vocab,
            ..
        } = model.config;
        let w = &model.layout;
        let pos = self.pos;
        if token >= vocab || pos >= self.capacity {
            return Err(invalid("token or position is outside the model bounds"));
        }
        let kv = model.config.kv_dim();
        let head_size = model.config.head_size();
        let queries_per_kv = heads / kv_heads;
        let score_scale = (head_size as f32).sqrt();
        self.x
            .copy_from_slice(&model.tensor(&w.embedding)[token * dim..][..dim]);
        for (angle, &freq) in self.rotation.iter_mut().zip(&self.rotary_frequency) {
            *angle = (pos as f32 * freq).sin_cos();
        }

        for layer in 0..layers {
            let kv_start = layer * self.capacity * kv;
            let kv_current = kv_start + pos * kv;
            rmsnorm(
                &mut self.branch,
                &self.x,
                model.layer(&w.attention_norm, layer),
            );
            matvec(&mut self.query, &self.branch, model.layer(&w.query, layer));
            let new_keys = &mut self.keys[kv_current..][..kv];
            matvec(new_keys, &self.branch, model.layer(&w.key, layer));
            matvec(
                &mut self.values[kv_current..][..kv],
                &self.branch,
                model.layer(&w.value, layer),
            );
            rotary(&mut self.query, &self.rotation);
            rotary(new_keys, &self.rotation);

            // Causality is implicit: only positions 0..=pos are present in these slices.
            let keys = &self.keys[kv_start..kv_current + kv];
            let values = &self.values[kv_start..kv_current + kv];
            let scores = &mut self.scores[..=pos];
            for (head, (query, output)) in self
                .query
                .chunks_exact(head_size)
                .zip(self.branch.chunks_exact_mut(head_size))
                .enumerate()
            {
                let kv_head = (head / queries_per_kv) * head_size;
                for (score, key) in scores.iter_mut().zip(keys.chunks_exact(kv)) {
                    *score = dot(query, &key[kv_head..][..head_size]) / score_scale;
                }
                softmax(scores, 1.0);
                output.fill(0.0);
                for (&score, value) in scores.iter().zip(values.chunks_exact(kv)) {
                    for (x, v) in output.iter_mut().zip(&value[kv_head..][..head_size]) {
                        *x += score * v;
                    }
                }
            }
            matvec(
                &mut self.projected,
                &self.branch,
                model.layer(&w.attention_out, layer),
            );
            add(&mut self.x, &self.projected);

            rmsnorm(&mut self.branch, &self.x, model.layer(&w.ffn_norm, layer));
            matvec(&mut self.gate, &self.branch, model.layer(&w.gate, layer));
            matvec(&mut self.up, &self.branch, model.layer(&w.up, layer));
            for (gate, up) in self.gate.iter_mut().zip(&self.up) {
                *gate *= (1.0 + (-*gate).exp()).recip(); // SiLU
                *gate *= up;
            }
            matvec(&mut self.branch, &self.gate, model.layer(&w.down, layer));
            add(&mut self.x, &self.branch);
        }

        self.pos += 1;
        if !project_logits {
            return Ok(&mut []);
        }
        rmsnorm(&mut self.branch, &self.x, model.tensor(&w.final_norm));
        matvec(&mut self.logits, &self.branch, model.tensor(&w.classifier));
        Ok(&mut self.logits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn softmax_survives_large_logits_and_tiny_temperature() {
        let mut scores = [10_000.0, 10_000.0, -10_000.0];
        softmax(&mut scores, f32::MIN_POSITIVE);
        assert_eq!(scores, [0.5, 0.5, 0.0]);
    }

    #[test]
    fn rotates_pairs_independently_in_each_head() {
        let mut data = [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        rotary(&mut data, &[(1.0, 0.0), (0.0, 1.0)]);
        assert_eq!(data, [-3.0, 2.0, 4.0, 5.0, -7.0, 6.0, 8.0, 9.0]);
    }
}
