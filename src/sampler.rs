//! Greedy, full-distribution, and nucleus sampling with a reproducible RNG.

use crate::checkpoint::invalid;
use crate::model::softmax;
use std::io;

pub(crate) struct Sampler {
    temperature: f32,
    top_p: f32,
    state: u64,
    candidates: Vec<(usize, f32)>,
}

impl Sampler {
    pub fn new(temperature: f32, top_p: f32, seed: u64) -> Self {
        // xorshift64* requires a nonzero state; make seed 0 reproducible too.
        Self {
            temperature,
            top_p,
            state: if seed == 0 { u64::MAX } else { seed },
            candidates: Vec::new(),
        }
    }

    fn random(&mut self) -> f32 {
        self.state ^= self.state >> 12;
        self.state ^= self.state << 25;
        self.state ^= self.state >> 27;
        let high = self.state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40;
        high as f32 / 16_777_216.0
    }

    pub fn next(&mut self, logits: &mut [f32]) -> io::Result<usize> {
        if logits.is_empty() || logits.iter().any(|x| !x.is_finite()) {
            return Err(invalid("model produced empty or non-finite logits"));
        }
        if self.temperature == 0.0 {
            let mut best = 0;
            for (i, &value) in logits.iter().enumerate().skip(1) {
                if value > logits[best] {
                    best = i;
                }
            }
            return Ok(best);
        }

        softmax(logits, self.temperature);
        let coin = self.random();
        if self.top_p <= 0.0 || self.top_p >= 1.0 || logits.len() == 1 {
            return Ok(draw(logits.iter().copied().enumerate(), coin));
        }

        // Tokens below this bound cannot be needed to reach the nucleus mass.
        let cutoff = (1.0 - self.top_p) / (logits.len() - 1) as f32;
        self.candidates.clear();
        self.candidates.extend(
            logits
                .iter()
                .copied()
                .enumerate()
                .filter(|&(_, p)| p >= cutoff),
        );
        if self.candidates.is_empty() {
            return Ok(draw(logits.iter().copied().enumerate(), coin));
        }
        self.candidates
            .sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let mut mass = 0.0;
        let mut end = 0;
        for &(_, p) in &self.candidates {
            mass += p;
            end += 1;
            if mass > self.top_p {
                break;
            }
        }
        Ok(draw(self.candidates[..end].iter().copied(), coin * mass))
    }
}

fn draw(probabilities: impl Iterator<Item = (usize, f32)>, coin: f32) -> usize {
    let mut sum = 0.0;
    let mut last = 0;
    for (i, p) in probabilities {
        if p > 0.0 {
            last = i;
        }
        sum += p;
        if coin < sum {
            return i;
        }
    }
    last // absorb rounding error without selecting a zero-probability token
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_breaks_ties_by_token_order() {
        let mut sampler = Sampler::new(0.0, 0.9, 42);
        assert_eq!(sampler.next(&mut [1.0, 3.0, 3.0]).unwrap(), 1);
        assert!(sampler.next(&mut [f32::NAN]).is_err());
    }

    #[test]
    fn nucleus_filters_tail_and_seed_repeats() {
        let mut sampler = Sampler::new(1.0, 0.9, 42);
        for _ in 0..20 {
            assert_eq!(sampler.next(&mut [-10.0, 10.0, 0.0]).unwrap(), 1);
        }
        let sequence = |seed| {
            let mut sampler = Sampler::new(1.0, 0.0, seed);
            (0..32)
                .map(|_| sampler.next(&mut [0.0; 8]).unwrap())
                .collect::<Vec<_>>()
        };
        assert_eq!(sequence(0), sequence(0));
        assert_ne!(sequence(0), sequence(1));
    }
}
