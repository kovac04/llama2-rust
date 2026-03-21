// Inference for Llama-2 Transformer model in pure Rust
// Direct translation of Karpathy's run.c

#![allow(unused_assignments)]

use std::env;
use std::fs::File;
use std::io::{self, BufRead, Read, Write};
use std::time::Instant;

// ----------------------------------------------------------------------------
// Transformer model

struct Config {
    dim: usize,        // transformer dimension
    hidden_dim: usize, // for ffn layers
    n_layers: usize,   // number of layers
    n_heads: usize,    // number of query heads
    n_kv_heads: usize, // number of key/value heads (can be < query heads because of multiquery)
    vocab_size: usize, // vocabulary size, usually 256 (byte-level)
    seq_len: usize,    // max sequence length
}

struct TransformerWeights<'a> {
    // token embedding table
    token_embedding_table: &'a [f32], // (vocab_size, dim)
    // weights for rmsnorms
    rms_att_weight: &'a [f32], // (layer, dim)
    rms_ffn_weight: &'a [f32], // (layer, dim)
    // weights for matmuls. note dim == n_heads * head_size
    wq: &'a [f32], // (layer, dim, n_heads * head_size)
    wk: &'a [f32], // (layer, dim, n_kv_heads * head_size)
    wv: &'a [f32], // (layer, dim, n_kv_heads * head_size)
    wo: &'a [f32], // (layer, n_heads * head_size, dim)
    // weights for ffn
    w1: &'a [f32], // (layer, hidden_dim, dim)
    w2: &'a [f32], // (layer, dim, hidden_dim)
    w3: &'a [f32], // (layer, hidden_dim, dim)
    // final rmsnorm
    rms_final_weight: &'a [f32], // (dim,)
    // (optional) classifier weights for the logits, on the last layer
    wcls: &'a [f32],
}

struct RunState {
    // current wave of activations
    x: Vec<f32>,      // activation at current time stamp (dim,)
    xb: Vec<f32>,     // same, but inside a residual branch (dim,)
    xb2: Vec<f32>,    // an additional buffer just for convenience (dim,)
    hb: Vec<f32>,     // buffer for hidden dimension in the ffn (hidden_dim,)
    hb2: Vec<f32>,    // buffer for hidden dimension in the ffn (hidden_dim,)
    q: Vec<f32>,      // query (dim,)
    att: Vec<f32>,    // buffer for scores/attention values (n_heads, seq_len)
    logits: Vec<f32>, // output logits
    // kv cache
    key_cache: Vec<f32>,   // (layer, seq_len, kv_dim)
    value_cache: Vec<f32>, // (layer, seq_len, kv_dim)
}

struct Transformer<'a> {
    config: Config,
    weights: TransformerWeights<'a>,
    state: RunState,
}

fn read_config(data: &[u8]) -> Config {
    // first 28 bytes are 7 i32s
    let read_i32 = |offset: usize| -> i32 {
        i32::from_le_bytes([
            data[offset],
            data[offset + 1],
            data[offset + 2],
            data[offset + 3],
        ])
    };
    let dim = read_i32(0);
    let hidden_dim = read_i32(4);
    let n_layers = read_i32(8);
    let n_heads = read_i32(12);
    let n_kv_heads = read_i32(16);
    let vocab_size_raw = read_i32(20);
    let seq_len = read_i32(24);

    // negative vocab size is hacky way of signaling unshared weights
    let vocab_size = vocab_size_raw.unsigned_abs() as usize;

    Config {
        dim: dim as usize,
        hidden_dim: hidden_dim as usize,
        n_layers: n_layers as usize,
        n_heads: n_heads as usize,
        n_kv_heads: n_kv_heads as usize,
        vocab_size,
        seq_len: seq_len as usize,
    }
}

/// Reinterpret a &[u8] (aligned to f32) as a &[f32].
/// The checkpoint data is read entirely into a Vec<u8> then cast.
fn bytes_to_f32_slice(data: &[u8]) -> &[f32] {
    // Safety: the data from the checkpoint file is a sequence of little-endian f32s.
    // We ensure the slice length is a multiple of 4.
    let len = data.len() / 4;
    unsafe { std::slice::from_raw_parts(data.as_ptr() as *const f32, len) }
}

fn memory_map_weights<'a>(
    float_data: &'a [f32],
    config: &Config,
    shared_weights: bool,
) -> TransformerWeights<'a> {
    let head_size = config.dim / config.n_heads;
    let n_layers = config.n_layers;
    let mut offset: usize = 0;

    let token_embedding_table = &float_data[offset..offset + config.vocab_size * config.dim];
    offset += config.vocab_size * config.dim;

    let rms_att_weight = &float_data[offset..offset + n_layers * config.dim];
    offset += n_layers * config.dim;

    let wq = &float_data[offset..offset + n_layers * config.dim * (config.n_heads * head_size)];
    offset += n_layers * config.dim * (config.n_heads * head_size);

    let wk = &float_data[offset..offset + n_layers * config.dim * (config.n_kv_heads * head_size)];
    offset += n_layers * config.dim * (config.n_kv_heads * head_size);

    let wv = &float_data[offset..offset + n_layers * config.dim * (config.n_kv_heads * head_size)];
    offset += n_layers * config.dim * (config.n_kv_heads * head_size);

    let wo = &float_data[offset..offset + n_layers * (config.n_heads * head_size) * config.dim];
    offset += n_layers * (config.n_heads * head_size) * config.dim;

    let rms_ffn_weight = &float_data[offset..offset + n_layers * config.dim];
    offset += n_layers * config.dim;

    let w1 = &float_data[offset..offset + n_layers * config.dim * config.hidden_dim];
    offset += n_layers * config.dim * config.hidden_dim;

    let w2 = &float_data[offset..offset + n_layers * config.hidden_dim * config.dim];
    offset += n_layers * config.hidden_dim * config.dim;

    let w3 = &float_data[offset..offset + n_layers * config.dim * config.hidden_dim];
    offset += n_layers * config.dim * config.hidden_dim;

    let rms_final_weight = &float_data[offset..offset + config.dim];
    offset += config.dim;

    // skip what used to be freq_cis_real and freq_cis_imag (for RoPE)
    offset += config.seq_len * head_size / 2; // freq_cis_real
    offset += config.seq_len * head_size / 2; // freq_cis_imag

    let wcls = if shared_weights {
        token_embedding_table
    } else {
        &float_data[offset..]
    };

    TransformerWeights {
        token_embedding_table,
        rms_att_weight,
        rms_ffn_weight,
        wq,
        wk,
        wv,
        wo,
        w1,
        w2,
        w3,
        rms_final_weight,
        wcls,
    }
}

fn build_run_state(config: &Config) -> RunState {
    let kv_dim = (config.dim * config.n_kv_heads) / config.n_heads;
    RunState {
        x: vec![0.0; config.dim],
        xb: vec![0.0; config.dim],
        xb2: vec![0.0; config.dim],
        hb: vec![0.0; config.hidden_dim],
        hb2: vec![0.0; config.hidden_dim],
        q: vec![0.0; config.dim],
        att: vec![0.0; config.n_heads * config.seq_len],
        logits: vec![0.0; config.vocab_size],
        key_cache: vec![0.0; config.n_layers * config.seq_len * kv_dim],
        value_cache: vec![0.0; config.n_layers * config.seq_len * kv_dim],
    }
}

// ----------------------------------------------------------------------------
// neural net blocks; the dynamics of the Transformer

fn rmsnorm(o: &mut [f32], x: &[f32], weight: &[f32], size: usize) {
    // calculate sum of squares
    let mut ss: f32 = 0.0;
    for j in 0..size {
        ss += x[j] * x[j];
    }
    ss /= size as f32;
    ss += 1e-5;
    ss = 1.0 / ss.sqrt();
    // normalize and scale
    for j in 0..size {
        o[j] = weight[j] * (ss * x[j]);
    }
}

fn softmax(x: &mut [f32], size: usize) {
    // find max value (for numerical stability)
    let mut max_val = x[0];
    for i in 1..size {
        if x[i] > max_val {
            max_val = x[i];
        }
    }
    // exp and sum
    let mut sum: f32 = 0.0;
    for i in 0..size {
        x[i] = (x[i] - max_val).exp();
        sum += x[i];
    }
    // normalize
    for i in 0..size {
        x[i] /= sum;
    }
}

fn matmul(xout: &mut [f32], x: &[f32], w: &[f32], n: usize, d: usize) {
    // W (d,n) @ x (n,) -> xout (d,)
    for i in 0..d {
        let mut val: f32 = 0.0;
        for j in 0..n {
            val += w[i * n + j] * x[j];
        }
        xout[i] = val;
    }
}

fn forward(transformer: &mut Transformer, token: usize, pos: usize) {
    // a few convenience variables
    let dim = transformer.config.dim;
    let kv_dim =
        (transformer.config.dim * transformer.config.n_kv_heads) / transformer.config.n_heads;
    let kv_mul = transformer.config.n_heads / transformer.config.n_kv_heads;
    let hidden_dim = transformer.config.hidden_dim;
    let head_size = dim / transformer.config.n_heads;
    let n_layers = transformer.config.n_layers;
    let n_heads = transformer.config.n_heads;
    let seq_len = transformer.config.seq_len;

    // copy the token embedding into x
    let emb_offset = token * dim;
    transformer.state.x[..dim]
        .copy_from_slice(&transformer.weights.token_embedding_table[emb_offset..emb_offset + dim]);

    // forward all the layers
    for l in 0..n_layers {
        // attention rmsnorm
        // Need to borrow x immutably for rmsnorm input, write to xb
        // We use a temp copy to avoid aliasing issues
        let x_copy: Vec<f32> = transformer.state.x[..dim].to_vec();
        rmsnorm(
            &mut transformer.state.xb,
            &x_copy,
            &transformer.weights.rms_att_weight[l * dim..(l + 1) * dim],
            dim,
        );

        // kv cache layer offset
        let loff = l * seq_len * kv_dim;

        // qkv matmuls for this position
        matmul(
            &mut transformer.state.q,
            &transformer.state.xb,
            &transformer.weights.wq[l * dim * dim..],
            dim,
            dim,
        );

        // k and v go directly into the kv cache at the right position
        // We need temporary buffers since we can't borrow state mutably twice
        let mut k_temp = vec![0.0f32; kv_dim];
        let mut v_temp = vec![0.0f32; kv_dim];
        matmul(
            &mut k_temp,
            &transformer.state.xb,
            &transformer.weights.wk[l * dim * kv_dim..],
            dim,
            kv_dim,
        );
        matmul(
            &mut v_temp,
            &transformer.state.xb,
            &transformer.weights.wv[l * dim * kv_dim..],
            dim,
            kv_dim,
        );

        // Store k and v into the cache
        let cache_offset = loff + pos * kv_dim;
        transformer.state.key_cache[cache_offset..cache_offset + kv_dim].copy_from_slice(&k_temp);
        transformer.state.value_cache[cache_offset..cache_offset + kv_dim].copy_from_slice(&v_temp);

        // RoPE relative positional encoding: complex-valued rotate q and k in each head
        {
            let q = &mut transformer.state.q;
            let key_cache = &mut transformer.state.key_cache;
            for i in (0..dim).step_by(2) {
                let head_dim = i % head_size;
                let freq = 1.0f32 / (10000.0f32).powf(head_dim as f32 / head_size as f32);
                let val = pos as f32 * freq;
                let fcr = val.cos();
                let fci = val.sin();
                let rotn = if i < kv_dim { 2 } else { 1 }; // 2 = q & k, 1 = q only
                for v in 0..rotn {
                    if v == 0 {
                        let v0 = q[i];
                        let v1 = q[i + 1];
                        q[i] = v0 * fcr - v1 * fci;
                        q[i + 1] = v0 * fci + v1 * fcr;
                    } else {
                        let ci = cache_offset + i;
                        let v0 = key_cache[ci];
                        let v1 = key_cache[ci + 1];
                        key_cache[ci] = v0 * fcr - v1 * fci;
                        key_cache[ci + 1] = v0 * fci + v1 * fcr;
                    }
                }
            }
        }

        // multihead attention. iterate over all heads
        for h in 0..n_heads {
            let q_offset = h * head_size;
            let att_offset = h * seq_len;
            // iterate over all timesteps, including the current one
            for t in 0..=pos {
                let k_offset = loff + t * kv_dim + (h / kv_mul) * head_size;
                let mut score: f32 = 0.0;
                for i in 0..head_size {
                    score += transformer.state.q[q_offset + i]
                        * transformer.state.key_cache[k_offset + i];
                }
                score /= (head_size as f32).sqrt();
                transformer.state.att[att_offset + t] = score;
            }

            // softmax the scores to get attention weights, from 0..pos inclusively
            softmax(&mut transformer.state.att[att_offset..], pos + 1);

            // weighted sum of the values, store back into xb
            let xb_offset = h * head_size;
            for i in 0..head_size {
                transformer.state.xb[xb_offset + i] = 0.0;
            }
            for t in 0..=pos {
                let v_offset = loff + t * kv_dim + (h / kv_mul) * head_size;
                let a = transformer.state.att[att_offset + t];
                for i in 0..head_size {
                    transformer.state.xb[xb_offset + i] +=
                        a * transformer.state.value_cache[v_offset + i];
                }
            }
        }

        // final matmul to get the output of the attention
        // Need xb as input, xb2 as output
        let xb_copy: Vec<f32> = transformer.state.xb[..dim].to_vec();
        matmul(
            &mut transformer.state.xb2,
            &xb_copy,
            &transformer.weights.wo[l * dim * dim..],
            dim,
            dim,
        );

        // residual connection back into x
        for i in 0..dim {
            transformer.state.x[i] += transformer.state.xb2[i];
        }

        // ffn rmsnorm
        let x_copy: Vec<f32> = transformer.state.x[..dim].to_vec();
        rmsnorm(
            &mut transformer.state.xb,
            &x_copy,
            &transformer.weights.rms_ffn_weight[l * dim..(l + 1) * dim],
            dim,
        );

        // Now for FFN in PyTorch we have: self.w2(F.silu(self.w1(x)) * self.w3(x))
        // first calculate self.w1(x) and self.w3(x)
        let xb_copy: Vec<f32> = transformer.state.xb[..dim].to_vec();
        matmul(
            &mut transformer.state.hb,
            &xb_copy,
            &transformer.weights.w1[l * dim * hidden_dim..],
            dim,
            hidden_dim,
        );
        matmul(
            &mut transformer.state.hb2,
            &xb_copy,
            &transformer.weights.w3[l * dim * hidden_dim..],
            dim,
            hidden_dim,
        );

        // SwiGLU non-linearity
        for i in 0..hidden_dim {
            let mut val = transformer.state.hb[i];
            // silu(x)=x*σ(x), where σ(x) is the logistic sigmoid
            val *= 1.0 / (1.0 + (-val).exp());
            // elementwise multiply with w3(x)
            val *= transformer.state.hb2[i];
            transformer.state.hb[i] = val;
        }

        // final matmul to get the output of the ffn
        let hb_copy: Vec<f32> = transformer.state.hb[..hidden_dim].to_vec();
        matmul(
            &mut transformer.state.xb,
            &hb_copy,
            &transformer.weights.w2[l * dim * hidden_dim..],
            hidden_dim,
            dim,
        );

        // residual connection
        for i in 0..dim {
            transformer.state.x[i] += transformer.state.xb[i];
        }
    }

    // final rmsnorm
    let x_copy: Vec<f32> = transformer.state.x[..dim].to_vec();
    rmsnorm(
        &mut transformer.state.x,
        &x_copy,
        transformer.weights.rms_final_weight,
        dim,
    );

    // classifier into logits
    let x_copy: Vec<f32> = transformer.state.x[..dim].to_vec();
    matmul(
        &mut transformer.state.logits,
        &x_copy,
        transformer.weights.wcls,
        dim,
        transformer.config.vocab_size,
    );
}

// ----------------------------------------------------------------------------
// The Byte Pair Encoding (BPE) Tokenizer that translates strings <-> tokens

struct Tokenizer {
    vocab: Vec<String>,
    vocab_scores: Vec<f32>,
    sorted_vocab: Vec<(String, usize)>, // (token_str, token_id), sorted by string
    #[allow(dead_code)]
    vocab_size: usize,
    max_token_length: u32,
    #[allow(dead_code)]
    byte_pieces: [u8; 512], // stores all single-byte strings
}

fn build_tokenizer(tokenizer_path: &str, vocab_size: usize) -> Tokenizer {
    let mut byte_pieces = [0u8; 512];
    for i in 0..256 {
        byte_pieces[i * 2] = i as u8;
        byte_pieces[i * 2 + 1] = 0;
    }

    let mut file =
        File::open(tokenizer_path).unwrap_or_else(|_| panic!("couldn't load {}", tokenizer_path));

    let mut buf4 = [0u8; 4];
    file.read_exact(&mut buf4).expect("failed read");
    let max_token_length = u32::from_le_bytes(buf4);

    let mut vocab = Vec::with_capacity(vocab_size);
    let mut vocab_scores = Vec::with_capacity(vocab_size);

    for _i in 0..vocab_size {
        // read score
        file.read_exact(&mut buf4).expect("failed read");
        let score = f32::from_le_bytes(buf4);
        vocab_scores.push(score);

        // read string length
        file.read_exact(&mut buf4).expect("failed read");
        let len = i32::from_le_bytes(buf4) as usize;

        // read string bytes
        let mut str_buf = vec![0u8; len];
        file.read_exact(&mut str_buf).expect("failed read");
        let s = String::from_utf8_lossy(&str_buf).into_owned();
        vocab.push(s);
    }

    Tokenizer {
        vocab,
        vocab_scores,
        sorted_vocab: Vec::new(), // initialized lazily
        vocab_size,
        max_token_length,
        byte_pieces,
    }
}

fn decode_token(tokenizer: &Tokenizer, prev_token: usize, token: usize) -> String {
    let mut piece = tokenizer.vocab[token].clone();
    // following BOS (1) token, sentencepiece decoder strips any leading whitespace
    if prev_token == 1 && piece.starts_with(' ') {
        piece = piece[1..].to_string();
    }
    // careful, some tokens designate raw bytes, and look like e.g. '<0x01>'
    if piece.starts_with("<0x") && piece.ends_with('>') && piece.len() == 6 {
        if let Ok(byte_val) = u8::from_str_radix(&piece[3..5], 16) {
            return String::from(byte_val as char);
        }
    }
    piece
}

fn safe_printf(piece: &str) {
    // piece might be a raw byte token, and we only want to print printable chars or whitespace
    if piece.is_empty() {
        return;
    }
    let bytes = piece.as_bytes();
    if bytes.len() == 1 {
        let b = bytes[0];
        if !(b.is_ascii_graphic() || b.is_ascii_whitespace()) {
            return; // bad byte, don't print it
        }
    }
    print!("{}", piece);
}

fn str_lookup(s: &str, sorted_vocab: &[(String, usize)]) -> Option<usize> {
    // binary search for exact match
    sorted_vocab
        .binary_search_by(|(tok, _)| tok.as_str().cmp(s))
        .ok()
        .map(|idx| sorted_vocab[idx].1)
}

fn encode(tokenizer: &mut Tokenizer, text: &str, bos: bool, eos: bool) -> Vec<usize> {
    if tokenizer.sorted_vocab.is_empty() {
        // lazily build and sort the vocabulary
        let mut sv: Vec<(String, usize)> = tokenizer
            .vocab
            .iter()
            .enumerate()
            .map(|(i, s)| (s.clone(), i))
            .collect();
        sv.sort_by(|a, b| a.0.cmp(&b.0));
        tokenizer.sorted_vocab = sv;
    }

    let mut tokens: Vec<usize> = Vec::new();

    // add optional BOS (=1) token
    if bos {
        tokens.push(1);
    }

    // add_dummy_prefix is true by default
    if !text.is_empty() {
        if let Some(dummy_prefix) = str_lookup(" ", &tokenizer.sorted_vocab) {
            tokens.push(dummy_prefix);
        }
    }

    // process the raw (UTF-8) byte sequence of the input string
    let mut str_buffer = String::new();

    for (idx, byte) in text.bytes().enumerate() {
        // reset buffer if the current byte is ASCII or a leading byte (not a continuation byte)
        if (byte & 0xC0) != 0x80 {
            str_buffer.clear();
        }

        str_buffer.push(byte as char);

        // while the next character is a continuation byte, continue appending
        let next_is_continuation = if idx + 1 < text.len() {
            (text.as_bytes()[idx + 1] & 0xC0) == 0x80
        } else {
            false
        };
        if next_is_continuation && str_buffer.len() < 4 {
            continue;
        }

        // ok we've read in a full codepoint
        if let Some(id) = str_lookup(&str_buffer, &tokenizer.sorted_vocab) {
            tokens.push(id);
        } else {
            // byte_fallback encoding: just encode each byte as a token
            // +3 is here because the first 3 vocab elements are <unk>, <s>, </s>
            for b in str_buffer.bytes() {
                tokens.push(b as usize + 3);
            }
        }
        str_buffer.clear();
    }

    // merge the best consecutive pair each iteration, according to scores in vocab_scores
    let max_len = tokenizer.max_token_length as usize;
    let mut merge_buf = String::with_capacity(max_len * 2 + 3);
    loop {
        let mut best_score: f32 = -1e10;
        let mut best_id: Option<usize> = None;
        let mut best_idx: Option<usize> = None;

        for i in 0..tokens.len().saturating_sub(1) {
            merge_buf.clear();
            merge_buf.push_str(&tokenizer.vocab[tokens[i]]);
            merge_buf.push_str(&tokenizer.vocab[tokens[i + 1]]);
            if let Some(id) = str_lookup(&merge_buf, &tokenizer.sorted_vocab) {
                if tokenizer.vocab_scores[id] > best_score {
                    best_score = tokenizer.vocab_scores[id];
                    best_id = Some(id);
                    best_idx = Some(i);
                }
            }
        }

        if best_idx.is_none() {
            break; // we couldn't find any more pairs to merge
        }

        let idx = best_idx.unwrap();
        tokens[idx] = best_id.unwrap();
        tokens.remove(idx + 1);
    }

    // add optional EOS (=2) token
    if eos {
        tokens.push(2);
    }

    tokens
}

// ----------------------------------------------------------------------------
// The Sampler, which takes logits and returns a sampled token
// sampling can be done in a few ways: greedy argmax, sampling, top-p sampling

struct ProbIndex {
    prob: f32,
    index: usize,
}

struct Sampler {
    vocab_size: usize,
    probindex: Vec<ProbIndex>,
    temperature: f32,
    topp: f32,
    rng_state: u64,
}

fn sample_argmax(probabilities: &[f32], n: usize) -> usize {
    let mut max_i = 0;
    let mut max_p = probabilities[0];
    for i in 1..n {
        if probabilities[i] > max_p {
            max_i = i;
            max_p = probabilities[i];
        }
    }
    max_i
}

fn sample_mult(probabilities: &[f32], n: usize, coin: f32) -> usize {
    // sample index from probabilities (they must sum to 1!)
    let mut cdf: f32 = 0.0;
    for i in 0..n {
        cdf += probabilities[i];
        if coin < cdf {
            return i;
        }
    }
    n - 1 // in case of rounding errors
}

fn sample_topp(
    probabilities: &[f32],
    n: usize,
    topp: f32,
    probindex: &mut Vec<ProbIndex>,
    coin: f32,
) -> usize {
    // top-p sampling (or "nucleus sampling") samples from the smallest set of
    // tokens that exceed probability topp.

    let cutoff = (1.0f32 - topp) / (n as f32 - 1.0);
    probindex.clear();
    for i in 0..n {
        if probabilities[i] >= cutoff {
            probindex.push(ProbIndex {
                prob: probabilities[i],
                index: i,
            });
        }
    }
    // sort in descending order of probability
    probindex.sort_by(|a, b| b.prob.partial_cmp(&a.prob).unwrap());

    // truncate the list where cumulative probability exceeds topp
    let mut cumulative_prob: f32 = 0.0;
    let mut last_idx = probindex.len() - 1;
    for i in 0..probindex.len() {
        cumulative_prob += probindex[i].prob;
        if cumulative_prob > topp {
            last_idx = i;
            break;
        }
    }

    // sample from the truncated list
    let r = coin * cumulative_prob;
    let mut cdf: f32 = 0.0;
    for i in 0..=last_idx {
        cdf += probindex[i].prob;
        if r < cdf {
            return probindex[i].index;
        }
    }
    probindex[last_idx].index // in case of rounding errors
}

fn build_sampler(vocab_size: usize, temperature: f32, topp: f32, rng_seed: u64) -> Sampler {
    Sampler {
        vocab_size,
        probindex: Vec::with_capacity(vocab_size),
        temperature,
        topp,
        rng_state: rng_seed,
    }
}

fn random_u32(state: &mut u64) -> u32 {
    // xorshift rng: https://en.wikipedia.org/wiki/Xorshift#xorshift.2A
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    ((*state as u128 * 0x2545F4914F6CDD1Du128) >> 32) as u32
}

fn random_f32(state: &mut u64) -> f32 {
    // random float32 in [0,1)
    (random_u32(state) >> 8) as f32 / 16777216.0
}

fn sample(sampler: &mut Sampler, logits: &mut [f32]) -> usize {
    let next;
    if sampler.temperature == 0.0 {
        // greedy argmax sampling
        next = sample_argmax(logits, sampler.vocab_size);
    } else {
        // apply the temperature to the logits
        for q in 0..sampler.vocab_size {
            logits[q] /= sampler.temperature;
        }
        // apply softmax to the logits to get the probabilities for next token
        softmax(logits, sampler.vocab_size);
        // flip a (float) coin
        let coin = random_f32(&mut sampler.rng_state);
        if sampler.topp <= 0.0 || sampler.topp >= 1.0 {
            // simply sample from the predicted probability distribution
            next = sample_mult(logits, sampler.vocab_size, coin);
        } else {
            // top-p (nucleus) sampling
            next = sample_topp(
                logits,
                sampler.vocab_size,
                sampler.topp,
                &mut sampler.probindex,
                coin,
            );
        }
    }
    next
}

// ----------------------------------------------------------------------------
// generation loop

fn generate(
    transformer: &mut Transformer,
    tokenizer: &mut Tokenizer,
    sampler: &mut Sampler,
    prompt: Option<&str>,
    steps: usize,
) {
    let prompt_str = prompt.unwrap_or("");

    // encode the (string) prompt into tokens sequence
    let prompt_tokens = encode(tokenizer, prompt_str, true, false);
    let num_prompt_tokens = prompt_tokens.len();
    if num_prompt_tokens < 1 {
        eprintln!("something is wrong, expected at least 1 prompt token");
        std::process::exit(1);
    }

    // start the main loop
    let mut start: Option<Instant> = None;
    let mut next: usize;
    let mut token = prompt_tokens[0];
    let mut pos: usize = 0;

    while pos < steps {
        // forward the transformer to get logits for the next token
        forward(transformer, token, pos);

        // advance the state machine
        if pos < num_prompt_tokens - 1 {
            // if we are still processing the input prompt, force the next prompt token
            next = prompt_tokens[pos + 1];
        } else {
            // otherwise sample the next token from the logits
            let logits = &mut transformer.state.logits;
            next = sample(sampler, logits);
        }
        pos += 1;

        // data-dependent terminating condition: the BOS (=1) token delimits sequences
        if next == 1 {
            break;
        }

        // print the token as string, decode it with the Tokenizer object
        let piece = decode_token(tokenizer, token, next);
        safe_printf(&piece);
        io::stdout().flush().unwrap();
        token = next;

        // init the timer here because the first iteration can be slower
        if start.is_none() {
            start = Some(Instant::now());
        }
    }
    println!();

    // report achieved tok/s (pos-1 because the timer starts after first iteration)
    if pos > 1 {
        if let Some(start_time) = start {
            let elapsed = start_time.elapsed().as_secs_f64();
            eprintln!("achieved tok/s: {:.6}", (pos - 1) as f64 / elapsed);
        }
    }
}

// ----------------------------------------------------------------------------
// chat loop

fn chat(
    transformer: &mut Transformer,
    tokenizer: &mut Tokenizer,
    sampler: &mut Sampler,
    cli_user_prompt: Option<&str>,
    cli_system_prompt: Option<&str>,
    steps: usize,
) {
    let mut system_prompt = String::new();
    let mut user_prompt = String::new();
    let mut num_prompt_tokens: usize;
    let mut user_idx: usize;

    let mut user_turn = true;
    let mut next: usize = 0;
    let mut token: usize = 0;
    let mut pos: usize = 0;
    let mut prompt_tokens: Vec<usize> = Vec::new();

    let stdin = io::stdin();

    while pos < steps {
        if user_turn {
            // get the (optional) system prompt at position 0
            if pos == 0 {
                if let Some(sp) = cli_system_prompt {
                    system_prompt = sp.to_string();
                } else {
                    print!("Enter system prompt (optional): ");
                    io::stdout().flush().unwrap();
                    system_prompt.clear();
                    stdin.lock().read_line(&mut system_prompt).unwrap();
                    system_prompt = system_prompt.trim_end_matches('\n').to_string();
                }
            }
            // get the user prompt
            if pos == 0 && cli_user_prompt.is_some() {
                user_prompt = cli_user_prompt.unwrap().to_string();
            } else {
                print!("User: ");
                io::stdout().flush().unwrap();
                user_prompt.clear();
                stdin.lock().read_line(&mut user_prompt).unwrap();
                user_prompt = user_prompt.trim_end_matches('\n').to_string();
            }
            // render user/system prompts into the Llama 2 Chat schema
            let rendered_prompt = if pos == 0 && !system_prompt.is_empty() {
                format!(
                    "[INST] <<SYS>>\n{}\n<</SYS>>\n\n{} [/INST]",
                    system_prompt, user_prompt
                )
            } else {
                format!("[INST] {} [/INST]", user_prompt)
            };
            // encode the rendered prompt into tokens
            prompt_tokens = encode(tokenizer, &rendered_prompt, true, false);
            num_prompt_tokens = prompt_tokens.len();
            user_idx = 0;
            user_turn = false;
            print!("Assistant: ");
            io::stdout().flush().unwrap();

            // process prompt tokens in the loop below
            // determine the token to pass into the transformer
            loop {
                if user_idx < num_prompt_tokens {
                    token = prompt_tokens[user_idx];
                    user_idx += 1;
                } else {
                    token = next;
                }
                // EOS (=2) token ends the Assistant turn
                if token == 2 {
                    user_turn = true;
                }

                forward(transformer, token, pos);
                let logits = &mut transformer.state.logits;
                next = sample(sampler, logits);
                pos += 1;

                if user_idx >= num_prompt_tokens && next != 2 {
                    let piece = decode_token(tokenizer, token, next);
                    safe_printf(&piece);
                    io::stdout().flush().unwrap();
                }
                if next == 2 {
                    println!();
                    break;
                }
                if pos >= steps {
                    break;
                }
            }
        } else {
            // shouldn't get here with the inner loop, but just in case
            break;
        }
    }
    println!();
}

// ----------------------------------------------------------------------------
// CLI

fn error_usage() -> ! {
    eprintln!("Usage:   llama2-rust <checkpoint> [options]");
    eprintln!("Example: llama2-rust model.bin -n 256 -i \"Once upon a time\"");
    eprintln!("Options:");
    eprintln!("  -t <float>  temperature in [0,inf], default 1.0");
    eprintln!("  -p <float>  p value in top-p (nucleus) sampling in [0,1] default 0.9");
    eprintln!("  -s <int>    random seed, default time-based");
    eprintln!("  -n <int>    number of steps to run for, default 256. 0 = max_seq_len");
    eprintln!("  -i <string> input prompt");
    eprintln!("  -z <string> optional path to custom tokenizer");
    eprintln!("  -m <string> mode: generate|chat, default: generate");
    eprintln!("  -y <string> (optional) system prompt in chat mode");
    std::process::exit(1);
}

fn main() {
    let args: Vec<String> = env::args().collect();

    // default parameters
    let mut checkpoint_path: Option<String> = None;
    let mut tokenizer_path = String::from("tokenizer.bin");
    let mut temperature: f32 = 1.0;
    let mut topp: f32 = 0.9;
    let mut steps: usize = 256;
    let mut prompt: Option<String> = None;
    let mut rng_seed: u64 = 0;
    let mut mode = String::from("generate");
    let mut system_prompt: Option<String> = None;

    // poor man's argparse
    if args.len() >= 2 {
        checkpoint_path = Some(args[1].clone());
    } else {
        error_usage();
    }

    let mut i = 2;
    while i < args.len() {
        if i + 1 >= args.len() {
            error_usage();
        }
        if !args[i].starts_with('-') || args[i].len() != 2 {
            error_usage();
        }
        match args[i].as_str() {
            "-t" => temperature = args[i + 1].parse().unwrap_or_else(|_| error_usage()),
            "-p" => topp = args[i + 1].parse().unwrap_or_else(|_| error_usage()),
            "-s" => rng_seed = args[i + 1].parse().unwrap_or_else(|_| error_usage()),
            "-n" => steps = args[i + 1].parse().unwrap_or_else(|_| error_usage()),
            "-i" => prompt = Some(args[i + 1].clone()),
            "-z" => tokenizer_path = args[i + 1].clone(),
            "-m" => mode = args[i + 1].clone(),
            "-y" => system_prompt = Some(args[i + 1].clone()),
            _ => error_usage(),
        }
        i += 2;
    }

    // parameter validation/overrides
    if rng_seed == 0 {
        rng_seed = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs();
    }
    if temperature < 0.0 {
        temperature = 0.0;
    }
    if topp < 0.0 || topp > 1.0 {
        topp = 0.9;
    }

    // read the entire checkpoint file into memory
    let checkpoint = checkpoint_path.unwrap();
    let file_data =
        std::fs::read(&checkpoint).unwrap_or_else(|_| panic!("Couldn't open file {}", checkpoint));

    // parse config from first 28 bytes
    let config = read_config(&file_data);

    // negative vocab_size in the original C signaled unshared weights
    // we detect it from the raw bytes
    let vocab_size_raw =
        i32::from_le_bytes([file_data[20], file_data[21], file_data[22], file_data[23]]);
    let shared_weights = vocab_size_raw > 0;

    println!(
        "config: dim={}, hidden_dim={}, n_layers={}, n_heads={}, n_kv_heads={}, vocab_size={}, seq_len={}",
        config.dim, config.hidden_dim, config.n_layers, config.n_heads, config.n_kv_heads, config.vocab_size, config.seq_len
    );

    if steps == 0 || steps > config.seq_len {
        steps = config.seq_len;
    }

    // reinterpret the weight data as f32 slice (skipping the 28-byte config header)
    let float_data = bytes_to_f32_slice(&file_data[28..]);

    // map weight pointers
    let weights = memory_map_weights(float_data, &config, shared_weights);

    // allocate run state
    let state = build_run_state(&config);

    let mut transformer = Transformer {
        config,
        weights,
        state,
    };

    // build the tokenizer
    let mut tokenizer = build_tokenizer(&tokenizer_path, transformer.config.vocab_size);

    // build the sampler
    let mut sampler = build_sampler(transformer.config.vocab_size, temperature, topp, rng_seed);

    // run!
    match mode.as_str() {
        "generate" => {
            generate(
                &mut transformer,
                &mut tokenizer,
                &mut sampler,
                prompt.as_deref(),
                steps,
            );
        }
        "chat" => {
            chat(
                &mut transformer,
                &mut tokenizer,
                &mut sampler,
                prompt.as_deref(),
                system_prompt.as_deref(),
                steps,
            );
        }
        _ => {
            eprintln!("unknown mode: {}", mode);
            error_usage();
        }
    }
}
