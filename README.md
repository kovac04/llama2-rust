# llama2-rust

**Run a small Llama 2-style language model on a CPU with Rust.**

This is an educational inference engine inspired by Andrej Karpathy's [llama2.c](https://github.com/karpathy/llama2.c). It implements the full path from prompt text to streamed output: byte-pair tokenization, a Transformer forward pass with a KV cache, and next-token sampling. It uses only Rust's standard library, with no `unsafe`, model framework, or GPU runtime.

## Quickstart

Install [Rust 1.85 or newer](https://rustup.rs/) and run these commands from the repo root. The repo already contains `stories15M.bin`, a roughly 60 MB checkpoint trained by Karpathy on [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories). Download its matching tokenizer once:

```bash
curl -fL https://raw.githubusercontent.com/karpathy/llama2.c/350e04fe35433e6d2941dce5a1f53308f87058eb/tokenizer.bin -o tokenizer.bin

cargo run --release --locked -- stories15M.bin \
  --prompt "Once upon a time" --seed 42 --max-tokens 100
```

The output starts with:

> Once upon a time, there was a boy named Timmy. Timmy loved to play with his toys. One day, he found a shiny thing on the ground. It was a ring with a pointy end.

Use `--release` for inference. Omit `--seed` for a different sample, or use `--temperature 0` for greedy decoding. Add `--stats` for token counts and timing on stderr, leaving stdout for the generated text.

## CLI

```text
llama2-rust <checkpoint.bin> [options]
```

| Flag | Default | What it controls |
| --- | --- | --- |
| `-z`, `--tokenizer PATH` | `tokenizer.bin` | Vocabulary file. It must match the checkpoint. |
| `-i`, `--prompt TEXT` | Empty | Text to continue. |
| `-n`, `--max-tokens N` | `128` | Maximum number of new tokens. `0` uses the remaining context. |
| `-t`, `--temperature VALUE` | `1.0` | Sampling temperature. `0` picks the highest-scoring token. |
| `-p`, `--top-p VALUE` | `0.9` | Nucleus probability mass. `0` or `1` samples from the full distribution. |
| `-s`, `--seed N` | Clock | Repeat a sample with the same model, options, and build. |
| `--stats` | Off | Report generation time and token count, excluding prompt prefill. |

Generation can stop early on a sequence delimiter or the checkpoint's context limit. The command continues text; it does not run a chat session.

## How it works

| Module | Responsibility |
| --- | --- |
| [`checkpoint.rs`](src/checkpoint.rs) | Reads the little-endian checkpoint header and validates tensor dimensions and payload size. Handles tied and untied output weights. |
| [`model.rs`](src/model.rs) | Runs the forward pass with RMSNorm, rotary positional embeddings, causal grouped-query attention, and SwiGLU. |
| [`tokenizer.rs`](src/tokenizer.rs) | Encodes prompts with byte-pair merges and streams UTF-8 text, including byte fallback tokens. |
| [`sampler.rs`](src/sampler.rs) | Selects the next token using greedy decoding or temperature and top-p sampling. |

The prompt first fills the KV cache. During generation, each forward pass computes only the new position and reuses the keys and values from earlier tokens. Scratch buffers are reused across steps, and the vocabulary projection is skipped on prompt positions that do not need a prediction.

## Compatibility and checks

The loader supports **legacy float32 (v0) `llama2.c` checkpoints** and a matching exported tokenizer. The 15M TinyStories model and the [260K TinyStories model](https://huggingface.co/karpathy/tinyllamas/tree/main/stories260K) were tested against the upstream C implementation, using greedy and seeded sampling. This repo does not support GGUF, quantized or versioned checkpoints, GPUs, or training. The single-threaded implementation loads the full checkpoint into memory and is aimed at small models.

```bash
cargo fmt --all -- --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
```

The default tests need no downloads. After the quickstart, also run the real-checkpoint regression test, which checks a short greedy continuation against the C reference:

```bash
cargo test --release --locked matches_reference_on_real_checkpoint -- --ignored
```

## Credits

The reference implementation, tokenizer export, and TinyStories checkpoints come from [Andrej Karpathy's llama2.c project](https://github.com/karpathy/llama2.c). See [third-party notices](THIRD_PARTY_NOTICES.md) for attribution and upstream licensing.
