#![forbid(unsafe_code)]

mod checkpoint;
mod model;
mod sampler;
mod tokenizer;

use std::env;
use std::ffi::OsString;
use std::fs;
use std::io;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use checkpoint::Checkpoint;
use model::Inference;
use sampler::Sampler;
use tokenizer::{BOS, EOS, TextStream, Tokenizer};

const HELP: &str = "\
llama2-rust: Llama 2-style text generation on a CPU

Usage: llama2-rust <checkpoint.bin> [options]

Options:
  -z, --tokenizer <PATH>       Matching tokenizer binary [default: tokenizer.bin]
  -i, --prompt <TEXT>          Text to continue [default: empty]
  -n, --max-tokens <N>         Maximum new tokens; 0 fills context [default: 128]
  -t, --temperature <VALUE>    Sampling temperature; 0 is greedy [default: 1]
  -p, --top-p <VALUE>          Nucleus mass in [0, 1]; 0 or 1 disables [default: 0.9]
  -s, --seed <N>               Reproducible sampling seed [default: clock]
      --stats                  Report generation time and token count on stderr
  -h, --help                   Print help
  -V, --version                Print version";

struct Options {
    checkpoint: PathBuf,
    tokenizer: PathBuf,
    prompt: String,
    max_tokens: usize,
    temperature: f32,
    top_p: f32,
    seed: Option<u64>,
    stats: bool,
}

enum Command {
    Generate(Options),
    Help,
    Version,
}

impl Command {
    fn parse(mut args: impl Iterator<Item = OsString>) -> Result<Self, String> {
        let Some(checkpoint) = args.next() else {
            return Ok(Self::Help);
        };
        match checkpoint.to_str() {
            Some("-h" | "--help") => return Ok(Self::Help),
            Some("-V" | "--version") => return Ok(Self::Version),
            Some(flag) if flag.starts_with('-') => {
                return Err(format!("expected a checkpoint path, got {flag}"));
            }
            _ => {}
        }
        let mut options = Options {
            checkpoint: checkpoint.into(),
            tokenizer: "tokenizer.bin".into(),
            prompt: String::new(),
            max_tokens: 128,
            temperature: 1.0,
            top_p: 0.9,
            seed: None,
            stats: false,
        };
        while let Some(arg) = args.next() {
            let flag = arg.to_str().ok_or("option name must be valid UTF-8")?;
            if flag == "--stats" {
                options.stats = true;
                continue;
            }
            if matches!(flag, "-h" | "--help") {
                return Ok(Self::Help);
            }
            if !matches!(
                flag,
                "-z" | "--tokenizer"
                    | "-i"
                    | "--prompt"
                    | "-n"
                    | "--max-tokens"
                    | "-t"
                    | "--temperature"
                    | "-p"
                    | "--top-p"
                    | "-s"
                    | "--seed"
            ) {
                return Err(format!("unknown option: {flag}"));
            }
            let value = args
                .next()
                .ok_or_else(|| format!("missing value for {flag}"))?;
            if matches!(flag, "-z" | "--tokenizer") {
                options.tokenizer = value.into();
                continue;
            }
            let value = value
                .into_string()
                .map_err(|_| format!("{flag} requires UTF-8"))?;
            let bad_value = |_| format!("invalid value for {flag}: {value:?}");
            match flag {
                "-i" | "--prompt" => options.prompt = value,
                "-n" | "--max-tokens" => {
                    options.max_tokens = value
                        .parse()
                        .map_err(|_| format!("{flag} expects a nonnegative integer"))?
                }
                "-s" | "--seed" => {
                    options.seed = Some(
                        value
                            .parse()
                            .map_err(|_| format!("{flag} expects a nonnegative integer"))?,
                    )
                }
                "-t" | "--temperature" => options.temperature = value.parse().map_err(bad_value)?,
                "-p" | "--top-p" => options.top_p = value.parse().map_err(bad_value)?,
                _ => unreachable!(),
            }
        }
        if !options.temperature.is_finite() || options.temperature < 0.0 {
            return Err("temperature must be finite and nonnegative".into());
        }
        if !(0.0..=1.0).contains(&options.top_p) {
            return Err("top-p must be between 0 and 1".into());
        }
        Ok(Self::Generate(options))
    }
}

fn load_error(path: &std::path::Path, error: io::Error) -> io::Error {
    io::Error::new(error.kind(), format!("{}: {error}", path.display()))
}

fn generate(options: Options) -> io::Result<()> {
    let checkpoint = Checkpoint::load(&options.checkpoint)
        .map_err(|error| load_error(&options.checkpoint, error))?;
    let data =
        fs::read(&options.tokenizer).map_err(|error| load_error(&options.tokenizer, error))?;
    let tokenizer = Tokenizer::parse(&data, checkpoint.config.vocab)
        .map_err(|error| load_error(&options.tokenizer, error))?;
    drop(data);

    let context = checkpoint.config.context;
    let prompt = tokenizer.encode(&options.prompt, context)?;
    let available = context
        .checked_sub(prompt.len())
        .filter(|&n| n > 0)
        .ok_or_else(|| {
            checkpoint::invalid(format!(
                "prompt uses {} tokens including BOS; leave room in the {context}-token context",
                prompt.len()
            ))
        })?;
    let limit = if options.max_tokens == 0 {
        available
    } else {
        options.max_tokens.min(available)
    };
    let seed = options.seed.unwrap_or_else(|| {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos() as u64
    });
    let mut model = Inference::new(&checkpoint, prompt.len() + limit - 1)?;
    let mut sampler = Sampler::new(options.temperature, options.top_p, seed);
    let mut stream = TextStream::new(io::stdout().lock());
    stream.write(options.prompt.as_bytes())?;

    let (&last, prefix) = prompt.split_last().expect("prompt includes BOS");
    for &token in prefix {
        model.step(token, false)?;
    }

    let start = Instant::now();
    let mut token = last;
    let mut generated = 0;
    for _ in 0..limit {
        let next = sampler.next(model.step(token, true)?)?;
        if matches!(next, BOS | EOS) {
            break;
        }
        tokenizer.decode(token, next, |bytes| stream.write(bytes))?;
        token = next;
        generated += 1;
    }
    stream.finish()?;
    if options.stats {
        let seconds = start.elapsed().as_secs_f64();
        let rate = generated as f64 / seconds.max(f64::EPSILON);
        eprintln!("{generated} new tokens in {seconds:.3} s ({rate:.1} tok/s), seed {seed}");
    }
    Ok(())
}

fn main() -> ExitCode {
    match Command::parse(env::args_os().skip(1)) {
        Ok(Command::Help) => {
            println!("{HELP}");
            ExitCode::SUCCESS
        }
        Ok(Command::Version) => {
            println!("llama2-rust {}", env!("CARGO_PKG_VERSION"));
            ExitCode::SUCCESS
        }
        Ok(Command::Generate(options)) => match generate(options) {
            Ok(()) => ExitCode::SUCCESS,
            Err(error) if error.kind() == io::ErrorKind::BrokenPipe => ExitCode::SUCCESS,
            Err(error) => {
                eprintln!("error: {error}");
                ExitCode::FAILURE
            }
        },
        Err(message) => {
            eprintln!("error: {message}\nTry --help for usage.");
            ExitCode::from(2)
        }
    }
}
