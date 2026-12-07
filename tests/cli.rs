use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

static NEXT_ID: AtomicUsize = AtomicUsize::new(0);

struct Fixture(PathBuf);

impl Fixture {
    fn new() -> Self {
        let name = format!(
            "llama2-rust-tests-{}-{}",
            std::process::id(),
            NEXT_ID.fetch_add(1, Ordering::Relaxed)
        );
        let dir = Self(std::env::temp_dir().join(name));
        fs::create_dir(&dir.0).unwrap();
        dir
    }

    fn checkpoint(&self) -> PathBuf {
        // One zero-weight transformer block. The residual carries an orthogonal
        // one-hot embedding into an untied classifier: BOS -> hello -> world -> EOS.
        let mut bytes: Vec<u8> = [4_i32, 4, 1, 2, 1, -6, 8]
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect();
        let mut embeddings = [0.0_f32; 6 * 4];
        embeddings[4] = 1.0; // BOS, feature 0
        embeddings[4 * 4 + 1] = 1.0; // hello, feature 1
        embeddings[5 * 4 + 2] = 1.0; // world, feature 2

        let mut classifier = [0.0_f32; 6 * 4];
        classifier[4 * 4] = 1.0; // select hello on feature 0
        classifier[5 * 4 + 1] = 1.0; // select world on feature 1
        classifier[2 * 4 + 2] = 1.0; // select EOS on feature 2

        let zero_block = [0.0_f32; 4 + 16 + 8 + 8 + 16 + 4 + 16 + 16 + 16];
        for group in [
            &embeddings[..],
            &zero_block[..],
            &[1.0; 4],
            &[0.0; 16],
            &classifier[..],
        ] {
            bytes.extend(group.iter().flat_map(|value| value.to_le_bytes()));
        }
        let path = self.0.join("model.bin");
        fs::write(&path, bytes).unwrap();
        path
    }

    fn tokenizer(&self) -> PathBuf {
        let mut data = 6_u32.to_le_bytes().to_vec();
        for piece in ["<unk>", "<s>", "</s>", " ", " hello", " world"] {
            data.extend_from_slice(&0_f32.to_le_bytes());
            data.extend_from_slice(&(piece.len() as u32).to_le_bytes());
            data.extend_from_slice(piece.as_bytes());
        }
        let path = self.0.join("tokenizer.bin");
        fs::write(&path, data).unwrap();
        path
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_file(self.0.join("model.bin"));
        let _ = fs::remove_file(self.0.join("tokenizer.bin"));
        let _ = fs::remove_dir(&self.0);
    }
}

fn run(model: &Path, tokenizer: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_llama2-rust"))
        .arg(model)
        .arg("--tokenizer")
        .arg(tokenizer)
        .args(args)
        .output()
        .expect("launch llama2-rust")
}

#[test]
fn generates_and_stops_at_eos() {
    let fixture = Fixture::new();
    let output = run(
        &fixture.checkpoint(),
        &fixture.tokenizer(),
        &[
            "--temperature",
            "0",
            "--max-tokens",
            "5",
            "--seed",
            "42",
            "--stats",
        ],
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(output.stdout, b"hello world\n");
    assert!(String::from_utf8_lossy(&output.stderr).starts_with("2 new tokens "));
}

#[test]
fn honors_new_token_budget() {
    let fixture = Fixture::new();
    let output = run(
        &fixture.checkpoint(),
        &fixture.tokenizer(),
        &["-t", "0", "-n", "1"],
    );
    assert!(output.status.success());
    assert_eq!(output.stdout, b"hello\n");
    assert!(output.stderr.is_empty());
}

#[test]
fn rejects_invalid_options_and_incompatible_tokenizer() {
    let fixture = Fixture::new();
    let model = fixture.checkpoint();
    let tokenizer = fixture.tokenizer();
    let invalid_arg = run(&model, &tokenizer, &["-p", "NaN"]);
    assert_eq!(invalid_arg.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&invalid_arg.stderr).contains("top-p"));

    fs::write(&tokenizer, b"short").unwrap();
    let bad_tokenizer = run(&model, &tokenizer, &[]);
    assert!(!bad_tokenizer.status.success());
    assert!(bad_tokenizer.stdout.is_empty());
    assert!(String::from_utf8_lossy(&bad_tokenizer.stderr).contains("tokenizer.bin"));
}

#[test]
fn rejects_prompt_with_no_room_for_generation() {
    let fixture = Fixture::new();
    let output = run(
        &fixture.checkpoint(),
        &fixture.tokenizer(),
        &["-i", "      "],
    );
    assert!(!output.status.success());
    assert!(output.stdout.is_empty());
    assert!(String::from_utf8_lossy(&output.stderr).contains("8-token context"));
}

#[test]
#[ignore = "requires the TinyStories 15M tokenizer; see README quickstart"]
fn matches_reference_on_real_checkpoint() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let output = run(
        &root.join("stories15M.bin"),
        &root.join("tokenizer.bin"),
        &["-i", "Once upon a time", "-t", "0", "-n", "16"],
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(
        output.stdout,
        b"Once upon a time, there was a little girl named Lily. She loved to play outside in\n"
    );
}
