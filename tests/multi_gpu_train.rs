//! Process-per-GPU local-SGD integration gates.
//!
//! Ignored by default because they need two Vulkan adapters (the local host
//! uses the Intel HD 530 plus llvmpipe with `FERRISRES_ALLOW_SOFTWARE=1`).
//! Run manually inside the flake, which supplies the ICD and loader:
//!
//! ```text
//! nix develop --command cargo test --test multi_gpu_train -- --ignored --nocapture
//! ```

use std::path::{Path, PathBuf};
use std::process::Command;

const STEPS: u64 = 20;
const BATCH: u64 = 1;
const SEQ: u64 = 16;
const WORLD: u64 = 2;

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "ferrisres-multi-gpu-test-{}-{}",
        name,
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create scratch directory");
    dir
}

fn write_tokens(path: &Path) {
    // Enough windows for every rank at every step, with a periodic pattern the
    // tiny model can actually fit.
    let count = 64 * SEQ as usize;
    let mut bytes = Vec::with_capacity(count * 2);
    for i in 0..count {
        let token = ((i * 7 + 3) % 32) as u16;
        bytes.extend_from_slice(&token.to_le_bytes());
    }
    std::fs::write(path, bytes).expect("write token shard");
}

fn train_args(output: &Path, data: &Path, tokens: u64) -> Vec<String> {
    vec![
        "--device".into(),
        "gpu".into(),
        "--data-format".into(),
        "tokens".into(),
        "--data".into(),
        data.display().to_string(),
        "--vocab".into(),
        "32".into(),
        "--hidden-dim".into(),
        "16".into(),
        "--num-blocks".into(),
        "2".into(),
        "--block-size".into(),
        "1".into(),
        "--heads".into(),
        "2".into(),
        "--kv-heads".into(),
        "1".into(),
        "--head-dim".into(),
        "8".into(),
        "--intermediate".into(),
        "32".into(),
        "--seq-len".into(),
        SEQ.to_string(),
        "--batch-size".into(),
        BATCH.to_string(),
        "--tokens".into(),
        tokens.to_string(),
        "--learning-rate".into(),
        "0.02".into(),
        "--checkpoint-every".into(),
        "0".into(),
        "--log-every".into(),
        "1".into(),
        "--average-every".into(),
        "5".into(),
        "--precision".into(),
        "f32".into(),
        "--seed".into(),
        "42".into(),
        "--output".into(),
        output.display().to_string(),
    ]
}

#[test]
#[ignore = "needs two Vulkan adapters; run with nix develop and FERRISRES_ALLOW_SOFTWARE=1"]
fn two_ranks_train_average_and_write_the_rank0_checkpoint() {
    let dir = scratch("two-rank");
    let data = dir.join("tokens.bin");
    write_tokens(&data);
    let output = dir.join("checkpoint.bin");
    let evidence = dir.join("evidence");

    let mut command = Command::new(env!("CARGO_BIN_EXE_ferrisres"));
    command
        .arg("workers")
        .arg("--world-size")
        .arg(WORLD.to_string())
        .arg("--allow-software")
        .arg("--evidence-dir")
        .arg(&evidence)
        .arg("--")
        .arg(env!("CARGO_BIN_EXE_ferrisres"))
        .arg("train")
        .args(train_args(&output, &data, STEPS * WORLD * BATCH * SEQ))
        .env("FERRISRES_ALLOW_SOFTWARE", "1");

    let result = command.output().expect("run ferrisres workers");
    let stderr = format!(
        "{}{}",
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );
    eprintln!("{stderr}");
    assert!(
        result.status.success(),
        "two-rank run failed: {}",
        String::from_utf8_lossy(&result.stderr)
    );

    let report: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(evidence.join("launch.json")).expect("launch evidence"),
    )
    .expect("launch json");
    assert_eq!(report["world_size"], serde_json::json!(2));
    for worker in report["workers"].as_array().expect("workers") {
        assert_eq!(worker["success"], serde_json::json!(true));
    }
    assert_eq!(report["workers"].as_array().unwrap().len(), 2);

    assert!(output.is_file(), "rank 0 did not write a checkpoint");
    assert!(
        std::fs::metadata(&output).unwrap().len() > 0,
        "checkpoint is empty"
    );
    let loss_curve = PathBuf::from(format!("{}.loss_curve.csv", output.display()));
    assert!(
        loss_curve.is_file(),
        "rank 0 did not write the loss curve at {}",
        loss_curve.display()
    );

    assert!(
        stderr.contains("local-SGD averaged weights"),
        "the exchange did not run: {stderr}"
    );
    assert!(!stderr.contains("NaN"), "a loss or weight was NaN");

    // Pull rank 0's loss lines and require finite, non-increasing-on-average
    // behaviour. A local-SGD average every five steps must not diverge.
    let losses: Vec<f32> = stderr
        .lines()
        .filter(|line| line.contains("loss=") && !line.contains("val_loss"))
        .filter_map(|line| {
            let tail = line.split("loss=").nth(1)?;
            tail.split_whitespace().next()?.parse().ok()
        })
        .collect();
    assert!(!losses.is_empty(), "no rank-0 loss lines: {stderr}");
    assert!(losses.iter().all(|loss| loss.is_finite()));
    let first = losses[0];
    let last = *losses.last().unwrap();
    assert!(
        last <= first,
        "loss did not fall across the run: first={first} last={last}"
    );
}

#[test]
#[ignore = "needs two Vulkan adapters; run with nix develop and FERRISRES_ALLOW_SOFTWARE=1"]
fn resuming_a_two_rank_checkpoint_single_rank_is_refused() {
    let dir = scratch("resume-world");
    let data = dir.join("tokens.bin");
    write_tokens(&data);
    let output = dir.join("checkpoint.bin");
    let evidence = dir.join("evidence");

    let mut first = Command::new(env!("CARGO_BIN_EXE_ferrisres"));
    first
        .arg("workers")
        .arg("--world-size")
        .arg(WORLD.to_string())
        .arg("--allow-software")
        .arg("--evidence-dir")
        .arg(&evidence)
        .arg("--")
        .arg(env!("CARGO_BIN_EXE_ferrisres"))
        .arg("train")
        .args(train_args(&output, &data, 4 * WORLD * BATCH * SEQ))
        .env("FERRISRES_ALLOW_SOFTWARE", "1");
    let first = first.output().expect("first run");
    assert!(
        first.status.success(),
        "first run failed: {}",
        String::from_utf8_lossy(&first.stderr)
    );
    assert!(output.is_file());

    let mut args = train_args(&output, &data, 2 * SEQ);
    // Replace the output with a new path and resume from the two-rank file.
    let new_output = dir.join("resumed.bin");
    let output_pos = args.iter().position(|arg| arg == "--output").unwrap();
    args[output_pos + 1] = new_output.display().to_string();
    args.push("--resume".into());
    args.push(output.display().to_string());
    args.push("--world-size".into());
    args.push("1".into());

    let second = Command::new(env!("CARGO_BIN_EXE_ferrisres"))
        .arg("train")
        .args(&args)
        .env("FERRISRES_ALLOW_SOFTWARE", "1")
        .output()
        .expect("resume run");
    let stderr = String::from_utf8_lossy(&second.stderr);
    assert!(!second.status.success(), "resume should have been refused");
    assert!(
        stderr.contains("world_size=2") && stderr.contains("world_size=1"),
        "refusal did not name both world sizes: {stderr}"
    );
    assert!(!new_output.exists(), "a refused resume wrote a checkpoint");
}
