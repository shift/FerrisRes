//! The CLI training path (`training::train_loop::run`) must actually learn.
//!
//! The scaffold this replaces allocated zeroed logits, computed a loss and
//! never called backward or `optimizer.step`, so a green compile and a finite
//! loss proved nothing. These tests drive the same public function `cmd_train`
//! calls, on a fixed sequence, with a fixed seed.

use ferrisres::training::f32_trainer::F32Config;
use ferrisres::training::train_loop::{run, TrainOptions};
use std::path::PathBuf;

fn tiny_config() -> F32Config {
    F32Config {
        hidden: 16,
        num_layers: 2,
        num_heads: 2,
        num_kv_heads: 1,
        head_dim: 8,
        intermediate: 32,
        vocab: 32,
        max_seq: 16,
        rope_theta: 10_000.0,
        eps: 1e-6,
        visits: 1,
        experts: 1,
        tie_embeddings: false,
        attention: ferrisres::model::linear_attention::AttentionPattern::Full,
    }
}

/// Period-4 pattern: the next token is a deterministic function of the current
/// one, so a correct loop can drive the loss well below the initial value.
fn fixed_tokens() -> Vec<u32> {
    // seq_len + 1 tokens: one window of 16 inputs and 16 shifted targets.
    (0..17).map(|t| ((t % 4) + 1) as u32).collect()
}

fn temp_checkpoint(name: &str) -> PathBuf {
    std::env::temp_dir()
        .join(format!(
            "ferrisres-train-learns-{}-{}",
            std::process::id(),
            name
        ))
        .join("checkpoint.bin")
}

fn options(epochs: u32, output: PathBuf) -> TrainOptions {
    TrainOptions {
        loop_range: None,
        loop_schedule: None,
        config: tiny_config(),
        seq_len: 16,
        batch_size: 1,
        epochs,
        tokens: None,
        val_data: None,
        val_every: 250,
        learning_rate: 1e-2,
        seed: 42,
        checkpoint_every: 0,
        output,
        resume: None,
        log_every: 0,
        precision: ferrisres::training::ternary::Precision::F32,
        ternary_group_size: 64,
        ternary_refresh_every: 10,
        ternary_quantise_device: true,
        rirope_block_size: None,
        rirope_anchor_stride: None,
        mtp_loss_weight: None,
        moe_load_balance_weight: 0.0,
        rank: 0,
        world_size: 1,
        exchange_dir: None,
        average_every: 25,
        exchange_timeout: std::time::Duration::from_secs(60),
        grad_clip: 0.0,
        visit_sample: None,
        latent_bf16: false,
        adam_int8: false,
    }
}

#[test]
fn train_loop_reduces_loss_and_changes_parameters() {
    let output = temp_checkpoint("learns");
    let report = run(&options(300, output.clone()), &fixed_tokens()).expect("training failed");

    println!(
        "initial_loss={:.6} final_loss={:.6} steps={}",
        report.initial_loss, report.final_loss, report.steps_run
    );

    assert!(
        report.initial_loss.is_finite(),
        "initial loss is not finite"
    );
    assert!(report.final_loss.is_finite(), "final loss is not finite");
    assert!(
        report.final_loss < 0.8 * report.initial_loss,
        "loss did not fall below 0.8x initial: initial={} final={}",
        report.initial_loss,
        report.final_loss
    );
    assert!(report.params_changed, "no parameter changed");
    assert_eq!(report.steps_run, 300);
    assert!(
        report.checkpoint.exists(),
        "final checkpoint was not written"
    );

    let _ = std::fs::remove_dir_all(output.parent().expect("checkpoint has a parent"));
}

#[test]
fn ternary_refresh_every_lags_the_copy_but_still_trains() {
    use ferrisres::training::ternary::Precision;

    let output_a = temp_checkpoint("ternary-refresh-1");
    let mut every_step = options(20, output_a.clone());
    every_step.precision = Precision::Ternary;
    every_step.ternary_refresh_every = 1;
    let a = run(&every_step, &fixed_tokens()).expect("refresh-every-1 run failed");

    let output_b = temp_checkpoint("ternary-refresh-10");
    let mut lagging = options(20, output_b.clone());
    lagging.precision = Precision::Ternary;
    lagging.ternary_refresh_every = 10;
    let b = run(&lagging, &fixed_tokens()).expect("refresh-every-10 run failed");

    // The first step reads the copy built at construction, so the refresh
    // cadence cannot change the first loss.
    assert_eq!(
        a.initial_loss.to_bits(),
        b.initial_loss.to_bits(),
        "refresh cadence changed the first step, which it must not"
    );
    assert!(b.final_loss.is_finite());
    assert!(b.params_changed, "the lagging run moved no parameter");
    // Lagging the quantised copy must not stop the run from learning.
    assert!(
        b.final_loss < b.initial_loss,
        "loss rose with refresh_every=10: initial={} final={}",
        b.initial_loss,
        b.final_loss
    );

    let _ = std::fs::remove_dir_all(output_a.parent().expect("checkpoint has a parent"));
    let _ = std::fs::remove_dir_all(output_b.parent().expect("checkpoint has a parent"));
}

#[test]
fn divergence_aborts_with_named_error_and_keeps_last_finite_checkpoint() {
    use ferrisres::training::export::read_checkpoint;

    let output = temp_checkpoint("divergence");
    let first = run(&options(5, output.clone()), &fixed_tokens()).expect("first run failed");
    assert_eq!(first.total_step, 5);
    let before = read_checkpoint(&output).expect("first checkpoint must be readable");
    assert_eq!(before.step, 5, "first run should checkpoint at step 5");

    // Resume with an infinite learning rate. The first optimizer update after
    // the resume produces non-finite parameters (or a non-finite loss on the
    // following step), whichever the guard sees first. Both are divergence.
    let mut diverging = options(50, output.clone());
    diverging.resume = Some(output.clone());
    diverging.checkpoint_every = 1;
    diverging.learning_rate = f32::INFINITY;

    let error = run(&diverging, &fixed_tokens()).expect_err("infinite LR must diverge");
    let text = error.to_string();
    assert!(
        text.contains("training diverged"),
        "expected a named TrainingDiverged error, got: {text}"
    );

    let after = read_checkpoint(&output).expect("last good checkpoint must remain readable");
    assert_eq!(
        after.step, before.step,
        "the diverged run overwrote the last finite checkpoint"
    );
    assert!(
        after
            .tensors
            .iter()
            .all(|(_, values)| values.iter().all(|value| value.is_finite())),
        "the surviving checkpoint contains a non-finite parameter"
    );

    let _ = std::fs::remove_dir_all(output.parent().expect("checkpoint has a parent"));
}

#[test]
fn resume_restores_the_recorded_step() {
    let output = temp_checkpoint("resume");
    let first = run(&options(5, output.clone()), &fixed_tokens()).expect("first run failed");
    assert_eq!(first.total_step, 5);

    let mut resumed_options = options(5, output.clone());
    resumed_options.resume = Some(output.clone());
    // Batch of two exercises gradient accumulation, which a single-window
    // step never reaches.
    resumed_options.batch_size = 2;
    // Five steps of two 16-token windows each. Using --tokens also exercises
    // the explicit knob: 160 / (2 * 16) = 5 steps from the resume point.
    resumed_options.tokens = Some(160);
    let resumed = run(&resumed_options, &fixed_tokens()).expect("resume failed");

    println!(
        "resumed_from={} total_step={} initial_loss={:.6} final_loss={:.6}",
        resumed.resumed_from, resumed.total_step, resumed.initial_loss, resumed.final_loss
    );
    assert_eq!(
        resumed.resumed_from, 5,
        "resume did not report the saved step"
    );
    assert_eq!(resumed.steps_run, 5);
    assert_eq!(resumed.total_step, 10);
    assert!(resumed.initial_loss.is_finite());

    let _ = std::fs::remove_dir_all(output.parent().expect("checkpoint has a parent"));
}

/// Two visits of the stored stack and top-1 routing with two experts must
/// train: loss falls, the parameter count is reported, and the checkpoint
/// records the looped/MoE shape.
#[test]
fn looped_moe_training_reduces_loss() {
    let output = temp_checkpoint("looped-moe");
    let mut opts = options(20, output.clone());
    opts.config.visits = 2;
    opts.config.experts = 2;
    opts.config.tie_embeddings = true;
    let expected_params = opts.config.param_count();
    let report = run(&opts, &fixed_tokens()).expect("looped/MoE training failed");

    println!(
        "looped MoE: visits={} experts={} params={} initial_loss={:.6} final_loss={:.6}",
        opts.config.visits,
        opts.config.experts,
        report.parameter_count,
        report.initial_loss,
        report.final_loss
    );
    assert_eq!(report.parameter_count, expected_params);
    assert!(report.final_loss < report.initial_loss, "loss did not fall");
    assert!(report.params_changed);

    // The checkpoint carries visits/experts/tied metadata: resuming with the
    // same shape works, and changing any of them is refused by name.
    let mut resume = opts.clone();
    resume.resume = Some(output.clone());
    run(&resume, &fixed_tokens()).expect("same-shape resume failed");

    for (field, mutate) in [
        (
            "visits",
            (|c: &mut F32Config| c.visits = 3) as fn(&mut F32Config),
        ),
        ("experts", |c: &mut F32Config| c.experts = 1),
        ("tie_embeddings", |c: &mut F32Config| {
            c.tie_embeddings = false
        }),
    ] {
        let mut changed = resume.clone();
        mutate(&mut changed.config);
        let err = run(&changed, &fixed_tokens()).expect_err("mismatch was accepted");
        let text = err.to_string();
        assert!(
            matches!(
                err,
                ferrisres::error::FerrisResError::ArchitectureMismatch(_)
            ),
            "{}",
            text
        );
        assert!(
            text.contains(field),
            "error does not name `{}`: {}",
            field,
            text
        );
    }

    let _ = std::fs::remove_dir_all(output.parent().expect("checkpoint has a parent"));
}

/// `--loop-range` (a grouped scope) must train end to end through the CLI
/// path: loss falls, the checkpoint stores the scope, a resume with the same
/// scope continues, and a resume with a different scope is refused by name.
#[test]
fn train_loop_with_loop_range_reduces_loss_and_stores_scope() {
    let output = temp_checkpoint("loop-range");
    let mut opts = options(100, output.clone());
    opts.config.visits = 2;
    // Loop only the last layer (1..2); layer 0 runs once. This is the
    // grouped-scope shape the trainer must now learn.
    opts.loop_range = Some((1, 2));
    let report = run(&opts, &fixed_tokens()).expect("loop-range training failed");

    println!(
        "loop-range: initial_loss={:.6} final_loss={:.6} steps={}",
        report.initial_loss, report.final_loss, report.steps_run
    );
    assert!(
        report.final_loss < report.initial_loss,
        "loss did not decrease with loop-range: {} -> {}",
        report.initial_loss,
        report.final_loss
    );
    assert!(report.params_changed, "parameters did not change");
    assert!(output.exists(), "checkpoint was not written");

    // Resume with the same scope: the stored scope matches, so it continues.
    let mut resume = opts.clone();
    resume.resume = Some(output.clone());
    resume.output = temp_checkpoint("loop-range-resume");
    let resumed = run(&resume, &fixed_tokens()).expect("matching loop-range resume failed");
    assert_eq!(
        resumed.resumed_from, report.total_step,
        "resume did not continue from the saved step"
    );
    assert!(resumed.initial_loss.is_finite());

    // Resume with a different scope is refused by name.
    let mut wrong = opts.clone();
    wrong.resume = Some(output.clone());
    wrong.output = temp_checkpoint("loop-range-wrong");
    wrong.loop_range = Some((0, 1));
    let err = run(&wrong, &fixed_tokens()).expect_err("differing loop-range must be refused");
    assert!(
        err.to_string().contains("loop"),
        "error does not name the loop scope: {err}"
    );

    for name in ["loop-range", "loop-range-resume", "loop-range-wrong"] {
        let _ = std::fs::remove_dir_all(temp_checkpoint(name).parent().expect("parent"));
    }
}

/// `--loop-schedule` (U-Loop style per-visit scope, arXiv 2612.41726) must
/// train end to end through the CLI path: a contracting schedule (layer 0
/// loops twice, layer 1 runs once) reduces loss, the checkpoint stores the
/// scope, and a resume with a different schedule is refused by name.
#[test]
fn train_loop_with_loop_schedule_reduces_loss_and_stores_scope() {
    let output = temp_checkpoint("loop-schedule");
    let mut opts = options(100, output.clone());
    opts.config.visits = 2;
    // Contracting schedule: layer 0 loops twice, layer 1 drops out after
    // the first visit.
    opts.loop_schedule = Some(vec![(0, 1, Some(2)), (1, 2, Some(1))]);
    let report = run(&opts, &fixed_tokens()).expect("loop-schedule training failed");

    println!(
        "loop-schedule: initial_loss={:.6} final_loss={:.6} steps={}",
        report.initial_loss, report.final_loss, report.steps_run
    );
    assert!(
        report.final_loss < report.initial_loss,
        "loss did not decrease with loop-schedule: {} -> {}",
        report.initial_loss,
        report.final_loss
    );
    assert!(report.params_changed, "parameters did not change");
    assert!(output.exists(), "checkpoint was not written");

    // Resume with the same schedule: the stored scope matches, so it
    // continues.
    let mut resume = opts.clone();
    resume.resume = Some(output.clone());
    resume.output = temp_checkpoint("loop-schedule-resume");
    let resumed = run(&resume, &fixed_tokens()).expect("matching loop-schedule resume failed");
    assert_eq!(
        resumed.resumed_from, report.total_step,
        "resume did not continue from the saved step"
    );
    assert!(resumed.initial_loss.is_finite());

    // Resume with a different schedule is refused by name.
    let mut wrong = opts.clone();
    wrong.resume = Some(output.clone());
    wrong.output = temp_checkpoint("loop-schedule-wrong");
    wrong.loop_schedule = Some(vec![(0, 2, Some(2))]);
    let err = run(&wrong, &fixed_tokens()).expect_err("differing loop-schedule must be refused");
    assert!(
        err.to_string().contains("loop"),
        "error does not name the loop scope: {err}"
    );

    for name in [
        "loop-schedule",
        "loop-schedule-resume",
        "loop-schedule-wrong",
    ] {
        let _ = std::fs::remove_dir_all(temp_checkpoint(name).parent().expect("parent"));
    }
}

/// A validation pass must actually run on a tiny model and produce a finite
/// held-out loss, and that loss must reach both the CSV and the run summary.
#[test]
fn validation_pass_produces_a_finite_held_out_loss() {
    use ferrisres::training::validation::ValidationData;

    let output = temp_checkpoint("validation");
    let mut opts = options(20, output.clone());
    // Three fixed 16-token windows: 49 tokens, not a copy of the training
    // stream. The periodic pass runs at steps 10 and 20.
    let val_tokens: Vec<u32> = (0..49u32).map(|i| (i % 4) + 1).collect();
    opts.val_data = Some(ValidationData::new(val_tokens, 3));
    opts.val_every = 10;

    let report = run(&opts, &fixed_tokens()).expect("validation run failed");
    let val_loss = report
        .final_val_loss
        .expect("the final step must produce a val_loss");
    assert!(
        val_loss.is_finite() && val_loss > 0.0,
        "val_loss must be a finite positive NLL, got {val_loss}"
    );
    assert!(report.final_loss.is_finite());

    let csv_path = std::path::PathBuf::from(format!("{}.loss_curve.csv", output.display()));
    let csv = std::fs::read_to_string(&csv_path).expect("loss CSV must exist");
    assert_eq!(csv.lines().next(), Some("step,train_loss,val_loss"));
    let step_10 = csv
        .lines()
        .find(|line| line.starts_with("10,"))
        .expect("step 10 row");
    let step_20 = csv
        .lines()
        .find(|line| line.starts_with("20,"))
        .expect("step 20 row");
    assert!(
        step_10.split(',').nth(2).is_some_and(|v| !v.is_empty()),
        "step 10 has no validation column: {step_10}"
    );
    assert!(
        step_20.split(',').nth(2).is_some_and(|v| !v.is_empty()),
        "step 20 has no validation column: {step_20}"
    );

    let _ = std::fs::remove_dir_all(output.parent().expect("checkpoint has a parent"));
}

/// RiRoPE (arXiv 2611.37952) must work end to end through the CLI training
/// path: `--rirope-block-size` trains, reduces loss, and refuses resume.
#[test]
fn train_loop_with_rirope_reduces_loss() {
    let output = temp_checkpoint("rirope");
    let mut opts = options(300, output.clone());
    opts.rirope_block_size = Some(8);
    let report = run(&opts, &fixed_tokens()).expect("RiRoPE training failed");

    println!(
        "initial_loss={:.6} final_loss={:.6}",
        report.initial_loss, report.final_loss
    );
    assert!(
        report.final_loss < report.initial_loss,
        "loss did not decrease with RiRoPE: {} -> {}",
        report.initial_loss,
        report.final_loss
    );
    assert!(report.params_changed, "parameters did not change");
    assert!(output.exists(), "checkpoint was not written");

    let _ = std::fs::remove_dir_all(output.parent().expect("checkpoint has a parent"));
}

/// The CLI training path must support the DMTP auxiliary head end to end:
/// `--mtp-loss-weight` equivalent trains, reduces loss, and writes a
/// checkpoint whose parameter count includes the MTP tensors.
#[test]
fn train_loop_with_mtp_reduces_loss() {
    let output = temp_checkpoint("mtp");
    let mut opts = options(300, output.clone());
    opts.mtp_loss_weight = Some(0.5);
    let report = run(&opts, &fixed_tokens()).expect("MTP training failed");

    println!(
        "initial_loss={:.6} final_loss={:.6} params={}",
        report.initial_loss, report.final_loss, report.parameter_count
    );
    assert!(
        report.final_loss < report.initial_loss,
        "loss did not decrease with MTP: {} -> {}",
        report.initial_loss,
        report.final_loss
    );
    assert!(report.params_changed, "parameters did not change");
    // The MTP module adds 2h + 2h*h parameters (norm + projection).
    let h = tiny_config().hidden;
    assert!(
        report.parameter_count >= 2 * h + 2 * h * h,
        "parameter count {} too small for an MTP module",
        report.parameter_count
    );
    assert!(output.exists(), "checkpoint was not written");

    let _ = std::fs::remove_dir_all(output.parent().expect("checkpoint has a parent"));
}

/// RiRoPE cannot be bolted onto a checkpoint that was trained without it:
/// the reindexing is native, so the phase geometry has to be present from the
/// first step. Enabling it on resume is refused by flag name.
#[test]
fn train_loop_refuses_enabling_rirope_on_resume() {
    let output = temp_checkpoint("rirope-resume");
    let report = run(&options(5, output.clone()), &fixed_tokens()).expect("training failed");
    assert!(report.total_step > 0);

    let mut opts = options(5, temp_checkpoint("rirope-resume-2"));
    opts.rirope_block_size = Some(8);
    opts.resume = Some(output.clone());
    let err = run(&opts, &fixed_tokens()).expect_err("resume with RiRoPE must be refused");
    assert!(
        format!("{err:?}").contains("rirope"),
        "unexpected error: {err:?}"
    );

    let _ = std::fs::remove_dir_all(output.parent().expect("checkpoint has a parent"));
    let _ = std::fs::remove_dir_all(opts.output.parent().expect("checkpoint has a parent"));
}

/// MTP cannot be bolted onto a checkpoint that was trained without it: the
/// module has to exist from the first step. Enabling it on resume is refused
/// by flag name.
#[test]
fn train_loop_refuses_enabling_mtp_on_resume() {
    let output = temp_checkpoint("mtp-resume");
    let report = run(&options(5, output.clone()), &fixed_tokens()).expect("training failed");
    assert!(report.total_step > 0);

    let mut opts = options(5, temp_checkpoint("mtp-resume-2"));
    opts.mtp_loss_weight = Some(0.5);
    opts.resume = Some(output.clone());
    let err = run(&opts, &fixed_tokens()).expect_err("resume with MTP must be refused");
    assert!(
        format!("{err:?}").contains("mtp"),
        "unexpected error: {err:?}"
    );

    let _ = std::fs::remove_dir_all(output.parent().expect("checkpoint has a parent"));
    let _ = std::fs::remove_dir_all(opts.output.parent().expect("checkpoint has a parent"));
}

/// A checkpoint created with MTP + RiRoPE must resume: the loader rebuilds
/// both from the version 6 header, the CPU loop continues one finite step, and
/// the stored specs can be repeated on the CLI only when they match exactly.
#[test]
fn resume_with_mtp_and_rirope_continues_and_refuses_mismatches() {
    let output = temp_checkpoint("mtp-rirope-resume");
    let mut first_opts = options(1, output.clone());
    first_opts.mtp_loss_weight = Some(0.5);
    first_opts.rirope_block_size = Some(8);
    first_opts.rirope_anchor_stride = Some(16);
    let first = run(&first_opts, &fixed_tokens()).expect("MTP+RiRoPE training failed");
    assert_eq!(first.total_step, 1);

    // Omit both flags: the checkpoint's stored specs are used as-is.
    let mut resumed = options(1, temp_checkpoint("mtp-rirope-resume-2"));
    resumed.resume = Some(output.clone());
    let report = run(&resumed, &fixed_tokens()).expect("stored-feature resume failed");
    assert_eq!(report.resumed_from, 1);
    assert_eq!(report.total_step, 2);
    assert!(report.initial_loss.is_finite());
    assert!(report.final_loss.is_finite());

    // Passing the same specs explicitly is accepted.
    let mut explicit = resumed.clone();
    explicit.output = temp_checkpoint("mtp-rirope-resume-3");
    explicit.mtp_loss_weight = Some(0.5);
    explicit.rirope_block_size = Some(8);
    explicit.rirope_anchor_stride = Some(16);
    run(&explicit, &fixed_tokens()).expect("matching feature flags must resume");

    // A different MTP weight is refused by flag name.
    let mut wrong_mtp = explicit.clone();
    wrong_mtp.output = temp_checkpoint("mtp-rirope-resume-4");
    wrong_mtp.mtp_loss_weight = Some(0.25);
    let err = run(&wrong_mtp, &fixed_tokens()).expect_err("MTP weight mismatch must refuse");
    assert!(
        err.to_string().contains("--mtp-loss-weight"),
        "error does not name --mtp-loss-weight: {err}"
    );

    // A different RiRoPE spec is refused by flag name.
    let mut wrong_rirope = explicit.clone();
    wrong_rirope.output = temp_checkpoint("mtp-rirope-resume-5");
    wrong_rirope.rirope_block_size = Some(4);
    let err = run(&wrong_rirope, &fixed_tokens()).expect_err("RiRoPE mismatch must refuse");
    assert!(
        err.to_string().contains("--rirope-block-size"),
        "error does not name --rirope-block-size: {err}"
    );

    for name in [
        "mtp-rirope-resume",
        "mtp-rirope-resume-2",
        "mtp-rirope-resume-3",
        "mtp-rirope-resume-4",
        "mtp-rirope-resume-5",
    ] {
        let _ = std::fs::remove_dir_all(
            temp_checkpoint(name)
                .parent()
                .expect("checkpoint has a parent"),
        );
    }
}
