//! Real, reversible mid-session weight trials.
//!
//! A *trial* answers one question with measured numbers: does this candidate
//! adapter produce a lower next-token loss than the frozen base model on a
//! probe set? The candidate is a LoRA sidecar (`y = W·x + scale·B·(A·x)`), so
//! enabling it does not touch a single base weight. Disabling it restores the
//! base forward bit-for-bit — no copy, no de-quantise, no re-quantise.
//!
//! This module is deliberately model-agnostic. Anything that can expose
//! teacher-forced logits and toggle a candidate implements [`TrialModel`].
//! [`RealTrialEvaluator`] then computes mean cross-entropy over a [`ProbeSet`]
//! with the candidate off, on, and off again:
//!
//! ```text
//! baseline_loss = mean CE(base logits, probe targets)
//! trial_loss    = mean CE(base + LoRA logits, probe targets)
//! delta         = trial_loss - baseline_loss      (negative = improvement)
//! passed        = delta < -min_improvement
//! ```
//!
//! Nothing here commits a change. A passing trial is permission to *consider*
//! shipping; the self-editing rule still requires merge → re-quantise →
//! evaluate the merged artefact (see `docs/weight-trial.md`).

use serde::{Deserialize, Serialize};
use std::io::BufRead;

// ---------------------------------------------------------------------------
// Probes
// ---------------------------------------------------------------------------

/// A set of tokenised probes evaluated teacher-forced.
///
/// The loss at position `t` predicts `tokens[t + 1]` from the prefix ending at
/// `t`, so a probe needs at least two tokens. Probes are independent: each one
/// starts a fresh KV cache, and no live session state is read or written.
#[derive(Debug, Clone)]
pub struct ProbeSet {
    probes: Vec<Vec<u32>>,
}

impl ProbeSet {
    /// Build directly from already-tokenised sequences.
    pub fn from_sequences(probes: Vec<Vec<u32>>) -> Result<Self, String> {
        if probes.is_empty() {
            return Err("probe set is empty".into());
        }
        for (i, p) in probes.iter().enumerate() {
            if p.len() < 2 {
                return Err(format!(
                    "probe {} has {} token(s); at least 2 are needed for teacher forcing",
                    i,
                    p.len()
                ));
            }
        }
        Ok(Self { probes })
    }

    /// Load JSONL probes. Each line is either `{"tokens": [..]}` or
    /// `{"text": "..."}`; text lines are tokenised by `encode`.
    pub fn from_jsonl_with<F>(path: &std::path::Path, encode: F) -> Result<Self, String>
    where
        F: Fn(&str) -> Vec<u32>,
    {
        let file = std::fs::File::open(path)
            .map_err(|e| format!("open probes {}: {}", path.display(), e))?;
        let mut probes = Vec::new();
        for (line_no, line) in std::io::BufReader::new(file).lines().enumerate() {
            let line = line.map_err(|e| format!("read probes: {}", e))?;
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let value: serde_json::Value = serde_json::from_str(trimmed)
                .map_err(|e| format!("probe line {}: {}", line_no + 1, e))?;
            if let Some(tokens) = value.get("tokens") {
                let ids: Vec<u32> = serde_json::from_value(tokens.clone())
                    .map_err(|e| format!("probe line {}: bad tokens: {}", line_no + 1, e))?;
                probes.push(ids);
            } else if let Some(text) = value.get("text").and_then(|v| v.as_str()) {
                let ids = encode(text);
                if ids.len() < 2 {
                    return Err(format!(
                        "probe line {} tokenised to {} token(s)",
                        line_no + 1,
                        ids.len()
                    ));
                }
                probes.push(ids);
            } else {
                return Err(format!(
                    "probe line {}: expected {{\"text\": ...}} or {{\"tokens\": [...]}}",
                    line_no + 1
                ));
            }
        }
        Self::from_sequences(probes)
    }

    /// Load JSONL probes that already contain token ids. Lines with `text`
    /// are rejected with a clear error.
    pub fn from_jsonl(path: &std::path::Path) -> Result<Self, String> {
        let file = std::fs::File::open(path)
            .map_err(|e| format!("open probes {}: {}", path.display(), e))?;
        let mut probes = Vec::new();
        for (line_no, line) in std::io::BufReader::new(file).lines().enumerate() {
            let line = line.map_err(|e| format!("read probes: {}", e))?;
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let value: serde_json::Value = serde_json::from_str(trimmed)
                .map_err(|e| format!("probe line {}: {}", line_no + 1, e))?;
            let tokens = value.get("tokens").ok_or_else(|| {
                format!(
                    "probe line {}: text probes need a tokenizer; use {{\"tokens\": [...]}}",
                    line_no + 1
                )
            })?;
            probes.push(
                serde_json::from_value(tokens.clone())
                    .map_err(|e| format!("probe line {}: bad tokens: {}", line_no + 1, e))?,
            );
        }
        Self::from_sequences(probes)
    }

    /// Number of probes.
    pub fn len(&self) -> usize {
        self.probes.len()
    }

    /// Whether the set is empty (never true for a constructed set).
    pub fn is_empty(&self) -> bool {
        self.probes.is_empty()
    }

    /// The token sequences.
    pub fn probes(&self) -> &[Vec<u32>] {
        &self.probes
    }
}

// ---------------------------------------------------------------------------
// Report
// ---------------------------------------------------------------------------

/// Per-probe loss comparison.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProbeLoss {
    /// Probe index in the set.
    pub index: usize,
    /// Mean teacher-forced CE with the candidate off.
    pub baseline_loss: f32,
    /// Mean teacher-forced CE with the candidate on.
    pub trial_loss: f32,
    /// `trial_loss - baseline_loss`.
    pub delta: f32,
    /// Number of next-token predictions scored.
    pub tokens: usize,
}

/// Result of a real A/B trial.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrialReport {
    /// Mean CE over all scored tokens with the candidate off.
    pub baseline_loss: f32,
    /// Mean CE over all scored tokens with the candidate on.
    pub trial_loss: f32,
    /// `trial_loss - baseline_loss`; negative means lower loss (better).
    pub delta: f32,
    /// Number of probes evaluated.
    pub samples: usize,
    /// Total next-token predictions scored.
    pub tokens_evaluated: usize,
    /// Whether the candidate improved by at least the configured margin.
    pub passed: bool,
    /// Required loss reduction for a pass.
    pub min_improvement: f32,
    /// Per-probe values.
    pub per_probe: Vec<ProbeLoss>,
    /// Human-readable verdict.
    pub verdict: String,
}

impl TrialReport {
    /// Baseline perplexity, `exp(baseline_loss)`.
    pub fn baseline_perplexity(&self) -> f64 {
        (self.baseline_loss as f64).exp()
    }

    /// Candidate perplexity, `exp(trial_loss)`.
    pub fn trial_perplexity(&self) -> f64 {
        (self.trial_loss as f64).exp()
    }
}

/// A source of reversible A/B evaluation, as consumed by the guard.
///
/// `Send + Sync` keeps the guard usable inside the generator's worker thread.
pub trait TrialEvaluator: Send + Sync {
    /// Run the trial. Implementations must leave the candidate disabled.
    fn evaluate(&self) -> Result<TrialReport, String>;
}

// ---------------------------------------------------------------------------
// Model abstraction
// ---------------------------------------------------------------------------

/// A model that can run a teacher-forced forward and toggle a sidecar.
///
/// `logits` returns row-major `[tokens.len() * vocab_size]` logits for every
/// position. Implementations must not retain or disturb generation state.
pub trait TrialModel {
    /// Vocabulary size (logits row width).
    fn vocab_size(&self) -> usize;
    /// Teacher-forced logits for the whole sequence.
    fn logits(&self, tokens: &[u32]) -> Vec<f32>;
    /// Enable or disable the candidate path *without* mutating base weights.
    fn set_candidate_enabled(&self, enabled: bool);
    /// Whether a candidate adapter is loaded.
    fn candidate_available(&self) -> bool;
}

// ---------------------------------------------------------------------------
// Loss
// ---------------------------------------------------------------------------

/// Mean teacher-forced cross-entropy over `tokens[1..]`.
///
/// Returns `(mean_loss, sum_nll, count)`. Positions whose logits are missing or
/// whose target is outside the vocabulary are skipped rather than silently
/// scored as zero.
fn sequence_loss(logits: &[f32], tokens: &[u32], vocab: usize) -> Option<(f64, f64, usize)> {
    if tokens.len() < 2 || vocab == 0 {
        return None;
    }
    let needed = tokens.len() * vocab;
    if logits.len() < needed {
        return None;
    }
    let mut sum_nll = 0.0f64;
    let mut count = 0usize;
    for t in 0..tokens.len() - 1 {
        let target = tokens[t + 1] as usize;
        if target >= vocab {
            continue;
        }
        let row = &logits[t * vocab..(t + 1) * vocab];
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        if !max.is_finite() {
            continue;
        }
        let mut sum_exp = 0.0f64;
        for &l in row {
            sum_exp += ((l - max) as f64).exp();
        }
        if sum_exp <= 0.0 || !sum_exp.is_finite() {
            continue;
        }
        let log_prob = (row[target] - max) as f64 - sum_exp.ln();
        sum_nll -= log_prob;
        count += 1;
    }
    if count == 0 {
        None
    } else {
        Some((sum_nll / count as f64, sum_nll, count))
    }
}

// ---------------------------------------------------------------------------
// Real evaluator
// ---------------------------------------------------------------------------

/// Runs baseline vs candidate teacher-forced CE on a probe set.
pub struct RealTrialEvaluator<M: TrialModel> {
    model: M,
    probes: ProbeSet,
    /// Minimum loss reduction required to pass. `0.0` means any strict
    /// reduction passes; raise it to demand a material win.
    min_improvement: f32,
}

impl<M: TrialModel> RealTrialEvaluator<M> {
    pub fn new(model: M, probes: ProbeSet) -> Self {
        Self {
            model,
            probes,
            min_improvement: 0.0,
        }
    }

    pub fn with_min_improvement(mut self, min_improvement: f32) -> Self {
        self.min_improvement = min_improvement.max(0.0);
        self
    }

    pub fn model(&self) -> &M {
        &self.model
    }

    pub fn probes(&self) -> &ProbeSet {
        &self.probes
    }

    fn run(&self, enabled: bool) -> Result<Vec<(f32, usize)>, String> {
        self.model.set_candidate_enabled(enabled);
        let vocab = self.model.vocab_size();
        let mut out = Vec::with_capacity(self.probes.len());
        for (i, tokens) in self.probes.probes().iter().enumerate() {
            let logits = self.model.logits(tokens);
            let (mean, _nll, count) = sequence_loss(&logits, tokens, vocab).ok_or_else(|| {
                format!(
                    "probe {} produced no scorable positions (logits {} for {} tokens, vocab {})",
                    i,
                    logits.len(),
                    tokens.len(),
                    vocab
                )
            })?;
            out.push((mean as f32, count));
        }
        Ok(out)
    }
}

impl<M: TrialModel + Send + Sync> TrialEvaluator for RealTrialEvaluator<M> {
    fn evaluate(&self) -> Result<TrialReport, String> {
        if !self.model.candidate_available() {
            return Err("no candidate adapter is loaded".into());
        }

        // Baseline first, then candidate. Always restore the disabled state,
        // including on error, so a failed trial cannot leave the model changed.
        let baseline = self.run(false)?;
        let trial_result = self.run(true);
        self.model.set_candidate_enabled(false);
        let trial = trial_result?;

        debug_assert_eq!(baseline.len(), trial.len());
        let mut per_probe = Vec::with_capacity(baseline.len());
        let mut baseline_nll = 0.0f64;
        let mut trial_nll = 0.0f64;
        let mut total_tokens = 0usize;
        for (i, ((b, bt), (t, tt))) in baseline.iter().zip(trial.iter()).enumerate() {
            debug_assert_eq!(bt, tt);
            per_probe.push(ProbeLoss {
                index: i,
                baseline_loss: *b,
                trial_loss: *t,
                delta: *t - *b,
                tokens: *bt,
            });
            baseline_nll += *b as f64 * *bt as f64;
            trial_nll += *t as f64 * *tt as f64;
            total_tokens += *bt;
        }
        if total_tokens == 0 {
            return Err("trial scored zero tokens".into());
        }
        let baseline_loss = (baseline_nll / total_tokens as f64) as f32;
        let trial_loss = (trial_nll / total_tokens as f64) as f32;
        let delta = trial_loss - baseline_loss;
        let passed = delta < -self.min_improvement;

        let verdict = if !delta.is_finite() {
            "inconclusive: non-finite loss".to_string()
        } else if passed {
            format!(
                "PASS: loss {:.6} -> {:.6} (delta {:+.6}, perplexity {:.3} -> {:.3})",
                baseline_loss,
                trial_loss,
                delta,
                (baseline_loss as f64).exp(),
                (trial_loss as f64).exp()
            )
        } else if delta > 0.0 {
            format!(
                "FAIL: candidate degraded loss by {:+.6} (perplexity {:.3} -> {:.3})",
                delta,
                (baseline_loss as f64).exp(),
                (trial_loss as f64).exp()
            )
        } else {
            format!(
                "FAIL: delta {:+.6} is not below the required -{:.6}",
                delta, self.min_improvement
            )
        };

        Ok(TrialReport {
            baseline_loss,
            trial_loss,
            delta,
            samples: per_probe.len(),
            tokens_evaluated: total_tokens,
            passed,
            min_improvement: self.min_improvement,
            per_probe,
            verdict,
        })
    }
}

// ---------------------------------------------------------------------------
// Guard-compatible adapter
// ---------------------------------------------------------------------------

/// Adapt any [`TrialEvaluator`] into the guard's trial result shape without
/// changing the loss semantics.
impl<M: TrialModel + Send + Sync> RealTrialEvaluator<M> {
    /// Convenience: run and convert to the guard's `TrialResult`.
    pub fn guard_trial(
        &self,
        ewc_penalty: f32,
    ) -> Result<super::self_modification_guard::TrialResult, String> {
        let report = self.evaluate()?;
        Ok(super::self_modification_guard::TrialResult::from_report(
            &report,
            ewc_penalty,
        ))
    }
}

/// The GGUF/quantised path exposes its LoRA sidecar through this trait.
impl TrialModel for crate::model::gemma_mapper::MappedGemma4Model {
    fn vocab_size(&self) -> usize {
        self.config.vocab_size
    }

    fn logits(&self, tokens: &[u32]) -> Vec<f32> {
        crate::model::gemma_mapper::Gemma4Teacher::new(self.clone()).forward(tokens)
    }

    fn set_candidate_enabled(&self, enabled: bool) {
        self.set_lora_enabled(enabled);
    }

    fn candidate_available(&self) -> bool {
        self.has_lora_sidecar()
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::training::lora::{LoraConfig, LoraLayer};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Mutex;

    /// Frozen base linear layer with a LoRA sidecar. The base is a small
    /// deterministic projection; only the LoRA matrices change.
    struct ToyModel {
        base: Vec<f32>,
        in_f: usize,
        out_f: usize,
        vocab: usize,
        lora: Mutex<LoraLayer>,
        enabled: AtomicBool,
    }

    impl ToyModel {
        fn new(in_f: usize, out_f: usize, rank: usize, seed: u64) -> Self {
            // Deterministic pseudo-random base and targets. The base maps a
            // one-hot-ish embedding into logits so CE is well defined.
            let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let mut next = || {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 33) as f32 / (u32::MAX >> 1) as f32) - 1.0
            };
            let base = (0..in_f * out_f).map(|_| next() * 0.05).collect();
            let config = LoraConfig {
                rank,
                alpha: rank as f32,
                ..Default::default()
            };
            Self {
                base,
                in_f,
                out_f,
                vocab: out_f,
                lora: Mutex::new(LoraLayer::new(in_f, out_f, &config)),
                enabled: AtomicBool::new(false),
            }
        }

        fn logits_impl(&self, tokens: &[u32], include_lora: bool) -> Vec<f32> {
            let rows = tokens.len();
            // Embedding: one-hot in the first in_f dims (cyclic).
            let mut x = vec![0.0f32; rows * self.in_f];
            for (t, &tok) in tokens.iter().enumerate() {
                x[t * self.in_f + (tok as usize % self.in_f)] = 1.0;
            }
            let mut out = vec![0.0f32; rows * self.out_f];
            for t in 0..rows {
                for o in 0..self.out_f {
                    let mut sum = 0.0f32;
                    for d in 0..self.in_f {
                        sum += self.base[o * self.in_f + d] * x[t * self.in_f + d];
                    }
                    out[t * self.out_f + o] = sum;
                }
            }
            if include_lora {
                let lora = self.lora.lock().unwrap();
                let delta = lora.forward(&x, rows);
                for (o, d) in out.iter_mut().zip(delta.iter()) {
                    *o += *d;
                }
            }
            out
        }

        fn forward(&self, tokens: &[u32]) -> Vec<f32> {
            self.logits_impl(tokens, self.enabled.load(Ordering::Relaxed))
        }

        /// One SGD step on the probe set with the existing LoRA backward.
        fn train_step(&self, probes: &ProbeSet, lr: f32) {
            // Compute logits with the current LoRA path *before* taking the
            // adapter lock (forward needs the same lock).
            let prepared: Vec<(Vec<u32>, Vec<f32>, Vec<f32>)> = probes
                .probes()
                .iter()
                .map(|tokens| {
                    let mut x = vec![0.0f32; tokens.len() * self.in_f];
                    for (t, &tok) in tokens.iter().enumerate() {
                        x[t * self.in_f + (tok as usize % self.in_f)] = 1.0;
                    }
                    let logits = self.logits_impl(tokens, true);
                    (tokens.clone(), x, logits)
                })
                .collect();

            let mut lora = self.lora.lock().unwrap();
            lora.zero_grad();
            let mut rows = 0usize;
            for (tokens, x, logits) in prepared {
                let mut grad = vec![0.0f32; tokens.len() * self.out_f];
                for t in 0..tokens.len() - 1 {
                    let row = &logits[t * self.out_f..(t + 1) * self.out_f];
                    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let exps: Vec<f32> = row.iter().map(|l| (l - max).exp()).collect();
                    let sum: f32 = exps.iter().sum();
                    for o in 0..self.out_f {
                        grad[t * self.out_f + o] = exps[o] / sum;
                    }
                    let target = tokens[t + 1] as usize % self.out_f;
                    grad[t * self.out_f + target] -= 1.0;
                }
                lora.backward(&grad, &x, tokens.len());
                rows += tokens.len();
            }
            let scale = lr / rows.max(1) as f32;
            // Clone grads out before mutating weights.
            let (ga, gb) = {
                let (ga, gb) = lora.gradients();
                (ga.to_vec(), gb.to_vec())
            };
            for (w, g) in lora.lora_a_mut().iter_mut().zip(ga.iter()) {
                *w -= scale * g;
            }
            for (w, g) in lora.lora_b_mut().iter_mut().zip(gb.iter()) {
                *w -= scale * g;
            }
        }
    }

    impl TrialModel for ToyModel {
        fn vocab_size(&self) -> usize {
            self.vocab
        }
        fn logits(&self, tokens: &[u32]) -> Vec<f32> {
            self.forward(tokens)
        }
        fn set_candidate_enabled(&self, enabled: bool) {
            self.enabled.store(enabled, Ordering::Relaxed);
        }
        fn candidate_available(&self) -> bool {
            true
        }
    }

    fn probes() -> ProbeSet {
        ProbeSet::from_sequences(vec![
            vec![1, 2, 3, 4, 5, 6],
            vec![2, 4, 6, 8, 10],
            vec![3, 1, 4, 1, 5, 9, 2, 6],
        ])
        .unwrap()
    }

    #[test]
    fn zero_adapter_delta_is_zero_and_base_is_unchanged() {
        let model = ToyModel::new(16, 12, 4, 7);
        let probe_set = probes();
        let base_before = model.forward(&probe_set.probes()[0]);
        let ev = RealTrialEvaluator::new(model, probe_set);
        let report = ev.evaluate().unwrap();
        assert_eq!(
            report.delta, 0.0,
            "zero adapter must be exact: {:?}",
            report
        );
        assert!(!report.passed);
        assert_eq!(report.samples, 3);
        // Disable again and check the logits are bit-identical.
        assert!(!ev.model.enabled.load(Ordering::Relaxed));
        let base_after = ev.model.forward(&ev.probes().probes()[0]);
        assert_eq!(base_before, base_after);
    }

    #[test]
    fn random_large_adapter_worsens_loss_and_fails() {
        let model = ToyModel::new(16, 12, 4, 11);
        {
            let mut lora = model.lora.lock().unwrap();
            lora.lora_a_mut().fill(1.5);
            // Non-uniform B: a uniform shift would leave softmax and CE
            // unchanged, which would not exercise degradation.
            for (i, b) in lora.lora_b_mut().iter_mut().enumerate() {
                *b = ((i % 5) as f32 - 2.0) * 0.9;
            }
        }
        let ev = RealTrialEvaluator::new(model, probes());
        let report = ev.evaluate().unwrap();
        assert!(report.delta > 0.0, "expected worse loss, got {:?}", report);
        assert!(!report.passed);
        assert!(report.trial_loss > report.baseline_loss);
    }

    #[test]
    fn trained_adapter_improves_and_passes() {
        let model = ToyModel::new(24, 16, 4, 3);
        let probe_set = probes();
        for _ in 0..64 {
            model.train_step(&probe_set, 2.0);
        }
        let ev = RealTrialEvaluator::new(model, probe_set);
        let report = ev.evaluate().unwrap();
        assert!(
            report.delta < 0.0,
            "training should lower loss, got {:?}",
            report
        );
        assert!(report.passed, "trial should pass: {:?}", report);
        assert!(report.trial_perplexity() < report.baseline_perplexity());
    }

    #[test]
    fn guard_reports_real_numbers_not_simulation() {
        let model = ToyModel::new(16, 12, 4, 5);
        {
            let mut lora = model.lora.lock().unwrap();
            lora.lora_b_mut().fill(2.0);
        }
        let ev = RealTrialEvaluator::new(model, probes());
        let expected = ev.evaluate().unwrap();

        let mut guard =
            super::super::self_modification_guard::SelfModificationGuard::with_defaults();
        guard.set_trial_evaluator(Box::new(ev));
        let request = super::super::self_modification_guard::ModificationRequest {
            source: super::super::self_modification_guard::ModificationSource::ToolCall,
            adapter_id: Some("test".into()),
            importance: 0.5,
            learning_rate: 0.001,
            trigger_embedding: vec![],
            target_embedding: vec![],
        };
        let trial = guard.sandbox_trial(&request, 0.5);
        assert_eq!(trial.baseline_loss, Some(expected.baseline_loss));
        assert_eq!(trial.trial_loss, Some(expected.trial_loss));
        assert_eq!(trial.validation_samples, expected.samples);
        assert!(!trial.passed);
        // The old simulation would have produced a positive delta from
        // importance * learning_rate * 10 = 0.005.
        let simulated_delta = request.importance * request.learning_rate * 10.0;
        assert_ne!(trial.quality_delta, simulated_delta);
    }

    #[test]
    fn sequence_loss_skips_out_of_vocab_targets() {
        // vocab 3, logits uniform; token 9 is out of vocab and skipped.
        let logits = vec![0.0f32; 3 * 3];
        let (mean, _nll, count) = sequence_loss(&logits, &[0, 1, 9], 3).unwrap();
        assert_eq!(count, 1);
        assert!((mean - 3f64.ln()).abs() < 1e-5);
    }

    #[test]
    fn probe_set_rejects_short_probes() {
        let err = ProbeSet::from_sequences(vec![vec![1]]).unwrap_err();
        assert!(err.contains("at least 2"));
    }
}
