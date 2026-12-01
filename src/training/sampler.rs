//! Deterministic, shuffled window sampling for the training loops.
//!
//! One optimizer step consumes `batch_size` *new* windows. The old loops used
//! `((step - 1) % windows_per_epoch) + b`, so consecutive steps overlapped by
//! `batch_size - 1` windows: a 500-step run at batch 4 saw 503 windows and
//! replayed each of them about four times, all inside the first slice of the
//! corpus. That is a corpus-order bug, not a learning-rate bug.
//!
//! This sampler keeps a per-epoch permutation of the window indices. The first
//! window of step `s` (1-based) is at flat position `(s - 1) * batch_size` in
//! the concatenation of the shuffled epochs. A batch that reaches the end of
//! an epoch continues into the next epoch's permutation explicitly; it never
//! wraps inside one permutation, because wrapping would repeat a window before
//! the epoch was complete.
//!
//! The permutation is derived from the saved seed and the epoch number, so a
//! checkpoint only has to store the seed. Resuming at step `s + 1` recreates
//! the same permutation and starts at the next window, with nothing skipped and
//! nothing replayed.

/// A deterministic permutation of the window indices.
#[derive(Debug, Clone)]
pub struct WindowSampler {
    windows_per_epoch: usize,
    batch_size: usize,
    seed: u64,
}

impl WindowSampler {
    /// `windows_per_epoch` must be non-zero and `batch_size` must be positive.
    pub fn new(seed: u64, windows_per_epoch: usize, batch_size: usize) -> Self {
        assert!(windows_per_epoch > 0, "windows_per_epoch must be > 0");
        assert!(batch_size > 0, "batch_size must be > 0");
        Self {
            windows_per_epoch,
            batch_size,
            seed,
        }
    }

    pub fn seed(&self) -> u64 {
        self.seed
    }

    pub fn windows_per_epoch(&self) -> usize {
        self.windows_per_epoch
    }

    pub fn batch_size(&self) -> usize {
        self.batch_size
    }

    /// The shuffled window order for one epoch, independent of the step.
    ///
    /// Epoch `e` uses `SplitMix64(seed ^ mix(e))`, so every epoch is a fresh
    /// permutation while the whole sequence stays reproducible from the seed.
    pub fn permutation(&self, epoch: u64) -> Vec<usize> {
        let mut order: Vec<usize> = (0..self.windows_per_epoch).collect();
        let mut rng = SplitMix64::new(self.seed ^ epoch_mix(epoch));
        // Fisher-Yates. `rng` is a fixed algorithm, not `rand`'s default RNG,
        // so a future dependency bump cannot silently change the data order.
        for i in (1..order.len()).rev() {
            let j = (rng.next_u64() % (i as u64 + 1)) as usize;
            order.swap(i, j);
        }
        order
    }

    /// Flat position and epoch for the first window of a 1-based step.
    ///
    /// `flat = (step - 1) * batch_size`; the epoch is `flat / W` and the
    /// offset inside that epoch's permutation is `flat % W`. This is the
    /// explicit epoch boundary the old cursor did not have.
    pub fn first_window_position(&self, step: u64) -> (u64, usize) {
        let flat = step
            .saturating_sub(1)
            .saturating_mul(self.batch_size as u64);
        let epoch = flat / self.windows_per_epoch as u64;
        let offset = (flat % self.windows_per_epoch as u64) as usize;
        (epoch, offset)
    }

    /// The `batch_size` window indices consumed by a 1-based step.
    ///
    /// A batch may cross one or more epoch boundaries when `batch_size` is a
    /// large fraction of the corpus. Each part belongs to a different shuffled
    /// epoch, so no window repeats inside any one epoch.
    pub fn windows_for_step(&self, step: u64) -> Vec<usize> {
        let (mut epoch, mut offset) = self.first_window_position(step);
        let mut windows = Vec::with_capacity(self.batch_size);
        let mut order = self.permutation(epoch);
        for _ in 0..self.batch_size {
            if offset == self.windows_per_epoch {
                epoch += 1;
                order = self.permutation(epoch);
                offset = 0;
            }
            windows.push(order[offset]);
            offset += 1;
        }
        windows
    }

    /// Number of distinct global window indices visited by `steps` complete
    /// steps starting at step 1.
    ///
    /// Within one epoch every window appears once. A run shorter than an epoch
    /// therefore sees exactly `steps * batch_size` distinct windows; a longer
    /// run eventually sees all of them. This is the invariant the old cursor
    /// broke (`min(W, steps)` instead of `min(W, steps * batch_size)`).
    pub fn unique_windows_after(&self, steps: u64) -> u64 {
        let visits = steps.saturating_mul(self.batch_size as u64);
        visits.min(self.windows_per_epoch as u64)
    }
}

fn epoch_mix(epoch: u64) -> u64 {
    // A non-zero odd constant, so epoch 0 still mixes the seed and consecutive
    // epochs do not differ by a single low bit.
    epoch.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03
}

/// The same SplitMix64 the model initialiser uses. Kept local so this module
/// owns its sampling contract; the numbers are part of the checkpoint's
/// reproducible data order.
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    const SEQ_LEN: u64 = 128;

    #[test]
    fn a_step_consumes_batch_size_new_windows() {
        let sampler = WindowSampler::new(42, 10_000, 4);
        let mut seen = HashSet::new();
        let mut previous: Option<Vec<usize>> = None;

        for step in 1..=10 {
            let windows = sampler.windows_for_step(step);
            assert_eq!(windows.len(), 4, "step {step} did not consume a batch");
            assert_eq!(
                windows.iter().copied().collect::<HashSet<_>>().len(),
                4,
                "step {step} repeated a window inside the batch"
            );
            for window in &windows {
                assert!(
                    seen.insert(*window),
                    "step {step} replayed window {window}, which an earlier step already used"
                );
            }
            if let Some(previous) = &previous {
                assert!(
                    previous.iter().all(|w| !windows.contains(w)),
                    "step {step} overlapped the previous batch"
                );
            }
            previous = Some(windows);
        }
        assert_eq!(seen.len(), 40, "10 steps x batch 4 must touch 40 windows");
    }

    #[test]
    fn unique_tokens_equal_steps_times_batch_times_seq() {
        let steps = 10u64;
        let batch = 4u64;
        let sampler = WindowSampler::new(7, 10_000, batch as usize);

        let unique_windows = sampler.unique_windows_after(steps);
        let token_passes = steps * batch;
        let unique_tokens = unique_windows * SEQ_LEN;

        assert_eq!(unique_windows, steps * batch);
        assert_eq!(unique_tokens, token_passes * SEQ_LEN);
        // The old cursor consumed `steps` windows, not `steps * batch`.
        assert_ne!(unique_windows, steps);
    }

    #[test]
    fn an_epoch_covers_every_window_once() {
        let windows = 64usize;
        let sampler = WindowSampler::new(0x5EED, windows, 1);
        let order = sampler.permutation(0);

        assert_eq!(order.len(), windows);
        let unique: HashSet<usize> = order.iter().copied().collect();
        assert_eq!(unique.len(), windows, "a permutation repeated an index");
        assert_eq!(
            unique,
            (0..windows).collect(),
            "a permutation skipped an index"
        );

        // Reproducible from the seed, and actually shuffled rather than file
        // order for a corpus this size.
        assert_eq!(order, WindowSampler::new(0x5EED, windows, 1).permutation(0));
        assert_ne!(order, (0..windows).collect::<Vec<_>>());
        assert_ne!(order, WindowSampler::new(0x5EEE, windows, 1).permutation(0));
    }

    #[test]
    fn resume_continues_the_same_permutation() {
        let windows = 16usize;
        let batch = 4usize;
        let seed = 99u64;

        // Steps 1..=3 consume the first 12 windows. A checkpoint at step 3
        // stores `seed`; the resumed loop starts at step 4 with that seed.
        let before = WindowSampler::new(seed, windows, batch);
        let mut seen = HashSet::new();
        for step in 1..=3 {
            for window in before.windows_for_step(step) {
                assert!(seen.insert(window));
            }
        }
        assert_eq!(seen.len(), 12);

        let after = WindowSampler::new(seed, windows, batch);
        for step in 4..=4 {
            for window in after.windows_for_step(step) {
                assert!(
                    seen.insert(window),
                    "resume replayed window {window} from before the checkpoint"
                );
            }
        }
        assert_eq!(seen.len(), windows, "resume skipped a window");

        // A different seed would restart the permutation; the stored seed is
        // what makes the resumed order identical.
        let wrong_seed = WindowSampler::new(seed + 1, windows, batch);
        assert_ne!(
            wrong_seed.windows_for_step(4),
            after.windows_for_step(4),
            "the permutation must depend on the saved seed"
        );
    }

    #[test]
    fn a_batch_crossing_an_epoch_boundary_uses_the_next_permutation_explicitly() {
        let sampler = WindowSampler::new(3, 10, 4);
        let step_two = sampler.windows_for_step(2);
        // Flat positions 4..8, still inside epoch 0.
        assert_eq!(step_two, sampler.permutation(0)[4..8].to_vec());

        let step_three = sampler.windows_for_step(3);
        // Flat positions 8, 9, 10, 11: two from epoch 0, two from epoch 1.
        let mut expected = sampler.permutation(0)[8..10].to_vec();
        expected.extend_from_slice(&sampler.permutation(1)[0..2]);
        assert_eq!(step_three, expected);
    }
}
