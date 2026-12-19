//! Exponential restart backoff.
//!
//! A worker that crashes immediately is retried quickly (100 ms by default),
//! then at `factor^n` intervals capped at 30 s so a permanently broken worker
//! cannot spin the supervisor. The counter resets only after a worker has been
//! healthy for a while, so a crash loop that occasionally survives one health
//! probe still backs off.

use std::time::Duration;

/// Default first delay after a crash.
pub const DEFAULT_BASE: Duration = Duration::from_millis(100);
/// Default multiplier between attempts.
pub const DEFAULT_FACTOR: u32 = 2;
/// Default ceiling between attempts.
pub const DEFAULT_CAP: Duration = Duration::from_secs(30);

/// Restart backoff state machine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Backoff {
    base: Duration,
    factor: u32,
    cap: Duration,
    failures: u32,
}

impl Backoff {
    /// New backoff with an explicit shape. `factor` below 1 is clamped to 1.
    pub fn new(base: Duration, factor: u32, cap: Duration) -> Self {
        Self {
            base,
            factor: factor.max(1),
            cap,
            failures: 0,
        }
    }

    /// The supervisor defaults: 100 ms, x2, 30 s cap.
    pub fn defaults() -> Self {
        Self::new(DEFAULT_BASE, DEFAULT_FACTOR, DEFAULT_CAP)
    }

    /// Consecutive failures since the last reset.
    pub fn failures(&self) -> u32 {
        self.failures
    }

    /// Delay that the next restart will wait, without advancing the counter.
    pub fn peek_delay(&self) -> Duration {
        self.delay_for(self.failures)
    }

    fn delay_for(&self, failures: u32) -> Duration {
        // Saturating arithmetic: `saturating_mul` on a Duration cannot overflow,
        // and the loop is bounded so a huge failure count is O(31), not O(n).
        let mut delay = self.base;
        for _ in 0..failures.min(31) {
            if delay >= self.cap {
                return self.cap;
            }
            delay = delay.saturating_mul(self.factor);
        }
        delay.min(self.cap)
    }

    /// Return the delay for this failure and advance the counter.
    pub fn next_delay(&mut self) -> Duration {
        let delay = self.delay_for(self.failures);
        self.failures = self.failures.saturating_add(1);
        delay
    }

    /// Forget past failures (worker proved healthy, or an operator asked).
    pub fn reset(&mut self) {
        self.failures = 0;
    }

    /// Reset only when the worker has been healthy for `healthy_after`.
    ///
    /// `uptime` is how long the worker ran; `healthy` is whether it was still
    /// passing health checks when it was observed.
    pub fn observe(&mut self, uptime: Duration, healthy: bool, healthy_after: Duration) {
        if healthy && uptime >= healthy_after {
            self.reset();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }

    #[test]
    fn doubles_from_base_and_caps() {
        let mut backoff = Backoff::new(ms(100), 2, Duration::from_secs(30));
        let expected = [
            100, 200, 400, 800, 1_600, 3_200, 6_400, 12_800, 25_600, 30_000, 30_000,
        ];
        for want in expected {
            assert_eq!(backoff.next_delay(), ms(want));
        }
        assert_eq!(backoff.failures(), expected.len() as u32);
    }

    #[test]
    fn reset_starts_from_base_again() {
        let mut backoff = Backoff::defaults();
        for _ in 0..5 {
            backoff.next_delay();
        }
        assert!(backoff.peek_delay() > DEFAULT_BASE);
        backoff.reset();
        assert_eq!(backoff.failures(), 0);
        assert_eq!(backoff.peek_delay(), DEFAULT_BASE);
        assert_eq!(backoff.next_delay(), DEFAULT_BASE);
    }

    #[test]
    fn observe_resets_only_after_a_healthy_period() {
        let mut backoff = Backoff::defaults();
        backoff.next_delay();
        backoff.next_delay();
        // Short life, even if healthy, keeps the backoff.
        backoff.observe(ms(10), true, Duration::from_secs(30));
        assert_eq!(backoff.failures(), 2);
        // Unhealthy long life keeps it too.
        backoff.observe(Duration::from_secs(60), false, Duration::from_secs(30));
        assert_eq!(backoff.failures(), 2);
        // Healthy for long enough resets.
        backoff.observe(Duration::from_secs(60), true, Duration::from_secs(30));
        assert_eq!(backoff.failures(), 0);
    }

    #[test]
    fn factor_one_is_flat_and_zero_factor_is_clamped() {
        let mut flat = Backoff::new(ms(250), 1, Duration::from_secs(10));
        assert_eq!(flat.next_delay(), ms(250));
        assert_eq!(flat.next_delay(), ms(250));

        let mut clamped = Backoff::new(ms(250), 0, Duration::from_secs(10));
        assert_eq!(clamped.next_delay(), ms(250));
        assert_eq!(clamped.next_delay(), ms(250));
    }
}
