//! Worker health checks.
//!
//! The supervisor polls an HTTP endpoint on an interval and feeds the boolean
//! result into [`HealthState`], a small pure state machine. The machine decides
//! when an unhealthy worker has failed for long enough to be killed. Keeping
//! the timing policy here (instead of in the async loop) makes it testable
//! without a server or a clock.

use std::time::{Duration, Instant};

/// What the supervisor should do after an observation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HealthAction {
    /// Keep the worker running.
    Keep,
    /// The worker has been unhealthy for at least the timeout: kill it.
    Kill,
}

/// Health state of one worker.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HealthState {
    timeout: Duration,
    last_ok: Option<Instant>,
    /// Start of the current unhealthy streak. Set by [`Self::arm`] at spawn so
    /// a worker that never becomes healthy is killed after the timeout, not
    /// one probe interval later.
    unhealthy_since: Option<Instant>,
    consecutive_failures: u32,
}

impl HealthState {
    pub fn new(timeout: Duration) -> Self {
        Self {
            timeout,
            last_ok: None,
            unhealthy_since: None,
            consecutive_failures: 0,
        }
    }

    pub fn timeout(&self) -> Duration {
        self.timeout
    }

    pub fn last_ok(&self) -> Option<Instant> {
        self.last_ok
    }

    pub fn consecutive_failures(&self) -> u32 {
        self.consecutive_failures
    }

    /// Whether the last observation was a success.
    pub fn is_healthy(&self) -> bool {
        self.last_ok.is_some() && self.unhealthy_since.is_none()
    }

    /// Start watching a freshly spawned worker. The unhealthy clock starts now
    /// so `--health-timeout` bounds startup too.
    pub fn arm(&mut self, now: Instant) {
        self.last_ok = None;
        self.unhealthy_since = Some(now);
        self.consecutive_failures = 0;
    }

    /// Forget everything (worker replaced).
    pub fn reset(&mut self) {
        self.last_ok = None;
        self.unhealthy_since = None;
        self.consecutive_failures = 0;
    }

    /// Feed one probe result at `now`.
    pub fn observe(&mut self, now: Instant, healthy: bool) -> HealthAction {
        if healthy {
            self.last_ok = Some(now);
            self.unhealthy_since = None;
            self.consecutive_failures = 0;
            return HealthAction::Keep;
        }
        self.consecutive_failures = self.consecutive_failures.saturating_add(1);
        match self.unhealthy_since {
            None => {
                self.unhealthy_since = Some(now);
                HealthAction::Keep
            }
            Some(since) if now.saturating_duration_since(since) >= self.timeout => {
                HealthAction::Kill
            }
            Some(_) => HealthAction::Keep,
        }
    }

    /// How long the current unhealthy streak has lasted, if there is one.
    pub fn unhealthy_for(&self, now: Instant) -> Option<Duration> {
        self.unhealthy_since
            .map(|since| now.saturating_duration_since(since))
    }
}

/// Probe one HTTP endpoint. `Ok(true)` is a 2xx, `Ok(false)` a non-2xx status,
/// `Err` a transport failure (connection refused, timeout, bad URL, ...).
pub fn probe_http(url: &str, timeout: Duration) -> Result<bool, String> {
    let agent = ureq::AgentBuilder::new().timeout(timeout).build();
    match agent.get(url).call() {
        Ok(response) => Ok((200..300).contains(&response.status())),
        Err(ureq::Error::Status(code, _)) => Ok((200..300).contains(&code)),
        Err(ureq::Error::Transport(error)) => Err(error.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn secs(n: u64) -> Duration {
        Duration::from_secs(n)
    }

    #[test]
    fn healthy_worker_stays_up() {
        let now = Instant::now();
        let mut health = HealthState::new(secs(10));
        health.arm(now);
        assert!(!health.is_healthy());
        assert_eq!(health.observe(now + secs(1), true), HealthAction::Keep);
        assert!(health.is_healthy());
        assert_eq!(health.observe(now + secs(2), true), HealthAction::Keep);
        assert_eq!(health.consecutive_failures(), 0);
    }

    #[test]
    fn fails_only_after_the_timeout() {
        let now = Instant::now();
        let mut health = HealthState::new(secs(10));
        health.arm(now);
        // Failures before the timeout keep the worker.
        assert_eq!(health.observe(now + secs(2), false), HealthAction::Keep);
        assert_eq!(health.observe(now + secs(9), false), HealthAction::Keep);
        // At the timeout it is killed.
        assert_eq!(health.observe(now + secs(10), false), HealthAction::Kill);
        assert_eq!(health.consecutive_failures(), 3);
    }

    #[test]
    fn recovery_clears_the_kill_timer() {
        let now = Instant::now();
        let mut health = HealthState::new(secs(10));
        health.arm(now);
        assert_eq!(health.observe(now + secs(9), false), HealthAction::Keep);
        assert_eq!(health.observe(now + secs(10), true), HealthAction::Keep);
        assert!(health.is_healthy());
        // A new failure streak starts from scratch.
        assert_eq!(health.observe(now + secs(11), false), HealthAction::Keep);
        assert_eq!(health.observe(now + secs(20), false), HealthAction::Keep);
        assert_eq!(health.observe(now + secs(21), false), HealthAction::Kill);
    }

    #[test]
    fn arm_bounds_startup() {
        let now = Instant::now();
        let mut health = HealthState::new(secs(5));
        health.arm(now);
        // Never probed successfully, never even probed: still killed at the
        // timeout once a failing probe arrives.
        assert_eq!(health.observe(now + secs(5), false), HealthAction::Kill);
    }

    #[test]
    fn reset_forgets_previous_worker() {
        let now = Instant::now();
        let mut health = HealthState::new(secs(5));
        health.arm(now);
        health.observe(now + secs(6), false);
        assert_eq!(health.observe(now + secs(6), false), HealthAction::Kill);
        health.reset();
        assert!(!health.is_healthy());
        assert_eq!(health.unhealthy_for(now), None);
        assert_eq!(health.consecutive_failures(), 0);
    }

    #[test]
    fn malformed_url_is_a_transport_error() {
        // No server is contacted: the URL does not parse.
        assert!(probe_http("not a url", Duration::from_millis(50)).is_err());
    }
}
