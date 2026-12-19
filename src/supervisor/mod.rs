//! Supervisor for self-improving mode.
//!
//! `ferrisres supervise` owns one listening TCP socket for its whole lifetime
//! and runs a worker process against it. The worker inherits the socket (fd 3,
//! `LISTEN_FDS=1`, `LISTEN_PID=<pid>`), so restarts and upgrades never drop the
//! port or race another process for the bind.
//!
//! Responsibilities:
//!
//! - **Ownership**: bind once in the supervisor; hand the fd to every worker.
//! - **Supervision**: restart crashed workers with exponential backoff
//!   (100 ms base, x2, 30 s cap), reset only after a healthy period.
//! - **Health**: poll an HTTP endpoint; kill a worker that stays unhealthy for
//!   `--health-timeout`.
//! - **Gated upgrade**: on SIGHUP (or the `upgrade` control command), build,
//!   verify, drain, atomically swap the binary, restart, health-check, and roll
//!   back on failure.
//! - **Audit**: append every event as one JSONL record.
//!
//! Signals: SIGTERM/SIGINT stop the supervisor and are forwarded to the
//! worker; SIGHUP starts an upgrade. A worker runs in its own process group so
//! terminal signals reach the supervisor, which decides what to forward.
//!
//! See `docs/supervisor.md` for the design and the upgrade protocol.

pub mod audit;
pub mod backoff;
pub mod health;
pub mod upgrade;
pub mod worker;

pub use audit::{AuditEvent, AuditLog, AuditRecord};
pub use backoff::Backoff;
pub use health::{probe_http, HealthAction, HealthState};
pub use upgrade::{after_health, after_verify, AfterHealth, AfterVerify, BinarySwap};
pub use worker::{send_signal, split_command_line, terminate, WorkerCommand, WorkerHandle};

use std::io;
use std::net::{SocketAddr, TcpListener};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use tokio::signal::unix::{signal, SignalKind};
use tokio::time::MissedTickBehavior;

/// Set once a process has taken ownership of the inherited listening fd, so a
/// second call cannot double-close it.
static INHERITED_LISTENER_TAKEN: AtomicBool = AtomicBool::new(false);

/// Adopt the listening socket handed over by a supervisor.
///
/// Reads the systemd-style environment: `LISTEN_FDS` (must be >= 1),
/// `LISTEN_PID` (when set, must be this process), and `LISTEN_FD` (default 3).
/// The socket is switched to non-blocking so tokio can wrap it.
///
/// Returns `None` when no socket was handed over or it was already taken. The
/// environment is a contract: only set `LISTEN_FDS` when fd 3 really is a
/// listening socket.
///
/// A server adopts it like this:
///
/// ```no_run
/// # async fn run(addr: std::net::SocketAddr) -> std::io::Result<()> {
/// let listener = match ferrisres::supervisor::inherited_listener() {
///     Some(listener) => tokio::net::TcpListener::from_std(listener)?,
///     None => tokio::net::TcpListener::bind(addr).await?,
/// };
/// # let _ = listener;
/// # Ok(())
/// # }
/// ```
pub fn inherited_listener() -> Option<TcpListener> {
    #[cfg(unix)]
    {
        use std::os::fd::FromRawFd;

        let count: usize = std::env::var("LISTEN_FDS").ok()?.parse().ok()?;
        if count == 0 {
            return None;
        }
        if let Some(pid) = std::env::var("LISTEN_PID")
            .ok()
            .and_then(|value| value.parse::<u32>().ok())
        {
            if pid != std::process::id() {
                return None;
            }
        }
        if INHERITED_LISTENER_TAKEN.swap(true, Ordering::SeqCst) {
            return None;
        }
        let fd: i32 = std::env::var("LISTEN_FD")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(3);
        // SAFETY: the LISTEN_FDS contract says the supervisor placed a
        // listening socket on this descriptor. Ownership is taken exactly once
        // (guarded above); callers must not use the fd afterwards.
        let listener = unsafe { TcpListener::from_raw_fd(fd) };
        if listener.set_nonblocking(true).is_err() {
            return None;
        }
        Some(listener)
    }
    #[cfg(not(unix))]
    {
        None
    }
}

/// CLI arguments for `ferrisres supervise`.
#[derive(clap::Args, Debug, Clone)]
pub struct SuperviseArgs {
    /// Address the supervisor owns for the worker's whole lifetime, e.g.
    /// 127.0.0.1:8080. The worker receives the socket, not the address.
    #[arg(long)]
    pub listen: SocketAddr,
    /// Worker command line, e.g. "ferrisres serve --model-path m.safetensors".
    /// Defaults to this binary's `serve` subcommand plus --worker-arg values.
    #[arg(long)]
    pub worker: Option<String>,
    /// Argument appended to the default `serve` worker command (repeatable).
    #[arg(long = "worker-arg", value_name = "ARG")]
    pub worker_args: Vec<String>,
    /// Health endpoint. Defaults to http://127.0.0.1:<listen port>/health.
    #[arg(long)]
    pub health_url: Option<String>,
    /// Seconds a worker may stay unhealthy before it is killed.
    #[arg(long, default_value_t = 60)]
    pub health_timeout: u64,
    /// Seconds between health probes.
    #[arg(long, default_value_t = 5)]
    pub health_interval: u64,
    /// Per-probe HTTP timeout in seconds.
    #[arg(long, default_value_t = 3)]
    pub probe_timeout: u64,
    /// Seconds to wait for a drained worker before SIGKILL.
    #[arg(long, default_value_t = 30)]
    pub drain_timeout: u64,
    /// Command run on upgrade (SIGHUP). Defaults to
    /// `git pull && cargo build --release`.
    #[arg(long)]
    pub upgrade_cmd: Option<String>,
    /// Verification command run after the upgrade build. Defaults to
    /// `scripts/verify-ferrisres.sh --sha HEAD` when that script exists,
    /// otherwise verification is skipped with a warning.
    #[arg(long)]
    pub verify_cmd: Option<String>,
    /// JSONL audit log. Events go to tracing (stderr) when unset.
    #[arg(long)]
    pub audit_log: Option<PathBuf>,
    /// Control socket address accepting `upgrade`, `status` or `shutdown`.
    #[arg(long)]
    pub control_listen: Option<SocketAddr>,
    /// Live binary replaced by an upgrade. Defaults to this executable.
    #[arg(long)]
    pub binary: Option<PathBuf>,
    /// Freshly built binary swapped in. Defaults to target/release/ferrisres.
    #[arg(long)]
    pub built_binary: Option<PathBuf>,
}

/// Resolved supervisor settings.
#[derive(Debug, Clone)]
pub struct SupervisorConfig {
    pub listen: SocketAddr,
    pub worker: WorkerCommand,
    pub health_url: String,
    pub health_interval: Duration,
    pub health_timeout: Duration,
    pub probe_timeout: Duration,
    pub drain_timeout: Duration,
    pub upgrade_cmd: String,
    pub verify_cmd: Option<String>,
    pub audit_log: Option<PathBuf>,
    pub control_listen: Option<SocketAddr>,
    pub live_binary: PathBuf,
    pub built_binary: PathBuf,
    pub backup_binary: PathBuf,
    pub backoff_base: Duration,
    pub backoff_factor: u32,
    pub backoff_cap: Duration,
    /// Uptime after which a healthy worker resets the restart backoff.
    pub healthy_after: Duration,
}

impl SupervisorConfig {
    /// Resolve CLI defaults. Every default is explicit here so the loop has no
    /// hidden policy.
    pub fn from_args(args: SuperviseArgs) -> anyhow::Result<Self> {
        let worker = match args.worker {
            Some(line) => WorkerCommand::parse(&line).map_err(anyhow::Error::msg)?,
            None => {
                let exe = std::env::current_exe()?;
                let mut command = WorkerCommand {
                    program: exe.to_string_lossy().into_owned(),
                    args: vec!["serve".to_string()],
                };
                command.args.extend(args.worker_args);
                command
            }
        };
        let live_binary = match args.binary {
            Some(path) => path,
            None => std::env::current_exe()?,
        };
        let backup_binary = sibling_path(&live_binary, ".prev");
        let built_binary = args
            .built_binary
            .unwrap_or_else(|| PathBuf::from("target/release/ferrisres"));
        let verify_cmd = match args.verify_cmd {
            Some(command) => Some(command),
            None => upgrade::default_verify_command(std::path::Path::new(".")),
        };
        Ok(Self {
            listen: args.listen,
            worker,
            health_url: args
                .health_url
                .unwrap_or_else(|| format!("http://127.0.0.1:{}/health", args.listen.port())),
            health_interval: Duration::from_secs(args.health_interval.max(1)),
            health_timeout: Duration::from_secs(args.health_timeout),
            probe_timeout: Duration::from_secs(args.probe_timeout.max(1)),
            drain_timeout: Duration::from_secs(args.drain_timeout),
            upgrade_cmd: args
                .upgrade_cmd
                .unwrap_or_else(|| "git pull && cargo build --release".to_string()),
            verify_cmd,
            audit_log: args.audit_log,
            control_listen: args.control_listen,
            live_binary,
            built_binary,
            backup_binary,
            backoff_base: backoff::DEFAULT_BASE,
            backoff_factor: backoff::DEFAULT_FACTOR,
            backoff_cap: backoff::DEFAULT_CAP,
            healthy_after: Duration::from_secs(30),
        })
    }
}

fn sibling_path(path: &std::path::Path, suffix: &str) -> PathBuf {
    let mut name = path.as_os_str().to_os_string();
    name.push(suffix);
    PathBuf::from(name)
}

/// Commands accepted on the control socket.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ControlCommand {
    Upgrade,
    Status,
    Shutdown,
    Unknown,
}

/// Parse one control line. Empty and unrecognised lines are `Unknown`.
pub fn parse_control(line: &str) -> ControlCommand {
    match line.trim() {
        "upgrade" => ControlCommand::Upgrade,
        "status" => ControlCommand::Status,
        "shutdown" | "stop" => ControlCommand::Shutdown,
        _ => ControlCommand::Unknown,
    }
}

/// Entry point for `ferrisres supervise`.
pub async fn run(args: SuperviseArgs) -> anyhow::Result<()> {
    let config = SupervisorConfig::from_args(args)?;
    Supervisor::bind(config)?.run().await
}

/// Bound supervisor: owns the listener from construction to shutdown.
pub struct Supervisor {
    config: SupervisorConfig,
    listener: TcpListener,
    audit: AuditLog,
}

impl Supervisor {
    /// Bind the listening socket. It stays open for the supervisor's lifetime;
    /// workers get a dup, never the bind itself.
    pub fn bind(config: SupervisorConfig) -> io::Result<Self> {
        let listener = TcpListener::bind(config.listen)?;
        // The fd is shared with the child (same open file description), so
        // this also makes the worker's socket non-blocking, which tokio
        // requires.
        listener.set_nonblocking(true)?;
        let audit = AuditLog::new(config.audit_log.clone());
        Ok(Self {
            config,
            listener,
            audit,
        })
    }

    pub fn config(&self) -> &SupervisorConfig {
        &self.config
    }

    fn record(
        &self,
        event: AuditEvent,
        pid: u32,
        sha256: Option<String>,
        detail: Option<String>,
    ) {
        if let Err(error) = self.audit.event(event, pid, sha256, detail) {
            tracing::warn!(%error, "could not write the supervisor audit log");
        }
    }

    fn spawn_worker(&self) -> io::Result<WorkerHandle> {
        WorkerHandle::spawn(&self.config.worker, Some(&self.listener))
    }

    fn worker_sha(&self) -> Option<String> {
        upgrade::sha256_file_opt(&self.config.live_binary)
    }

    /// Run until SIGTERM/SIGINT (or the `shutdown` control command).
    pub async fn run(mut self) -> anyhow::Result<()> {
        let mut signals = Signals::new()?;
        let mut backoff = Backoff::new(
            self.config.backoff_base,
            self.config.backoff_factor,
            self.config.backoff_cap,
        );
        let mut health = HealthState::new(self.config.health_timeout);
        let mut control = match self.config.control_listen {
            Some(addr) => Some(tokio::net::TcpListener::bind(addr).await?),
            None => None,
        };
        let mut health_tick = tokio::time::interval(self.config.health_interval);
        health_tick.set_missed_tick_behavior(MissedTickBehavior::Delay);

        let mut worker: Option<WorkerHandle> = None;
        let mut current_pid: Option<u32> = None;
        let mut worker_started = Instant::now();
        let mut next_restart: Option<Instant> = None;
        let mut shutdown = false;
        let mut upgrade_requested = false;
        let mut forced_failure = false;
        let mut kill_deadline: Option<Instant> = None;
        let mut last_signal = SignalKind::terminate();

        match self.spawn_worker() {
            Ok(spawned) => {
                current_pid = Some(spawned.pid());
                worker_started = Instant::now();
                health.arm(Instant::now());
                self.record(
                    AuditEvent::Started,
                    spawned.pid(),
                    self.worker_sha(),
                    Some(format!("worker: {}", self.config.worker.display())),
                );
                worker = Some(spawned);
            }
            Err(error) => {
                tracing::error!(%error, "could not start the worker; will retry");
                next_restart = Some(Instant::now());
            }
        }

        while !shutdown {
            let restart_at = next_restart
                .unwrap_or_else(|| Instant::now() + Duration::from_secs(3600));
            let mut got_signal: Option<SignalKind> = None;
            let mut exit_status: Option<std::process::ExitStatus> = None;
            let mut restart_due = false;
            let mut probe_due = false;
            let mut control_event: Option<io::Result<(tokio::net::TcpStream, ControlCommand)>> =
                None;

            tokio::select! {
                kind = signals.recv() => got_signal = Some(kind),
                status = worker_exit(&mut worker) => exit_status = Some(status),
                _ = tokio::time::sleep_until(tokio::time::Instant::from_std(restart_at)),
                    if next_restart.is_some() =>
                {
                    restart_due = true;
                }
                _ = health_tick.tick(), if current_pid.is_some() => probe_due = true,
                request = control_request(&mut control) => control_event = Some(request),
            }

            if let Some(kind) = got_signal {
                last_signal = kind;
                if kind == SignalKind::hangup() {
                    tracing::info!("SIGHUP: scheduling a gated upgrade");
                    upgrade_requested = true;
                } else {
                    tracing::info!(?kind, "termination signal: stopping the worker");
                    shutdown = true;
                }
            }

            if probe_due {
                if let Some(pid) = current_pid {
                    let url = self.config.health_url.clone();
                    let timeout = self.config.probe_timeout;
                    let ok = tokio::task::spawn_blocking(move || probe_http(&url, timeout))
                        .await
                        .ok()
                        .and_then(|result| result.ok())
                        .unwrap_or(false);
                    let now = Instant::now();
                    let action = health.observe(now, ok);
                    if !ok {
                        tracing::warn!(
                            pid,
                            unhealthy_for = ?health.unhealthy_for(now),
                            "health probe failed"
                        );
                    }
                    if action == HealthAction::Kill {
                        let unhealthy_for = health.unhealthy_for(now).unwrap_or_default();
                        self.record(
                            AuditEvent::HealthFailed,
                            pid,
                            self.worker_sha(),
                            Some(format!(
                                "unhealthy for {unhealthy_for:?}; sending SIGTERM"
                            )),
                        );
                        send_signal(pid, sysinfo::Signal::Term);
                        forced_failure = true;
                        kill_deadline = Some(now + self.config.drain_timeout);
                    }
                }
            }

            if let Some(status) = exit_status {
                let pid = current_pid.take().unwrap_or_else(std::process::id);
                let uptime = worker_started.elapsed();
                worker = None;
                kill_deadline = None;
                let healthy =
                    !forced_failure && health.is_healthy() && uptime >= self.config.healthy_after;
                if healthy {
                    backoff.reset();
                }
                forced_failure = false;
                self.record(
                    AuditEvent::Exited,
                    pid,
                    self.worker_sha(),
                    Some(format!("status: {status}; uptime: {:.1}s", uptime.as_secs_f64())),
                );
                if !shutdown && !upgrade_requested {
                    let delay = backoff.next_delay();
                    self.record(
                        AuditEvent::Restarted,
                        pid,
                        None,
                        Some(format!(
                            "attempt {}, delay {:?}",
                            backoff.failures(),
                            delay
                        )),
                    );
                    next_restart = Some(Instant::now() + delay);
                }
            }

            if let Some(request) = control_event {
                match request {
                    Ok((mut stream, command)) => {
                        let reply = match command {
                            ControlCommand::Upgrade => {
                                upgrade_requested = true;
                                "upgrade scheduled\n".to_string()
                            }
                            ControlCommand::Status => format!(
                                "pid={} healthy={} backoff_failures={}\n",
                                current_pid
                                    .map(|pid| pid.to_string())
                                    .unwrap_or_else(|| "-".to_string()),
                                health.is_healthy(),
                                backoff.failures()
                            ),
                            ControlCommand::Shutdown => {
                                shutdown = true;
                                "shutting down\n".to_string()
                            }
                            ControlCommand::Unknown => {
                                "unknown command; expected upgrade, status or shutdown\n"
                                    .to_string()
                            }
                        };
                        reply_control(&mut stream, &reply).await;
                    }
                    Err(error) => tracing::warn!(%error, "control connection failed"),
                }
            }

            if shutdown {
                if let Some(mut drained) = worker.take() {
                    let pid = drained.pid();
                    let outcome = terminate_with(
                        &mut drained,
                        self.config.drain_timeout,
                        signal_for(last_signal),
                    )
                    .await;
                    self.record(
                        AuditEvent::Exited,
                        pid,
                        self.worker_sha(),
                        Some(format!("stopped by supervisor: {outcome:?}")),
                    );
                }
                break;
            }

            if upgrade_requested {
                upgrade_requested = false;
                next_restart = None;
                self.perform_upgrade(&mut worker, &mut backoff, &mut health)
                    .await;
                current_pid = worker.as_ref().map(WorkerHandle::pid);
                worker_started = Instant::now();
                // The upgrade could not restart anything (swap or spawn
                // failure): fall back to the ordinary restart path.
                if worker.is_none() {
                    let delay = backoff.next_delay();
                    next_restart = Some(Instant::now() + delay);
                }
            }

            if restart_due {
                next_restart = None;
                match self.spawn_worker() {
                    Ok(spawned) => {
                        current_pid = Some(spawned.pid());
                        worker_started = Instant::now();
                        health.arm(Instant::now());
                        self.record(
                            AuditEvent::Started,
                            spawned.pid(),
                            self.worker_sha(),
                            Some(format!("attempt {}", backoff.failures())),
                        );
                        worker = Some(spawned);
                    }
                    Err(error) => {
                        tracing::error!(%error, "worker failed to start; retrying");
                        let delay = backoff.next_delay();
                        next_restart = Some(Instant::now() + delay);
                    }
                }
            }

            if let Some(deadline) = kill_deadline {
                if Instant::now() >= deadline {
                    if let Some(pid) = current_pid {
                        tracing::warn!(pid, "worker ignored SIGTERM; sending SIGKILL");
                        send_signal(pid, sysinfo::Signal::Kill);
                    }
                    kill_deadline = None;
                }
            }
        }
        Ok(())
    }

    /// Build, verify, drain, swap, restart, health-check, roll back on failure.
    async fn perform_upgrade(
        &mut self,
        worker: &mut Option<WorkerHandle>,
        backoff: &mut Backoff,
        health: &mut HealthState,
    ) {
        let supervisor_pid = std::process::id();
        let mut sha = self.worker_sha();
        self.record(
            AuditEvent::UpgradeBegin,
            supervisor_pid,
            sha.clone(),
            Some(format!("upgrade command: {}", self.config.upgrade_cmd)),
        );

        // 1. Build (or whatever --upgrade-cmd does).
        let build_ok = match upgrade::run_shell(&self.config.upgrade_cmd) {
            Ok(status) => status.success(),
            Err(error) => {
                tracing::error!(%error, "upgrade command could not run");
                false
            }
        };
        if !build_ok {
            self.record(
                AuditEvent::VerifyFailed,
                supervisor_pid,
                sha,
                Some("upgrade command failed; nothing was swapped".to_string()),
            );
            return;
        }

        // 2. Verify before touching the running worker.
        match self.config.verify_cmd.clone() {
            Some(command) => {
                let verify_ok = match upgrade::run_shell(&command) {
                    Ok(status) => status.success(),
                    Err(error) => {
                        tracing::error!(%error, "verify command could not run");
                        false
                    }
                };
                if after_verify(verify_ok) == AfterVerify::Abort {
                    self.record(
                        AuditEvent::VerifyFailed,
                        supervisor_pid,
                        sha,
                        Some(format!("verification failed: {command}")),
                    );
                    return;
                }
            }
            None => tracing::warn!(
                "no --verify-cmd and scripts/verify-ferrisres.sh is absent: \
                 upgrading without verification"
            ),
        }

        // 3. Drain the old worker.
        if let Some(mut old) = worker.take() {
            let pid = old.pid();
            let outcome = terminate(&mut old, self.config.drain_timeout).await;
            self.record(
                AuditEvent::Exited,
                pid,
                None,
                Some(format!("drained for upgrade: {outcome:?}")),
            );
        }

        // 4. Atomic swap.
        let swap = BinarySwap::new(&self.config.live_binary, &self.config.backup_binary);
        let swapped = match swap.swap(&self.config.built_binary) {
            Ok(swapped) => swapped,
            Err(error) => {
                tracing::error!(%error, "binary swap failed; restarting the old worker");
                self.record(
                    AuditEvent::VerifyFailed,
                    supervisor_pid,
                    sha,
                    Some(format!("binary swap failed: {error}")),
                );
                self.restart_after_upgrade(worker, health);
                return;
            }
        };
        if swapped {
            sha = self.worker_sha();
            self.record(
                AuditEvent::Swapped,
                supervisor_pid,
                sha.clone(),
                Some(format!(
                    "{} -> {}",
                    self.config.built_binary.display(),
                    self.config.live_binary.display()
                )),
            );
        } else {
            tracing::info!("candidate binary is already the live binary; skipping the swap");
        }

        // 5. Restart and gate on health.
        match self.spawn_worker() {
            Ok(spawned) => {
                let pid = spawned.pid();
                *worker = Some(spawned);
                health.arm(Instant::now());
                self.record(
                    AuditEvent::Started,
                    pid,
                    sha.clone(),
                    Some("restarted after upgrade".to_string()),
                );
                let healthy = self.wait_healthy(health).await;
                match after_health(healthy) {
                    AfterHealth::Commit => {
                        if let Err(error) = swap.commit() {
                            tracing::warn!(%error, "could not remove the backup binary");
                        }
                        backoff.reset();
                        tracing::info!(pid, "upgrade committed");
                    }
                    AfterHealth::Rollback => {
                        self.record(
                            AuditEvent::HealthFailed,
                            pid,
                            sha,
                            Some("new worker unhealthy; rolling back".to_string()),
                        );
                        if let Some(mut failed) = worker.take() {
                            terminate(&mut failed, self.config.drain_timeout).await;
                        }
                        if !swapped {
                            // The build output was the live binary: there is
                            // no previous binary to restore.
                            self.record(
                                AuditEvent::RolledBack,
                                supervisor_pid,
                                self.worker_sha(),
                                Some("no swap was made; restarting the same binary".to_string()),
                            );
                        } else {
                            match swap.rollback() {
                                Ok(()) => {
                                    let old_sha = self.worker_sha();
                                    self.record(
                                        AuditEvent::RolledBack,
                                        supervisor_pid,
                                        old_sha,
                                        Some("restored the previous binary".to_string()),
                                    );
                                }
                                Err(error) => {
                                    tracing::error!(%error, "rollback rename failed");
                                    self.record(
                                        AuditEvent::RolledBack,
                                        supervisor_pid,
                                        None,
                                        Some(format!("rollback failed: {error}")),
                                    );
                                }
                            }
                        }
                        self.restart_after_upgrade(worker, health);
                    }
                }
            }
            Err(error) => {
                tracing::error!(%error, "the upgraded binary could not start; rolling back");
                if swapped {
                    if let Err(rollback_error) = swap.rollback() {
                        tracing::error!(%rollback_error, "rollback rename failed");
                    }
                }
                self.record(
                    AuditEvent::RolledBack,
                    supervisor_pid,
                    self.worker_sha(),
                    Some(format!("new binary failed to start: {error}")),
                );
                self.restart_after_upgrade(worker, health);
            }
        }
    }

    fn restart_after_upgrade(&self, worker: &mut Option<WorkerHandle>, health: &mut HealthState) {
        match self.spawn_worker() {
            Ok(spawned) => {
                health.arm(Instant::now());
                *worker = Some(spawned);
            }
            Err(error) => tracing::error!(%error, "could not restart the worker"),
        }
    }

    /// Probe until healthy or `health_timeout`. With no reachable endpoint the
    /// answer is false and the caller rolls back.
    async fn wait_healthy(&self, health: &mut HealthState) -> bool {
        let deadline = Instant::now() + self.config.health_timeout;
        loop {
            if Instant::now() >= deadline {
                return false;
            }
            let url = self.config.health_url.clone();
            let timeout = self.config.probe_timeout;
            let ok = tokio::task::spawn_blocking(move || probe_http(&url, timeout))
                .await
                .ok()
                .and_then(|result| result.ok())
                .unwrap_or(false);
            let action = health.observe(Instant::now(), ok);
            if ok {
                return true;
            }
            if action == HealthAction::Kill {
                return false;
            }
            tokio::time::sleep(self.config.health_interval.min(Duration::from_millis(500))).await;
        }
    }
}

fn signal_for(kind: SignalKind) -> sysinfo::Signal {
    if kind == SignalKind::interrupt() {
        sysinfo::Signal::Interrupt
    } else {
        sysinfo::Signal::Term
    }
}

async fn terminate_with(
    worker: &mut WorkerHandle,
    grace: Duration,
    signal: sysinfo::Signal,
) -> worker::TerminateOutcome {
    if worker.try_wait().is_some() {
        return worker::TerminateOutcome::AlreadyExited;
    }
    send_signal(worker.pid(), signal);
    match tokio::time::timeout(grace, worker.wait()).await {
        Ok(_) => worker::TerminateOutcome::Graceful,
        Err(_) => {
            send_signal(worker.pid(), sysinfo::Signal::Kill);
            let _ = worker.wait().await;
            worker::TerminateOutcome::Killed
        }
    }
}

/// Wait for the worker's exit; never resolves when there is no worker.
///
/// Always yields a status once it resolves: a lost reaper is reported as a
/// failure rather than `None`, so the main loop cannot spin on a dead channel.
async fn worker_exit(worker: &mut Option<WorkerHandle>) -> std::process::ExitStatus {
    use std::os::unix::process::ExitStatusExt;

    match worker {
        Some(handle) => handle
            .wait()
            .await
            .unwrap_or_else(|| std::process::ExitStatus::from_raw(1 << 8)),
        None => std::future::pending().await,
    }
}

/// Accept and read one control command; never resolves without a control
/// listener.
async fn control_request(
    listener: &mut Option<tokio::net::TcpListener>,
) -> io::Result<(tokio::net::TcpStream, ControlCommand)> {
    use tokio::io::AsyncReadExt;

    match listener {
        Some(listener) => {
            let (mut stream, _) = listener.accept().await?;
            let mut buffer = [0u8; 256];
            let read = tokio::time::timeout(Duration::from_secs(5), stream.read(&mut buffer))
                .await
                .map_err(|_| {
                    io::Error::new(io::ErrorKind::TimedOut, "control command timed out")
                })??;
            let line = String::from_utf8_lossy(&buffer[..read]);
            Ok((stream, parse_control(line.trim())))
        }
        None => std::future::pending().await,
    }
}

async fn reply_control(stream: &mut tokio::net::TcpStream, body: &str) {
    use tokio::io::AsyncWriteExt;
    let _ = stream.write_all(body.as_bytes()).await;
    let _ = stream.shutdown().await;
}

/// The three signals the supervisor cares about.
struct Signals {
    term: tokio::signal::unix::Signal,
    int: tokio::signal::unix::Signal,
    hup: tokio::signal::unix::Signal,
}

impl Signals {
    fn new() -> io::Result<Self> {
        Ok(Self {
            term: signal(SignalKind::terminate())?,
            int: signal(SignalKind::interrupt())?,
            hup: signal(SignalKind::hangup())?,
        })
    }

    async fn recv(&mut self) -> SignalKind {
        tokio::select! {
            _ = self.term.recv() => SignalKind::terminate(),
            _ = self.int.recv() => SignalKind::interrupt(),
            _ = self.hup.recv() => SignalKind::hangup(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn control_commands_parse() {
        assert_eq!(parse_control("upgrade"), ControlCommand::Upgrade);
        assert_eq!(parse_control(" status \n"), ControlCommand::Status);
        assert_eq!(parse_control("shutdown"), ControlCommand::Shutdown);
        assert_eq!(parse_control("stop"), ControlCommand::Shutdown);
        assert_eq!(parse_control("nonsense"), ControlCommand::Unknown);
        assert_eq!(parse_control(""), ControlCommand::Unknown);
    }

    #[test]
    fn backup_path_is_a_sibling() {
        assert_eq!(
            sibling_path(std::path::Path::new("/opt/ferrisres/bin"), ".prev"),
            PathBuf::from("/opt/ferrisres/bin.prev")
        );
    }

    #[test]
    fn no_socket_is_adopted_without_the_env_contract() {
        // The test process is not started by the supervisor, so no
        // LISTEN_FDS is set. Guard against an unusual ambient environment.
        if std::env::var_os("LISTEN_FDS").is_none() {
            assert!(inherited_listener().is_none());
        }
    }
}
