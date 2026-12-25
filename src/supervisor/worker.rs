//! Worker command parsing, spawning (with socket hand-over) and signalling.
//!
//! The worker is an ordinary child process. When the supervisor owns a
//! listening socket, the child inherits it systemd-style: `LISTEN_FDS=1`,
//! `LISTEN_PID=<child pid>` and the socket on fd 3. Because `std` only lets a
//! child inherit fds 0/1/2, the supervisor starts `/bin/sh` with the socket as
//! stdin and lets the shell renumber it:
//!
//! ```text
//! exec "$@" 3<&0 0</dev/null
//! ```
//!
//! `exec` replaces the shell, so the pid (and therefore `LISTEN_PID`) is the
//! worker's own. A server reads it back with
//! [`supervisor::inherited_listener`](super::inherited_listener).
//!
//! No new dependencies are used: signal delivery goes through `sysinfo`, which
//! is already a dependency, and everything else is `std`/`tokio`.

use std::io;
use std::net::TcpListener;
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

/// A worker command line split into program and arguments.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkerCommand {
    pub program: String,
    pub args: Vec<String>,
}

impl WorkerCommand {
    /// Parse a shell-ish command line: whitespace splits words, single and
    /// double quotes group them, and a backslash escapes the next character.
    /// No expansion, globbing, pipes or redirection: use `sh -c '...'` for
    /// those.
    pub fn parse(line: &str) -> Result<Self, String> {
        let mut words = split_command_line(line)?;
        if words.is_empty() {
            return Err("worker command is empty".to_string());
        }
        let program = words.remove(0);
        Ok(Self {
            program,
            args: words,
        })
    }

    /// Program followed by arguments, the argv the child receives.
    pub fn argv(&self) -> impl Iterator<Item = &str> {
        std::iter::once(self.program.as_str()).chain(self.args.iter().map(String::as_str))
    }

    /// Human-readable form, quoted only where needed.
    pub fn display(&self) -> String {
        self.argv()
            .map(|word| {
                if word.is_empty()
                    || word
                        .chars()
                        .any(|c| c.is_whitespace() || c == '\'' || c == '"')
                {
                    format!("{word:?}")
                } else {
                    word.to_string()
                }
            })
            .collect::<Vec<_>>()
            .join(" ")
    }
}

/// Split a command line into words, honouring quotes and backslash escapes.
pub fn split_command_line(line: &str) -> Result<Vec<String>, String> {
    let mut words = Vec::new();
    let mut current = String::new();
    let mut in_word = false;
    let mut quote: Option<char> = None;
    let mut chars = line.chars();
    while let Some(ch) = chars.next() {
        match quote {
            Some(q) => {
                if ch == q {
                    quote = None;
                } else if ch == '\\' && q == '"' {
                    match chars.next() {
                        Some(escaped) => current.push(escaped),
                        None => return Err("trailing backslash in quoted word".to_string()),
                    }
                } else {
                    current.push(ch);
                }
            }
            None => match ch {
                '\'' | '"' => {
                    quote = Some(ch);
                    in_word = true;
                }
                '\\' => match chars.next() {
                    Some(escaped) => {
                        current.push(escaped);
                        in_word = true;
                    }
                    None => return Err("trailing backslash".to_string()),
                },
                c if c.is_whitespace() => {
                    if in_word {
                        words.push(std::mem::take(&mut current));
                        in_word = false;
                    }
                }
                c => {
                    current.push(c);
                    in_word = true;
                }
            },
        }
    }
    if quote.is_some() {
        return Err("unterminated quote".to_string());
    }
    if in_word {
        words.push(current);
    }
    Ok(words)
}

/// Shell used to renumber the inherited socket to fd 3.
#[cfg(unix)]
const FD_RENUMBER_SHELL: &str = "/bin/sh";

/// Spawn the worker. `listener` is handed over on fd 3 when present.
///
/// The child is placed in its own process group so terminal signals reach the
/// supervisor, which then forwards them deliberately.
pub fn spawn_worker(command: &WorkerCommand, listener: Option<&TcpListener>) -> io::Result<Child> {
    let mut cmd = build_command(command, listener)?;
    cmd.stdout(Stdio::inherit()).stderr(Stdio::inherit());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    cmd.spawn()
}

fn build_command(command: &WorkerCommand, listener: Option<&TcpListener>) -> io::Result<Command> {
    match listener {
        #[cfg(unix)]
        Some(listener) => {
            use std::os::fd::OwnedFd;

            // The socket must be non-blocking so a tokio server can adopt it.
            listener.set_nonblocking(true)?;
            // A dup shares the open file description; std marks its own fds
            // close-on-exec, but `Stdio` re-installs this one as stdin in the
            // child, which clears the flag for the child's fd 0.
            let inherited = listener.try_clone()?;
            let fd: OwnedFd = inherited.into();
            let mut cmd = Command::new(FD_RENUMBER_SHELL);
            cmd.arg("-c")
                // $0 is "sh", $@ is the worker argv. `3<&0` duplicates the
                // socket to fd 3 (clearing close-on-exec), then stdin is
                // detached from it so the worker has a normal empty stdin.
                .arg(r#"LISTEN_PID=$$; export LISTEN_PID; exec "$@" 3<&0 0</dev/null"#)
                .arg("sh")
                .args(command.argv())
                .env("LISTEN_FDS", "1")
                .env("LISTEN_FDNAMES", "ferrisres")
                .stdin(Stdio::from(fd));
            Ok(cmd)
        }
        #[cfg(not(unix))]
        Some(_) => Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "inheriting a listening socket is only implemented on unix",
        )),
        None => {
            let mut cmd = Command::new(&command.program);
            cmd.args(&command.args).stdin(Stdio::null());
            Ok(cmd)
        }
    }
}

/// Send `signal` to `pid`. Returns false when the process is gone or the
/// signal is unsupported on this platform.
pub fn send_signal(pid: u32, signal: sysinfo::Signal) -> bool {
    let mut system = sysinfo::System::new();
    let pid = sysinfo::Pid::from_u32(pid);
    system.refresh_processes(sysinfo::ProcessesToUpdate::Some(&[pid]), true);
    match system.process(pid) {
        Some(process) => process.kill_with(signal).unwrap_or(false),
        None => false,
    }
}

/// How a [`terminate`] call ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TerminateOutcome {
    /// Already gone before the first signal.
    AlreadyExited,
    /// Exited after SIGTERM within the grace period.
    Graceful,
    /// Ignored SIGTERM and was SIGKILLed.
    Killed,
}

/// Ask the worker to stop: SIGTERM, wait `grace`, then SIGKILL.
pub async fn terminate(worker: &mut WorkerHandle, grace: Duration) -> TerminateOutcome {
    if worker.try_wait().is_some() {
        return TerminateOutcome::AlreadyExited;
    }
    send_signal(worker.pid(), sysinfo::Signal::Term);
    match tokio::time::timeout(grace, worker.wait()).await {
        Ok(_) => TerminateOutcome::Graceful,
        Err(_) => {
            send_signal(worker.pid(), sysinfo::Signal::Kill);
            let _ = worker.wait().await;
            TerminateOutcome::Killed
        }
    }
}

/// A running worker with an async exit notification.
///
/// The actual `Child` lives on a small reaper thread doing a blocking
/// `wait()`, so the supervisor never blocks and never leaves a zombie.
#[derive(Debug)]
pub struct WorkerHandle {
    pid: u32,
    started_at: Instant,
    exit_rx: tokio::sync::oneshot::Receiver<io::Result<ExitStatus>>,
}

impl WorkerHandle {
    /// Spawn and start reaping. On reaper-thread failure the child is
    /// terminated before returning the error.
    pub fn spawn(command: &WorkerCommand, listener: Option<&TcpListener>) -> io::Result<Self> {
        let mut child = spawn_worker(command, listener)?;
        let pid = child.id();
        let (tx, exit_rx) = tokio::sync::oneshot::channel();
        let reaper = std::thread::Builder::new()
            .name("ferrisres-supervisor-reaper".to_string())
            .spawn(move || {
                let status = child.wait();
                let _ = tx.send(status);
            });
        if let Err(error) = reaper {
            send_signal(pid, sysinfo::Signal::Kill);
            return Err(error);
        }
        Ok(Self {
            pid,
            started_at: Instant::now(),
            exit_rx,
        })
    }

    pub fn pid(&self) -> u32 {
        self.pid
    }

    pub fn uptime(&self) -> Duration {
        self.started_at.elapsed()
    }

    /// Non-blocking exit check.
    pub fn try_wait(&mut self) -> Option<ExitStatus> {
        match self.exit_rx.try_recv() {
            Ok(Ok(status)) => Some(status),
            _ => None,
        }
    }

    /// Wait for exit. Returns `None` if the reaper disappeared without a
    /// status (only possible during process teardown).
    pub async fn wait(&mut self) -> Option<ExitStatus> {
        match (&mut self.exit_rx).await {
            Ok(Ok(status)) => Some(status),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_words_and_quotes() {
        assert_eq!(
            split_command_line(r#"ferrisres serve --model-path "a b.safetensors" --armor"#)
                .expect("parse"),
            vec![
                "ferrisres",
                "serve",
                "--model-path",
                "a b.safetensors",
                "--armor"
            ]
        );
        assert_eq!(
            split_command_line(r"sh -c 'echo hello world'").expect("parse"),
            vec!["sh", "-c", "echo hello world"]
        );
        assert_eq!(
            split_command_line(r"a\ b c").expect("parse"),
            vec!["a b", "c"]
        );
        assert_eq!(
            split_command_line("   ").expect("parse"),
            Vec::<String>::new()
        );
    }

    #[test]
    fn rejects_bad_input() {
        assert!(split_command_line("'unterminated").is_err());
        assert!(split_command_line("trailing\\").is_err());
        assert!(WorkerCommand::parse("").is_err());
        assert!(WorkerCommand::parse("   ").is_err());
    }

    #[test]
    fn parses_program_and_args() {
        let command = WorkerCommand::parse("ferrisres serve --port 8080").expect("parse");
        assert_eq!(command.program, "ferrisres");
        assert_eq!(command.args, vec!["serve", "--port", "8080"]);
        assert_eq!(command.display(), "ferrisres serve --port 8080");
        assert_eq!(
            command.argv().collect::<Vec<_>>(),
            vec!["ferrisres", "serve", "--port", "8080"]
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn crash_and_long_running_workers() {
        // A worker that exits immediately is observed as a failure...
        let crash = WorkerCommand::parse("sh -c 'exit 1'").expect("parse");
        let mut worker = WorkerHandle::spawn(&crash, None).expect("spawn crash worker");
        let status = worker.wait().await.expect("exit status");
        assert!(!status.success());

        // ...and the backoff grows between attempts.
        let mut backoff =
            crate::supervisor::Backoff::new(Duration::from_millis(1), 2, Duration::from_millis(4));
        assert_eq!(backoff.next_delay(), Duration::from_millis(1));
        assert_eq!(backoff.next_delay(), Duration::from_millis(2));
        assert_eq!(backoff.next_delay(), Duration::from_millis(4));
        assert_eq!(backoff.next_delay(), Duration::from_millis(4));

        // A long-running worker is still alive, then terminates on request.
        let long = WorkerCommand::parse("sh -c 'sleep 60'").expect("parse");
        let mut worker = WorkerHandle::spawn(&long, None).expect("spawn long worker");
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(worker.try_wait().is_none(), "worker exited too early");
        let outcome = terminate(&mut worker, Duration::from_millis(500)).await;
        assert!(matches!(
            outcome,
            TerminateOutcome::Graceful | TerminateOutcome::Killed
        ));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn hands_the_socket_to_the_child_on_fd_three() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        // The child proves: LISTEN_FDS is set, LISTEN_PID is its own pid, and
        // fd 3 exists (the renumbered duplicate of the inherited socket).
        let probe = WorkerCommand::parse(
            r#"sh -c 'test "$LISTEN_FDS" = 1 && test "$LISTEN_PID" = "$$" && test -e /proc/self/fd/3'"#,
        )
        .expect("parse");
        let mut worker = WorkerHandle::spawn(&probe, Some(&listener)).expect("spawn probe");
        let status = worker.wait().await.expect("status");
        assert!(status.success(), "child did not see the inherited socket");
    }
}
