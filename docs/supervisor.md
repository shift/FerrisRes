# Supervisor (self-improving mode)

`ferrisres supervise` runs a worker process (normally `ferrisres serve`) under a
supervisor that owns the listening socket for the whole deployment. Workers can
crash, be restarted, or be replaced by a new build without the port ever being
closed or rebound.

```
ferrisres supervise --listen 127.0.0.1:8080 \
    --worker "ferrisres serve --model-path model.safetensors --port 8080" \
    --audit-log /var/log/ferrisres/supervisor.jsonl
```

Nothing about the default `serve` path changes: when `LISTEN_FDS` is not set,
`serve` binds `--host:--port` exactly as before.

## Why the supervisor owns the socket

If the worker bound the port itself, every restart would have a window where the
port is closed (and a race where the new worker starts before the old one has
released it). Instead the supervisor binds once:

1. `TcpListener::bind(--listen)`, set non-blocking.
2. For every worker spawn, the fd is duplicated and handed to the child.
3. The worker adopts it and never calls `bind`.

The supervisor never accepts connections itself. It only keeps the open file
description alive, so the kernel keeps the listen queue open across restarts.

## Socket hand-over (systemd-style)

A child inherits the socket on **fd 3** with:

| Variable | Value |
| --- | --- |
| `LISTEN_FDS` | `1` |
| `LISTEN_PID` | the worker's pid |
| `LISTEN_FDNAMES` | `ferrisres` (informational) |

`std` can only hand a child fds 0/1/2, so the supervisor starts `/bin/sh` with
the socket as stdin and lets the shell renumber it:

```sh
LISTEN_PID=$$; export LISTEN_PID; exec "$@" 3<&0 0</dev/null
```

`exec` replaces the shell, so `$$` is the worker's own pid and `LISTEN_PID`
matches `getpid()`. The worker keeps fd 3 and gets a normal `/dev/null` stdin.

A server adopts the socket with:

```rust
let listener = match ferrisres::supervisor::inherited_listener() {
    Some(listener) => tokio::net::TcpListener::from_std(listener)?,
    None => tokio::net::TcpListener::bind(addr).await?,
};
```

`inherited_listener()` checks `LISTEN_PID` against the current pid, takes
ownership of fd 3 (`LISTEN_FD` overrides the number), makes it non-blocking and
returns `None` when no socket was handed over. It may be called once per
process; `ApiServer::serve` calls it before falling back to `bind`.

## Worker supervision

- The worker is `--worker "cmd args"` (simple quoting: spaces, `'...'`, `"..."`,
  backslash) or, by default, the current binary with `serve` plus every
  `--worker-arg` value.
- The worker runs in its own process group. The supervisor handles SIGTERM,
  SIGINT and SIGHUP and forwards termination to the child deliberately.
- On exit, the supervisor records the status and schedules a restart with
  exponential backoff: **100 ms base, x2 per failure, 30 s cap**. The failure
  counter resets only after the worker has been healthy for at least 30 s
  (`Backoff::observe`), so a crash loop that occasionally survives one probe
  still backs off.
- A worker killed for being unhealthy counts as a failure even if it had been
  healthy earlier.

## Health checks

Every `--health-interval` (default 5 s) the supervisor GETs `--health-url`
(default `http://127.0.0.1:<listen port>/health`) with `--probe-timeout`
(default 3 s). The pure state machine (`HealthState`) tracks the start of the
unhealthy streak:

- a 2xx response marks the worker healthy and clears the streak;
- the first failure starts the streak (armed at spawn, so startup is bounded
  too);
- once the streak reaches `--health-timeout` (default 60 s) the worker gets
  SIGTERM, then SIGKILL after `--drain-timeout` if it ignores it.

## Gated upgrade

Triggered by **SIGHUP** or the `upgrade` control command. One upgrade at a
time; the pipeline is:

1. **Build**: run `--upgrade-cmd` (default `git pull && cargo build --release`).
   A non-zero exit aborts and the running worker is untouched.
2. **Verify**: run `--verify-cmd`. The default is
   `scripts/verify-ferrisres.sh --sha HEAD` when that script exists, otherwise
   verification is skipped with a logged warning. A failure records
   `verify_failed` and aborts. Note the repo gate expects `GITHUB_TOKEN` and a
   published commit; pass `--verify-cmd 'cargo test --workspace --locked'` for a
   purely local gate.
3. **Drain**: SIGTERM the worker and wait up to `--drain-timeout` (default
   30 s), then SIGKILL.
4. **Swap**: the new binary (`--built-binary`, default
   `target/release/ferrisres`) is staged next to the live path
   (`--binary`, default the running executable), the old binary is kept at
   `<live>.prev`, and `rename(2)` atomically replaces the live path. Rename is
   atomic, so a crash leaves either the old or the new binary, never a
   half-written one. If the build output *is* the live binary the swap is a
   no-op.
5. **Restart + health gate**: spawn the worker from the live path and probe
   until healthy or `--health-timeout`.
6. **Commit or rollback**: healthy means drop the backup. Unhealthy (or the new
   binary cannot start) means kill the new worker, `rename(backup, live)`, and
   restart the old binary.

The policy decisions are pure functions in `supervisor::upgrade`
(`after_verify`, `after_health`) so they are unit-tested without building
anything or running a server.

## Control socket

With `--control-listen 127.0.0.1:9090`, one line per connection:

| Command | Effect |
| --- | --- |
| `upgrade` | run the upgrade pipeline |
| `status` | `pid=... healthy=... backoff_failures=...` |
| `shutdown` (or `stop`) | drain the worker and exit |

Bind it to loopback: it is unauthenticated.

## Audit log

`--audit-log PATH` appends one JSON object per line (without it, records go to
`tracing` on stderr):

```json
{"ts":"2026-12-19T10:00:00.000Z","event":"restarted","pid":4321,"detail":"attempt 3, delay 400ms"}
{"ts":"2026-12-19T10:00:05.000Z","event":"swapped","pid":4000,"sha256":"…","detail":"target/release/ferrisres -> /opt/ferrisres"}
```

Events: `started`, `exited`, `restarted`, `upgrade_begin`, `verify_failed`,
`swapped`, `health_failed`, `rolled_back`. `pid` is the worker for worker
events and the supervisor for upgrade events; `sha256` is the SHA-256 of the
binary the event concerns when it could be read.

## Tests

`cargo test --lib supervisor` covers:

- backoff growth, cap and reset policy;
- the health state machine (healthy/unhealthy transitions, startup bound,
  recovery);
- audit event names, JSONL round-trip and append;
- upgrade/rollback decisions, SHA-256, and the binary swap/rollback/commit on
  temporary files;
- worker command parsing, and (Unix) spawning `sh -c 'exit 1'` versus
  `sh -c 'sleep 60'` plus a child that proves it received fd 3 and
  `LISTEN_FDS`/`LISTEN_PID`.

## Deliberately not covered yet

- Windows: socket inheritance is Unix-only.
- The supervisor does not proxy traffic or inspect requests; it is not a load
  balancer.
- Only the direct child is signalled (its process group is separate but a
  group-wide kill would need `kill(-pgid)`, unavailable through `std`).
- No control-socket authentication; bind it to loopback.
- Upgrade is a single pipeline: no canary percentage, no parallel old/new
  workers on the same port (the socket is shared, so both could accept).
- Health probing is HTTP-only.
