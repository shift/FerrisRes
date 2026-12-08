# Network security posture

Status: 2026-12-08. This is the honest boundary, not a claim that the services
are hardened for the public internet.

## Startup guard

`serve`, `cluster controller` and `cluster node` **refuse to start** when the
bind address is non-loopback and no token is configured. The error names the
service and the three safe options:

- pass `--api-key` (server) or `--token` / `$FERRISRES_CLUSTER_TOKEN` (cluster),
- bind `127.0.0.1` / `[::1]` and put a TLS reverse proxy in front,
- pass `--allow-insecure-bind` for a trusted LAN only.

Loopback binds are allowed without a token because they are not reachable from
another host.

## Server (`serve`)

- `/v1/*` requires `Authorization: Bearer <api-key>` when `--api-key` is set.
- Without a key, the endpoint is open; that is now only possible on a loopback
  bind (or with `--allow-insecure-bind`).
- Put it behind a TLS reverse proxy (Caddy/nginx) for anything beyond
  localhost. The server itself does not terminate TLS.
- `--armor` enables output sanitisation; tool-result handling should still
  keep `<quarantine>` around untrusted content.

## Cluster (`cluster controller` / `cluster node`)

- Every control, benchmark and proxy call carries a shared Bearer token.
- **No TLS and no mTLS.** Run the cluster over Tailscale/WireGuard (gw already
  has `tailscale0`) or a trusted private network, or terminate TLS at a proxy.
- No per-node identity: a node holding the token can still lie about its
  benchmark. Controller tickets and probe versions prevent stale replay, not a
  malicious peer. Placement over an untrusted network is out of scope.
- Prefetch is a computed plan; it does not transfer artifacts automatically.

## Secrets

- No credentials are committed. `.kaggle/kaggle.json` must stay `0600` (it is
  a user credential that can push/delete kernels).
- Keep `$FERRISRES_CLUSTER_TOKEN` in the environment or a `0600` file, never in
  a shell history or a config committed to the repository.
- gw has passwordless sudo; that is a host-level trust boundary. Prefer a
  dedicated unprivileged account for serving, and restore filesystem reserved
  blocks (`tune2fs -m 5`) when disk pressure allows.

## Not covered

- Rate limiting, request authentication schemes beyond a shared token, audit
  logging, and tenant isolation.
- Sandboxing of native host tools (WASM tools are sandboxed; shell/file tools
  are not a security boundary).
