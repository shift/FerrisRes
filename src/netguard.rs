//! Startup guards for network listeners.
//!
//! These are deliberately conservative: a service that binds a non-loopback
//! address without authentication is almost always a mistake, so the CLI
//! refuses instead of warning. An explicit `--allow-insecure-bind` is required
//! for a trusted-LAN deployment without a token.

/// Whether `host` names a loopback interface.
///
/// Accepts `localhost`, any `127.0.0.0/8` literal, and the IPv6 loopback
/// spellings (with or without brackets).
pub fn is_loopback_host(host: &str) -> bool {
    let host = host.trim();
    let host = host
        .strip_prefix('[')
        .and_then(|h| h.strip_suffix(']'))
        .unwrap_or(host);
    if host.eq_ignore_ascii_case("localhost") {
        return true;
    }
    if host == "::1" || host == "0:0:0:0:0:0:0:1" {
        return true;
    }
    host.parse::<std::net::Ipv4Addr>()
        .map(|ip| ip.is_loopback())
        .unwrap_or(false)
}

/// Whether a `host:port` or `[v6]:port` listener address is loopback-only.
pub fn bind_is_loopback(bind: &str) -> bool {
    let bind = bind.trim();
    // A bare literal (including `::1`) is not `host:port`; check it first so
    // the `rsplit_once(':')` path cannot split an IPv6 address.
    if is_loopback_host(bind) {
        return true;
    }
    if let Some(rest) = bind.strip_prefix('[') {
        if let Some(end) = rest.find(']') {
            return is_loopback_host(&rest[..end]);
        }
    }
    match bind.rsplit_once(':') {
        // `host:port`; a bare IPv6 literal without brackets is ambiguous and
        // treated as non-loopback unless it is the `::1` spelling itself.
        Some((host, _port)) => is_loopback_host(host),
        None => is_loopback_host(bind),
    }
}

/// Refuse a public bind without a token unless explicitly allowed.
///
/// `what` names the service in the error message. Returns the message so the
/// caller can surface it through its own error type.
pub fn require_token_for_public_bind(
    bind: &str,
    token: &str,
    allow_insecure: bool,
    what: &str,
) -> Result<(), String> {
    if bind_is_loopback(bind) || !token.trim().is_empty() || allow_insecure {
        return Ok(());
    }
    Err(format!(
        "refusing to bind {what} to {bind} without authentication: \
         set --api-key/--token (or FERRISRES_CLUSTER_TOKEN), bind 127.0.0.1, \
         or pass --allow-insecure-bind for a trusted network only"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loopback_hosts() {
        for h in ["127.0.0.1", "127.1.2.3", "localhost", "::1", "[::1]"] {
            assert!(is_loopback_host(h), "{h}");
        }
        for h in ["0.0.0.0", "::", "192.168.1.5", "example.com", ""] {
            assert!(!is_loopback_host(h), "{h}");
        }
    }

    #[test]
    fn loopback_binds() {
        for b in ["127.0.0.1:8080", "localhost:8080", "[::1]:8091", "::1"] {
            assert!(bind_is_loopback(b), "{b}");
        }
        for b in [
            "0.0.0.0:8080",
            "0.0.0.0:8091",
            "[::]:8080",
            "192.168.1.2:80",
        ] {
            assert!(!bind_is_loopback(b), "{b}");
        }
    }

    #[test]
    fn public_bind_requires_token() {
        assert!(require_token_for_public_bind("0.0.0.0:8080", "", false, "server").is_err());
        assert!(require_token_for_public_bind("0.0.0.0:8080", "token", false, "server").is_ok());
        assert!(require_token_for_public_bind("0.0.0.0:8080", "", true, "server").is_ok());
        assert!(require_token_for_public_bind("127.0.0.1:8080", "", false, "server").is_ok());
    }
}
