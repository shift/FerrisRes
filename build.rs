//! Build script for FerrisRes.
//!
//! The only job here is to link the optional, statically-linked Cactus vision
//! engine when the `vision-cactus` feature is enabled. Everything else in the
//! crate is pure Rust.
//!
//! The engine is looked up in `CACTUS_LIB_DIR` when set, otherwise under
//! `vendor/cactus/<platform-key>/`. If it cannot be found we emit a warning and
//! skip linking instead of panicking, so `--all-features` still configures.

use std::path::PathBuf;

fn main() {
    // Always declare the cfg so rustc's check-cfg lint stays quiet regardless
    // of whether the feature/library is available.
    println!("cargo:rustc-check-cfg=cfg(cactus_linked)");
    println!("cargo:rerun-if-env-changed=CACTUS_LIB_DIR");
    println!("cargo:rerun-if-env-changed=CACTUS_LINK_STDCXX");
    println!("cargo:rerun-if-env-changed=CACTUS_CXX_LIB_DIR");

    if std::env::var_os("CARGO_FEATURE_VISION_CACTUS").is_none() {
        return;
    }

    let manifest_dir = std::env::var("CARGO_MANIFEST_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("."));
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();

    let engine_dir = match std::env::var_os("CACTUS_LIB_DIR") {
        Some(dir) if !dir.is_empty() => PathBuf::from(dir),
        _ => match platform_key(&target_os, &target_arch) {
            Some(key) => manifest_dir.join("vendor").join("cactus").join(key),
            None => {
                println!(
                    "cargo:warning=vision-cactus enabled but platform '{}-{}' is unsupported; set CACTUS_LIB_DIR",
                    target_os, target_arch
                );
                return;
            }
        },
    };

    let is_windows = target_os == "windows";
    let lib_name = if is_windows {
        "cactus.lib"
    } else {
        "libcactus.a"
    };
    let lib_path = engine_dir.join(lib_name);

    if !lib_path.exists() {
        println!(
            "cargo:warning=vision-cactus enabled but engine not found at {}; set CACTUS_LIB_DIR or run scripts/vision/fetch_engine.sh",
            lib_path.display()
        );
        return;
    }

    println!("cargo:rerun-if-changed={}", lib_path.display());
    println!("cargo:rustc-link-search=native={}", engine_dir.display());
    println!("cargo:rustc-link-lib=static=cactus");

    if !is_windows {
        println!("cargo:rustc-link-lib=m");
        println!("cargo:rustc-link-lib=pthread");
        println!("cargo:rustc-link-lib=dl");

        // The vendor build is pure C, so libstdc++ is normally unnecessary.
        // Opt in via CACTUS_LINK_STDCXX=1 if a downstream engine build needs it.
        if stdcxx_requested() {
            println!("cargo:rustc-link-lib=stdc++");
        }

        // The shipped Linux archive is compiled against libc++ (`std::__1`),
        // so resolve libc++/libc++abi and link them statically when possible.
        // This keeps the binary self-contained without an rpath/LD_LIBRARY_PATH.
        if let Some((lib_dir, is_static)) = find_cxx_runtime() {
            println!("cargo:rustc-link-search=native={}", lib_dir.display());
            if is_static {
                println!("cargo:rustc-link-lib=static=c++");
                println!("cargo:rustc-link-lib=static=c++abi");
            } else {
                println!("cargo:rustc-link-lib=c++");
                println!("cargo:rustc-link-lib=c++abi");
            }
        } else {
            println!(
                "cargo:warning=vision-cactus: could not locate libc++/libc++abi; set CACTUS_CXX_LIB_DIR if linking fails"
            );
        }
    }

    println!("cargo:rustc-cfg=cactus_linked");
}

/// Map a Rust target (os, arch) pair to the vendor directory key.
fn platform_key(os: &str, arch: &str) -> Option<&'static str> {
    match (os, arch) {
        ("linux", "x86_64") => Some("linux-x86_64"),
        ("linux", "aarch64") | ("linux", "arm64") => Some("linux-arm64"),
        ("linux", "arm") | ("linux", "armv7") => Some("linux-armv7"),
        ("linux", "riscv64") => Some("linux-riscv64"),
        ("macos", "aarch64") | ("macos", "arm64") => Some("macos-arm64"),
        ("macos", "x86_64") => Some("macos-x86_64"),
        ("windows", "x86_64") => Some("windows-x86_64"),
        ("windows", "aarch64") | ("windows", "arm64") => Some("windows-arm64"),
        _ => None,
    }
}

/// Locate a libc++ runtime directory.
///
/// Returns `(dir, is_static)`. Static archives are preferred so the binary does
/// not require an rpath for a non-system libc++ (e.g. the Nix store).
fn find_cxx_runtime() -> Option<(PathBuf, bool)> {
    let mut candidates: Vec<PathBuf> = Vec::new();

    if let Some(dir) = std::env::var_os("CACTUS_CXX_LIB_DIR") {
        if !dir.is_empty() {
            candidates.push(PathBuf::from(dir));
        }
    }

    candidates.extend([
        PathBuf::from("/usr/lib"),
        PathBuf::from("/usr/local/lib"),
        PathBuf::from("/usr/lib/x86_64-linux-gnu"),
        PathBuf::from("/usr/lib/aarch64-linux-gnu"),
        PathBuf::from("/usr/lib64"),
    ]);

    // On Nix systems the runtime lives under /nix/store/libcxx-<version>/lib.
    if let Ok(entries) = std::fs::read_dir("/nix/store") {
        let mut nix: Vec<(String, PathBuf)> = entries
            .filter_map(|entry| entry.ok())
            .filter_map(|entry| {
                let path = entry.path();
                let name = path.file_name()?.to_str()?;
                let version = name.split_once("-libcxx-")?.1.to_string();
                let lib_dir = path.join("lib");
                if lib_dir.join("libc++.a").exists() || lib_dir.join("libc++.so").exists() {
                    Some((version, lib_dir))
                } else {
                    None
                }
            })
            .collect();
        nix.sort_by(|a, b| a.0.cmp(&b.0));
        candidates.extend(nix.into_iter().rev().map(|(_, dir)| dir));
    }

    for dir in candidates {
        if dir.join("libc++.a").exists() && dir.join("libc++abi.a").exists() {
            return Some((dir, true));
        }
        if dir.join("libc++.so").exists() && dir.join("libc++abi.so").exists() {
            return Some((dir, false));
        }
    }
    None
}

/// Whether the caller explicitly asked for libstdc++.
fn stdcxx_requested() -> bool {
    match std::env::var("CACTUS_LINK_STDCXX") {
        Ok(v) => matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        ),
        Err(_) => false,
    }
}
