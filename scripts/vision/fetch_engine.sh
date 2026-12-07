#!/usr/bin/env bash
#
# fetch_engine.sh - download the prebuilt Cactus C engine (headers + static lib)
# for the current platform, verify its sha256, and place it under
# vendor/cactus/<platform>/ for the FerrisRes `vision-cactus` feature.
#
# The engine is NOT vendored in this repository. It is fetched on demand.
set -euo pipefail

readonly HEADER_SHA256="facefca17a0d5e715bd92a8b0ea272c1ac34a20a798003b1e691c8fba5ace6e2"
readonly RELEASE_BASE="https://huggingface.co/Cactus-Compute/cactus/resolve/main/releases/4.0.0"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

usage() {
    cat <<'EOF'
Usage: scripts/vision/fetch_engine.sh [--platform KEY] [--out DIR]

Download and verify the Cactus C engine for this machine.

  --platform KEY   Override autodetection (e.g. linux-x86_64).
  --out DIR        Repository/installation root; files go to
                   DIR/vendor/cactus/<platform>/ (default: repo root).
  -h, --help       Show this help.

Supported platforms:
  linux-x86_64, linux-arm64, linux-armv7, linux-riscv64,
  macos-arm64, windows-x86_64, windows-arm64

After a successful download:
  export CACTUS_LIB_DIR="<out>/vendor/cactus/<platform>"
EOF
}

die() {
    echo "fetch_engine.sh: error: $*" >&2
    exit 1
}

# sha256 of libcactus.a for a platform key. Empty if unsupported.
lib_sha256_for() {
    case "$1" in
        linux-x86_64)   echo "9e5e7abe1b0bf6675b69a00a5c5e875e80fde496d4e79f7ae86faeae5cab8fd6" ;;
        linux-arm64)    echo "9403588c5ec054c0f8a62a72c8fd69ac5803c62642d15909ca7e2c31666fd61c" ;;
        linux-armv7)    echo "375cbadb1d6ff100bcb5d6b985e952653c66d73d5bfd17f6b442d11232d283e4" ;;
        linux-riscv64)  echo "9a49dd07b66d7efff2cdc3637f2c3c621926893f6f19faa1fc4b78219102bd56" ;;
        macos-arm64)    echo "4d09a922592637cf0516899fe93db642d4b62f185a4163d69c29351b916c8c17" ;;
        windows-x86_64) echo "03af0697a8d96364b958665fb8fb26b12ca12dbb9922172dc0580bed98f7d120" ;;
        windows-arm64)  echo "6827828733ff00a8ebd09cd2c4eed80e88a510322b42bb5541cfad0ff07967e8" ;;
        *) return 1 ;;
    esac
}

detect_platform() {
    local os arch os_key arch_key
    os="$(uname -s)"
    arch="$(uname -m)"

    case "$os" in
        Linux) os_key="linux" ;;
        Darwin) os_key="macos" ;;
        MINGW*|MSYS*|CYGWIN*|Windows_NT) os_key="windows" ;;
        *) die "unsupported operating system '${os}' (expected Linux, Darwin, or Windows)" ;;
    esac

    case "$arch" in
        x86_64|amd64) arch_key="x86_64" ;;
        aarch64|arm64) arch_key="arm64" ;;
        armv7l|armv7*) arch_key="armv7" ;;
        riscv64) arch_key="riscv64" ;;
        *) die "unsupported architecture '${arch}'" ;;
    esac

    echo "${os_key}-${arch_key}"
}

sha256_of() {
    local file="$1"
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$file" | awk '{print $1}'
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$file" | awk '{print $1}'
    else
        die "no sha256 tool found (need sha256sum or shasum)"
    fi
}

download() {
    local url="$1" dest="$2"
    if command -v curl >/dev/null 2>&1; then
        curl -fL --retry 3 --connect-timeout 20 -o "$dest" "$url"
    elif command -v wget >/dev/null 2>&1; then
        wget -q -O "$dest" "$url"
    else
        die "no download tool found (need curl or wget)"
    fi
}

platform=""
out="$REPO_ROOT"

while [ "$#" -gt 0 ]; do
    case "$1" in
        --platform)
            [ "$#" -ge 2 ] || die "--platform requires a value"
            platform="$2"
            shift 2
            ;;
        --platform=*)
            platform="${1#*=}"
            shift
            ;;
        --out)
            [ "$#" -ge 2 ] || die "--out requires a value"
            out="$2"
            shift 2
            ;;
        --out=*)
            out="${1#*=}"
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            die "unknown argument '$1' (see --help)"
            ;;
    esac
done

if [ -z "$platform" ]; then
    platform="$(detect_platform)"
fi

lib_sha256="$(lib_sha256_for "$platform" || true)"
if [ -z "$lib_sha256" ]; then
    die "unsupported platform '${platform}'; supported: linux-x86_64, linux-arm64, linux-armv7, linux-riscv64, macos-arm64, windows-x86_64, windows-arm64"
fi

[ -n "$out" ] || die "--out must not be empty"
mkdir -p "$out"

dest_dir="${out%/}/vendor/cactus/${platform}"
tmp_dir="$(mktemp -d "${TMPDIR:-/tmp}/cactus-engine.XXXXXX")"
trap 'rm -rf "$tmp_dir"' EXIT

header_url="${RELEASE_BASE}/${platform}/cactus.h"
lib_url="${RELEASE_BASE}/${platform}/libcactus.a"
tmp_header="${tmp_dir}/cactus.h"
tmp_lib="${tmp_dir}/libcactus.a"

echo "Fetching Cactus engine for ${platform} ..."
download "$header_url" "$tmp_header"
download "$lib_url" "$tmp_lib"

actual_header_sha="$(sha256_of "$tmp_header")"
actual_lib_sha="$(sha256_of "$tmp_lib")"

if [ "$actual_header_sha" != "$HEADER_SHA256" ]; then
    die "sha256 mismatch for cactus.h: expected ${HEADER_SHA256}, got ${actual_header_sha}; refusing to install"
fi
if [ "$actual_lib_sha" != "$lib_sha256" ]; then
    die "sha256 mismatch for libcactus.a (${platform}): expected ${lib_sha256}, got ${actual_lib_sha}; refusing to install"
fi

mkdir -p "$dest_dir"
mv "$tmp_header" "${dest_dir}/cactus.h"
mv "$tmp_lib" "${dest_dir}/libcactus.a"

echo "Cactus engine installed in ${dest_dir}"
echo "export CACTUS_LIB_DIR=\"${dest_dir}\""
