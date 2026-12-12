//! `ferrisres.overlay.v1` manifest parsing, binding and verification.
//!
//! A weights overlay is a set of sparse element-wise deltas against one exact
//! safetensors base. The manifest never carries a bare offset: every delta is
//! bound to the base's SHA-256 and byte length, and to the delta file's own
//! SHA-256. A manifest whose base does not match the file on disk is refused
//! before a single weight is read.
//!
//! Deltas are stored as one flat raw file per entry, little-endian, in `f32`
//! or `f16`. The storage rule is enforced, not assumed:
//!
//! - `f32` deltas require an `F32` base tensor;
//! - `f16` deltas require a two-byte float base tensor (`F16` or `BF16`).
//!
//! Anything else is a dtype mismatch. This is what makes the MiniCPM5-2B
//! bfloat16 base usable while still rejecting a delta whose width cannot be
//! represented in the base.

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

/// The only manifest format this build understands.
pub const OVERLAY_FORMAT: &str = "ferrisres.overlay.v1";
/// The only evaluation suite the load-time gate runs.
pub const OVERLAY_SUITE: &str = "overlay-v1";
/// Allowed increase in perplexity relative to the base's recorded value.
pub const PPL_CEILING_RATIO: f64 = 1.10;

/// The exact base artefact the deltas were built against.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BaseRef {
    /// Lowercase hex SHA-256 of the whole safetensors file.
    pub sha256: String,
    /// Exact byte length of that file.
    pub bytes: u64,
}

/// One sparse element-wise delta into one base tensor.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Delta {
    /// Exact base tensor name.
    pub tensor: String,
    /// Delta storage dtype: `"f32"` or `"f16"`.
    pub dtype: String,
    /// Element offset inside `tensor` (not a byte offset).
    pub offset_elements: u64,
    /// Number of elements in the delta.
    pub length: u64,
    /// Flat raw delta file, relative to the manifest's directory.
    pub file: String,
    /// Lowercase hex SHA-256 of the delta file.
    pub sha256: String,
}

/// One gate case result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CaseResult {
    pub id: String,
    pub pass: bool,
    pub reason: String,
}

/// Evidence produced by the author of the overlay.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OverlayEval {
    pub suite: String,
    pub result: String,
    pub cases: Vec<CaseResult>,
    pub recorded_at: String,
    /// Perplexity measured on the model this evidence was produced from.
    pub ppl: f64,
    /// The base's perplexity on the same gate text. When present, the
    /// load-time gate enforces [`PPL_CEILING_RATIO`] against this value;
    /// otherwise it falls back to `ppl`. `overlay eval --model <base>` records
    /// no `base_ppl`; `overlay eval --model <overlay> --baseline-ppl <x>` does.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_ppl: Option<f64>,
}

/// The `ferrisres.overlay.v1` manifest.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OverlayManifest {
    pub format: String,
    pub base: BaseRef,
    pub deltas: Vec<Delta>,
    pub eval: OverlayEval,
    #[serde(default)]
    pub created_by: String,
    #[serde(default)]
    pub created_at: String,
    #[serde(default)]
    pub note: String,
    /// Set by `overlay apply` on the derived manifest: the delta manifest the
    /// output was produced from.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub derived_from: Option<String>,
}

impl OverlayManifest {
    /// Read and structurally validate a manifest. File hashes and base bounds
    /// are checked separately by [`verify`], which needs the base file.
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("read overlay manifest {}", path.display()))?;
        let manifest: Self = serde_json::from_str(&text)
            .with_context(|| format!("parse overlay manifest {}", path.display()))?;
        manifest.validate_structure()?;
        Ok(manifest)
    }

    /// Structural rules that do not need the base file.
    pub fn validate_structure(&self) -> Result<()> {
        if self.format != OVERLAY_FORMAT {
            bail!(
                "unsupported overlay format {:?}; expected {:?}",
                self.format,
                OVERLAY_FORMAT
            );
        }
        if self.base.sha256.len() != 64
            || !self
                .base
                .sha256
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        {
            bail!("overlay base.sha256 must be 64 lowercase hex characters");
        }
        if self.base.bytes == 0 {
            bail!("overlay base.bytes must be non-zero; an offset without a base hash/length is refused");
        }
        for (index, delta) in self.deltas.iter().enumerate() {
            if delta.tensor.trim().is_empty() {
                bail!("delta[{index}] has an empty tensor name");
            }
            if !matches!(delta.dtype.as_str(), "f32" | "f16") {
                bail!(
                    "delta[{index}] dtype {:?} is not supported; use \"f32\" or \"f16\"",
                    delta.dtype
                );
            }
            if delta.length == 0 {
                bail!("delta[{index}] has zero length");
            }
            // Checked arithmetic: a hostile offset+length must not wrap.
            delta
                .offset_elements
                .checked_add(delta.length)
                .with_context(|| format!("delta[{index}] offset+length overflows u64"))?;
            if delta.sha256.len() != 64
                || !delta
                    .sha256
                    .bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
            {
                bail!("delta[{index}] sha256 must be 64 lowercase hex characters");
            }
            if delta.file.trim().is_empty() {
                bail!("delta[{index}] has an empty file");
            }
        }
        Ok(())
    }

    /// Directory used to resolve relative delta paths.
    pub fn base_dir(manifest_path: &Path) -> PathBuf {
        manifest_path
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."))
    }
}

/// Bytes per delta element.
pub fn delta_element_bytes(dtype: &str) -> Result<usize> {
    match dtype {
        "f32" => Ok(4),
        "f16" => Ok(2),
        other => bail!("unsupported delta dtype {other:?}"),
    }
}

/// One tensor entry from a safetensors header. Offsets are absolute byte
/// offsets into the file.
#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub start: u64,
    pub end: u64,
}

impl TensorInfo {
    pub fn elements(&self) -> u64 {
        self.shape.iter().map(|&d| d as u64).product()
    }
}

/// A safetensors header plus the file layout needed to rewrite it.
#[derive(Debug, Clone)]
pub struct SafetensorsIndex {
    pub file_bytes: u64,
    pub data_offset: u64,
    pub header_bytes: Vec<u8>,
    pub tensors: BTreeMap<String, TensorInfo>,
}

/// Parse a safetensors header without loading tensor data.
pub fn read_index(path: &Path) -> Result<SafetensorsIndex> {
    let mut file =
        BufReader::new(File::open(path).with_context(|| format!("open base {}", path.display()))?);
    let file_bytes = file.get_ref().metadata()?.len();
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)
        .with_context(|| format!("read safetensors header length from {}", path.display()))?;
    let header_len = u64::from_le_bytes(len_buf) as usize;
    if header_len == 0 || header_len > 100 * 1024 * 1024 {
        bail!("implausible safetensors header length {header_len}");
    }
    let mut header_bytes = vec![0u8; header_len];
    file.read_exact(&mut header_bytes)
        .with_context(|| format!("read safetensors header from {}", path.display()))?;
    let data_offset = 8 + header_len as u64;
    if data_offset > file_bytes {
        bail!("safetensors header extends beyond the file");
    }
    let raw: serde_json::Map<String, serde_json::Value> =
        serde_json::from_slice(&header_bytes).context("parse safetensors header JSON")?;

    let mut tensors = BTreeMap::new();
    for (name, value) in raw {
        if name == "__metadata__" {
            continue;
        }
        let obj = value
            .as_object()
            .with_context(|| format!("tensor entry {name:?} is not an object"))?;
        let dtype = obj
            .get("dtype")
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .to_string();
        let shape: Vec<usize> = obj
            .get("shape")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_u64().map(|n| n as usize))
                    .collect()
            })
            .unwrap_or_default();
        let offsets: Vec<u64> = obj
            .get("data_offsets")
            .and_then(|v| v.as_array())
            .map(|arr| arr.iter().filter_map(|v| v.as_u64()).collect())
            .unwrap_or_default();
        if offsets.len() != 2 || offsets[1] < offsets[0] {
            bail!("tensor {name:?} has invalid data_offsets");
        }
        let start = data_offset + offsets[0];
        let end = data_offset + offsets[1];
        if end > file_bytes {
            bail!("tensor {name:?} data exceeds the file length");
        }
        tensors.insert(
            name,
            TensorInfo {
                dtype,
                shape,
                start,
                end,
            },
        );
    }
    Ok(SafetensorsIndex {
        file_bytes,
        data_offset,
        header_bytes,
        tensors,
    })
}

/// Stream the SHA-256 of a file.
pub fn file_sha256(path: &Path) -> Result<String> {
    use sha2::{Digest, Sha256};
    let mut file =
        File::open(path).with_context(|| format!("open {} for hashing", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 8 * 1024 * 1024];
    loop {
        let read = file.read(&mut buf)?;
        if read == 0 {
            break;
        }
        hasher.update(&buf[..read]);
    }
    let digest = hasher.finalize();
    let mut out = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(out, "{byte:02x}");
    }
    Ok(out)
}

/// Refuse a non-safetensors overlay by name. Quantised weights need a
/// different contract (block scales, codebooks, packed layouts), so GGUF is
/// not silently accepted.
pub fn refuse_non_safetensors(path: &Path) -> Result<()> {
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().to_lowercase())
        .unwrap_or_default();
    if name.ends_with(".gguf") {
        bail!(
            "GGUF overlay refused: {} is a quantised artefact, and quantised weights need a \
             different overlay contract. Overlays are defined against safetensors bases only.",
            path.display()
        );
    }
    Ok(())
}

/// A delta resolved against its tensor: element offset plus f32 values.
#[derive(Debug, Clone)]
pub struct ResolvedDelta {
    pub offset_elements: usize,
    pub values: Vec<f32>,
}

/// A manifest verified against its exact base.
#[derive(Debug, Clone)]
pub struct VerifiedOverlay {
    pub manifest: OverlayManifest,
    pub index: SafetensorsIndex,
    /// Per tensor, non-overlapping resolved deltas.
    pub deltas: BTreeMap<String, Vec<ResolvedDelta>>,
}

impl VerifiedOverlay {
    /// Apply the deltas to one loaded f32 tensor, in place.
    pub fn apply_to_tensor(&self, name: &str, values: &mut [f32]) {
        let Some(deltas) = self.deltas.get(name) else {
            return;
        };
        for delta in deltas {
            let end = delta.offset_elements + delta.values.len();
            if end > values.len() {
                // Verification already proved this against the header; keep
                // the invariant here rather than panicking on a stale call.
                continue;
            }
            for (dst, add) in values[delta.offset_elements..end]
                .iter_mut()
                .zip(&delta.values)
            {
                *dst += *add;
            }
        }
    }

    /// Whether any delta touches this tensor.
    pub fn touches(&self, name: &str) -> bool {
        self.deltas.contains_key(name)
    }
}

fn dtype_family_ok(base: &str, delta: &str) -> bool {
    match delta {
        "f32" => base == "F32",
        "f16" => base == "F16" || base == "BF16",
        _ => false,
    }
}

/// Verify a manifest against the exact base file and load every delta value.
///
/// Refuses: base hash/length mismatch, a GGUF base or delta, an unknown
/// tensor, an out-of-bounds element range, a storage-width mismatch, a delta
/// file hash/size mismatch, overlapping ranges in one tensor, or a
/// non-finite delta value.
pub fn verify(manifest_path: &Path, base_path: &Path) -> Result<VerifiedOverlay> {
    refuse_non_safetensors(base_path)?;
    let manifest = OverlayManifest::load(manifest_path)?;
    let dir = OverlayManifest::base_dir(manifest_path);

    let actual_bytes = std::fs::metadata(base_path)
        .with_context(|| format!("stat base {}", base_path.display()))?
        .len();
    if actual_bytes != manifest.base.bytes {
        bail!(
            "base length mismatch: manifest says {} bytes, {} is {} bytes",
            manifest.base.bytes,
            base_path.display(),
            actual_bytes
        );
    }
    let actual_hash = file_sha256(base_path)?;
    if actual_hash != manifest.base.sha256 {
        bail!(
            "base hash mismatch: manifest is bound to {}, {} hashes to {}",
            manifest.base.sha256,
            base_path.display(),
            actual_hash
        );
    }

    let index = read_index(base_path)?;
    let mut resolved: BTreeMap<String, Vec<ResolvedDelta>> = BTreeMap::new();
    let mut occupied: BTreeMap<String, Vec<(u64, u64)>> = BTreeMap::new();

    for (i, delta) in manifest.deltas.iter().enumerate() {
        let info = index.tensors.get(&delta.tensor).ok_or_else(|| {
            anyhow::anyhow!(
                "delta[{i}] references unknown tensor {:?}; the overlay is bound to a different \
                 base or the tensor was renamed",
                delta.tensor
            )
        })?;
        if !dtype_family_ok(&info.dtype, &delta.dtype) {
            bail!(
                "delta[{i}] dtype mismatch: delta is {:?} but base tensor {:?} is {}",
                delta.dtype,
                delta.tensor,
                info.dtype
            );
        }
        let elements = info.elements();
        let end = delta
            .offset_elements
            .checked_add(delta.length)
            .context("delta offset+length overflow")?;
        if end > elements {
            bail!(
                "delta[{i}] out of bounds: tensor {:?} has {} elements, delta covers [{}, {})",
                delta.tensor,
                elements,
                delta.offset_elements,
                end
            );
        }
        for (start, stop) in occupied.get(&delta.tensor).into_iter().flatten() {
            if delta.offset_elements < *stop && *start < end {
                bail!(
                    "delta[{i}] overlaps delta[{start}, {stop}) on tensor {:?}",
                    delta.tensor
                );
            }
        }

        let delta_path = dir.join(&delta.file);
        refuse_non_safetensors(&delta_path)?;
        let actual = file_sha256(&delta_path)
            .with_context(|| format!("hash delta file {}", delta_path.display()))?;
        if actual != delta.sha256 {
            bail!(
                "delta[{i}] file hash mismatch: manifest says {}, {} hashes to {}",
                delta.sha256,
                delta_path.display(),
                actual
            );
        }
        let element_bytes = delta_element_bytes(&delta.dtype)?;
        let expected = delta.length as u128 * element_bytes as u128;
        let actual_size = std::fs::metadata(&delta_path)?.len() as u128;
        if actual_size != expected {
            bail!(
                "delta[{i}] file size mismatch: {} elements of {} = {} bytes, {} is {} bytes",
                delta.length,
                delta.dtype,
                expected,
                delta_path.display(),
                actual_size
            );
        }

        let values = read_delta_values(&delta_path, &delta.dtype, delta.length as usize)?;
        if values.iter().any(|v| !v.is_finite()) {
            bail!("delta[{i}] contains a non-finite value");
        }
        occupied
            .entry(delta.tensor.clone())
            .or_default()
            .push((delta.offset_elements, end));
        resolved
            .entry(delta.tensor.clone())
            .or_default()
            .push(ResolvedDelta {
                offset_elements: delta.offset_elements as usize,
                values,
            });
    }

    Ok(VerifiedOverlay {
        manifest,
        index,
        deltas: resolved,
    })
}

/// Read a flat raw delta file as f32 values.
pub fn read_delta_values(path: &Path, dtype: &str, elements: usize) -> Result<Vec<f32>> {
    let mut file = BufReader::new(File::open(path)?);
    let mut out = Vec::with_capacity(elements);
    match dtype {
        "f32" => {
            let mut buf = [0u8; 4];
            for _ in 0..elements {
                file.read_exact(&mut buf)?;
                out.push(f32::from_le_bytes(buf));
            }
        }
        "f16" => {
            let mut buf = [0u8; 2];
            for _ in 0..elements {
                file.read_exact(&mut buf)?;
                out.push(half::f16::from_bits(u16::from_le_bytes(buf)).to_f32());
            }
        }
        other => bail!("unsupported delta dtype {other:?}"),
    }
    Ok(out)
}

/// Read a tensor's raw bytes at its header offsets.
pub fn read_tensor_bytes(path: &Path, info: &TensorInfo) -> Result<Vec<u8>> {
    let mut file = File::open(path)?;
    file.seek(SeekFrom::Start(info.start))?;
    let mut bytes = vec![0u8; (info.end - info.start) as usize];
    file.read_exact(&mut bytes)?;
    Ok(bytes)
}
