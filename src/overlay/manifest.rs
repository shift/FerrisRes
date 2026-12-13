//! `ferrisres.overlay.v1` manifest parsing, binding and verification.
//!
//! A weights overlay is a set of sparse element-wise deltas against one exact
//! base: a safetensors file, or a quantised GGUF file. The manifest never carries a bare offset: every delta is
//! bound to the base's SHA-256 and byte length, and to the delta file's own
//! SHA-256. A manifest whose base does not match the file on disk is refused
//! before a single weight is read.
//!
//! Deltas are stored as one flat raw file per entry, little-endian, in `f32`
//! or `f16`. The storage rule is enforced, not assumed:
//!
//! - safetensors: `f32` deltas require an `F32` tensor, `f16` deltas require
//!   `F16` or `BF16`;
//! - GGUF: deltas are always `f32`, bound to each edited tensor's quant type
//!   in `base.tensors`, and the offset is in dequantised elements.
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
    /// Lowercase hex SHA-256 of the whole base file.
    pub sha256: String,
    /// Exact byte length of that file.
    pub bytes: u64,
    /// `"safetensors"` or `"gguf"`. Manifests written before this field
    /// existed are safetensors.
    #[serde(default = "default_base_format")]
    pub format: String,
    /// For GGUF bases, the quant type of every tensor the overlay edits.
    /// Empty for safetensors.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tensors: Vec<BaseTensorRef>,
}

fn default_base_format() -> String {
    "safetensors".to_string()
}

/// One GGUF tensor declared by the manifest, with the quant type the overlay
/// was built against.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BaseTensorRef {
    pub name: String,
    pub quant_type: String,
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
    /// The serving path the evidence was produced on: `"cpu_f32_delta"` or
    /// `"gpu_q8_replacement"`. Absent when the evidence came from a base.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub serving: Option<String>,
    /// The tensors actually replaced, with the hash of the replacement bytes.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub applied_tensors: Vec<AppliedTensor>,
}

/// One tensor replacement materialised for serving.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AppliedTensor {
    pub name: String,
    /// Base quant type the delta was applied to.
    pub base_quant_type: String,
    /// Replacement storage: `"F32"` (CPU) or `"Q8_0"` (GPU).
    pub replacement_quant_type: String,
    /// SHA-256 of the replacement tensor bytes.
    pub sha256: String,
    /// `"cpu_f32_delta"` or `"gpu_q8_replacement"`.
    pub serving: String,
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
        match self.base.format.as_str() {
            "safetensors" => {
                if !self.base.tensors.is_empty() {
                    bail!("base.tensors is only valid for a GGUF base");
                }
            }
            "gguf" => {
                if self.base.tensors.is_empty() {
                    bail!("a GGUF overlay must declare base.tensors with each tensor's quant type");
                }
                let mut seen = std::collections::BTreeSet::new();
                for tensor in &self.base.tensors {
                    if tensor.name.trim().is_empty() || tensor.quant_type.trim().is_empty() {
                        bail!("base.tensors entries need a name and a quant type");
                    }
                    if !is_supported_gguf_quant(&tensor.quant_type) {
                        bail!(
                            "base.tensors declares unsupported GGUF quant type {:?} for {:?}",
                            tensor.quant_type,
                            tensor.name
                        );
                    }
                    if !seen.insert(tensor.name.as_str()) {
                        bail!("base.tensors declares {:?} twice", tensor.name);
                    }
                }
            }
            other => {
                bail!("unsupported base format {other:?}; expected \"safetensors\" or \"gguf\"")
            }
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
            if self.base.format == "gguf" && delta.dtype != "f32" {
                bail!(
                    "delta[{index}] dtype {:?} is not valid for a GGUF base; GGUF deltas stay f32",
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
            if self.base.format == "gguf"
                && !self.base.tensors.iter().any(|t| t.name == delta.tensor)
            {
                bail!(
                    "delta[{index}] edits {:?}, which base.tensors does not declare",
                    delta.tensor
                );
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

/// Refuse a GGUF *delta file* by name. The base may be GGUF; a delta is always
/// a flat raw f32 file, never another quantised artefact.
pub fn refuse_non_safetensors(path: &Path) -> Result<()> {
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().to_lowercase())
        .unwrap_or_default();
    if name.ends_with(".gguf") {
        bail!(
            "GGUF delta refused: {} is a quantised artefact. A GGUF *base* is supported, \
             but its deltas must be flat raw f32 files with element offsets.",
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

/// Safetensors or GGUF tensor metadata for a verified overlay.
#[derive(Debug, Clone)]
pub enum BaseIndex {
    Safetensors(SafetensorsIndex),
    Gguf(GgufIndex),
}

#[derive(Debug, Clone)]
pub struct GgufTensor {
    pub quant_type: String,
    pub dimensions: Vec<u64>,
    pub elements: u64,
}

#[derive(Debug, Clone)]
pub struct GgufIndex {
    pub total_tensors: usize,
    /// Only the tensors the overlay edits.
    pub tensors: BTreeMap<String, GgufTensor>,
}

/// A manifest verified against its exact base.
#[derive(Debug, Clone)]
pub struct VerifiedOverlay {
    pub manifest: OverlayManifest,
    pub index: BaseIndex,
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

/// GGUF quant types the dequantiser can materialise for an overlay.
pub fn is_supported_gguf_quant(name: &str) -> bool {
    matches!(
        name,
        "F32"
            | "F16"
            | "BF16"
            | "Q4_0"
            | "Q4_1"
            | "Q5_0"
            | "Q5_1"
            | "Q8_0"
            | "Q8_1"
            | "Q2_K"
            | "Q3_K"
            | "Q4_K"
            | "Q5_K"
            | "Q6_K"
            | "Q8_K"
            | "IQ1_S"
            | "IQ1_M"
            | "IQ2_XXS"
            | "IQ2_XS"
            | "IQ2_S"
            | "IQ3_XXS"
            | "IQ3_S"
            | "IQ4_NL"
            | "IQ4_XS"
    )
}

/// Element-range check shared by both base formats. The units are elements,
/// never bytes: a byte offset that fits can still exceed the tensor.
pub fn check_element_range(
    tensor: &str,
    elements: u64,
    offset: u64,
    length: u64,
    index: usize,
) -> Result<u64> {
    let end = offset
        .checked_add(length)
        .with_context(|| format!("delta[{index}] offset+length overflows u64"))?;
    if end > elements {
        bail!(
            "delta[{index}] out of bounds: tensor {tensor:?} has {elements} elements, delta covers [{offset}, {end})"
        );
    }
    Ok(end)
}

fn check_overlap(
    occupied: &mut BTreeMap<String, Vec<(u64, u64)>>,
    tensor: &str,
    start: u64,
    end: u64,
    index: usize,
) -> Result<()> {
    for (prev_start, prev_end) in occupied.get(tensor).into_iter().flatten() {
        if start < *prev_end && *prev_start < end {
            bail!("delta[{index}] overlaps delta[{prev_start}, {prev_end}) on tensor {tensor:?}");
        }
    }
    occupied
        .entry(tensor.to_string())
        .or_default()
        .push((start, end));
    Ok(())
}

fn base_binding(manifest: &OverlayManifest, base_path: &Path) -> Result<()> {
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
    Ok(())
}

fn load_delta_values(
    manifest: &OverlayManifest,
    dir: &Path,
    index: usize,
    delta: &Delta,
) -> Result<Vec<f32>> {
    let delta_path = dir.join(&delta.file);
    refuse_non_safetensors(&delta_path)?;
    let actual = file_sha256(&delta_path)
        .with_context(|| format!("hash delta file {}", delta_path.display()))?;
    if actual != delta.sha256 {
        bail!(
            "delta[{index}] file hash mismatch: manifest says {}, {} hashes to {}",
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
            "delta[{index}] file size mismatch: {} elements of {} = {} bytes, {} is {} bytes",
            delta.length,
            delta.dtype,
            expected,
            delta_path.display(),
            actual_size
        );
    }
    let values = read_delta_values(&delta_path, &delta.dtype, delta.length as usize)?;
    if values.iter().any(|v| !v.is_finite()) {
        bail!("delta[{index}] contains a non-finite value");
    }
    let _ = manifest;
    Ok(values)
}

/// Verify a manifest against the exact base file and load every delta value.
///
/// Refuses: base hash/length mismatch, an unknown tensor, an out-of-bounds
/// element range, a storage-width mismatch, a delta file hash/size mismatch,
/// overlapping ranges in one tensor, a non-finite delta value, a base/format
/// mismatch, and a GGUF tensor whose quant type differs from the manifest.
pub fn verify(manifest_path: &Path, base_path: &Path) -> Result<VerifiedOverlay> {
    let manifest = OverlayManifest::load(manifest_path)?;
    let dir = OverlayManifest::base_dir(manifest_path);
    base_binding(&manifest, base_path)?;

    match manifest.base.format.as_str() {
        "safetensors" => {
            refuse_non_safetensors(base_path)?;
            verify_safetensors(manifest, &dir, base_path)
        }
        "gguf" => verify_gguf(manifest, &dir, base_path),
        other => bail!("unsupported base format {other:?}"),
    }
}

fn verify_safetensors(
    manifest: OverlayManifest,
    dir: &Path,
    base_path: &Path,
) -> Result<VerifiedOverlay> {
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
        let end = check_element_range(
            &delta.tensor,
            info.elements(),
            delta.offset_elements,
            delta.length,
            i,
        )?;
        check_overlap(&mut occupied, &delta.tensor, delta.offset_elements, end, i)?;
        let values = load_delta_values(&manifest, dir, i, delta)?;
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
        index: BaseIndex::Safetensors(index),
        deltas: resolved,
    })
}

fn verify_gguf(manifest: OverlayManifest, dir: &Path, base_path: &Path) -> Result<VerifiedOverlay> {
    let gguf = crate::model::gguf::load_gguf(base_path)
        .map_err(|e| anyhow::anyhow!("GGUF header refused: {e}"))?;
    let mut resolved: BTreeMap<String, Vec<ResolvedDelta>> = BTreeMap::new();
    let mut occupied: BTreeMap<String, Vec<(u64, u64)>> = BTreeMap::new();
    let mut tensors: BTreeMap<String, GgufTensor> = BTreeMap::new();

    for (i, delta) in manifest.deltas.iter().enumerate() {
        let info = gguf.tensor_infos.get(&delta.tensor).ok_or_else(|| {
            anyhow::anyhow!(
                "delta[{i}] references unknown GGUF tensor {:?}",
                delta.tensor
            )
        })?;
        let declared = manifest
            .base
            .tensors
            .iter()
            .find(|t| t.name == delta.tensor)
            .ok_or_else(|| anyhow::anyhow!("delta[{i}] has no base.tensors declaration"))?;
        let actual_quant = info.ggml_type.name();
        if declared.quant_type != actual_quant {
            bail!(
                "delta[{i}] quant type mismatch: manifest says {:?} but GGUF tensor {:?} is {actual_quant}",
                declared.quant_type,
                delta.tensor
            );
        }
        // Dequantising once proves this build supports the quant family; it
        // also gives the true element count used for bounds.
        let loaded = gguf
            .load_tensor(&delta.tensor)
            .map_err(|e| anyhow::anyhow!("delta[{i}] GGUF tensor {:?}: {e}", delta.tensor))?;
        let elements = loaded.data.len() as u64;
        let dimensions = info.dimensions.clone();
        let end = check_element_range(
            &delta.tensor,
            elements,
            delta.offset_elements,
            delta.length,
            i,
        )?;
        check_overlap(&mut occupied, &delta.tensor, delta.offset_elements, end, i)?;
        let values = load_delta_values(&manifest, dir, i, delta)?;
        resolved
            .entry(delta.tensor.clone())
            .or_default()
            .push(ResolvedDelta {
                offset_elements: delta.offset_elements as usize,
                values,
            });
        tensors.insert(
            delta.tensor.clone(),
            GgufTensor {
                quant_type: actual_quant.to_string(),
                dimensions,
                elements,
            },
        );
    }

    Ok(VerifiedOverlay {
        manifest,
        index: BaseIndex::Gguf(GgufIndex {
            total_tensors: gguf.tensor_infos.len(),
            tensors,
        }),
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
