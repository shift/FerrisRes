//! Deterministic corpus builder.
//!
//! Pipeline: acquire (local, git or hf source) -> licence gate -> scan ->
//! filter -> dedupe -> tokenize -> pack -> shard -> split -> manifest.

use crate::corpus::near_dedupe::{MinHashConfig, NearDedupe};
use crate::corpus::plan::{
    classify_split, sha256_hex, Plan, Split, TokenizerRecord, TokenizerSpec,
};
use crate::corpus::secret;
use crate::corpus::stats::Stats;
use crate::corpus::text::{parse_publication_year, DocumentFilters, TextDocument};
use crate::model::tokenizer::{HfTokenizer, SimpleTokenizer};
use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

pub const SUPPORTED_EXTENSIONS: [&str; 5] = ["jsonl", "md", "nix", "rs", "txt"];
pub const BOUNDARY_POLICY: &str = "no_cross_document";
pub const REMAINDER_POLICY: &str = "drop_partial_window";

/// Raw text (`.txt`, `.md`, `.rs`, `.nix`) is split into independent documents
/// of at most this many bytes, grouped at blank-line paragraph boundaries.
/// 64 KiB keeps a secret hit or an invalid UTF-8 sequence local to one chunk
/// instead of discarding a whole multi-hundred-megabyte file.
pub const TEXT_DOCUMENT_MAX_BYTES: usize = 64 * 1024;

// ---------------------------------------------------------------------------
// Manifest / index records
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BuilderRecord {
    pub name: String,
    pub version: String,
    pub plan_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CorpusRecord {
    pub name: String,
    pub version: String,
    pub seq_len: usize,
    pub seed: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SplitRecord {
    pub val: f64,
    pub heldout: f64,
    pub rule: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SourceRecord {
    pub id: String,
    /// `local`, `git` or `hf`. Empty on manifests written before kinds existed.
    #[serde(default)]
    pub kind: String,
    pub path: String,
    pub licence: String,
    pub revision: String,
    pub weight: f64,
    pub files_seen: u64,
    pub files_kept: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileRecord {
    pub source_id: String,
    pub path: String,
    pub sha256: String,
    pub bytes: u64,
    pub tokens: u64,
    pub split: Split,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FiltersRecord {
    pub extensions: Vec<String>,
    pub boundary_policy: String,
    pub remainder_policy: String,
    /// Plan minimum publication year, when one was set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_publication_year: Option<i32>,
    /// Plan non-ASCII ratio ceiling, when one was set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_non_ascii_ratio: Option<f32>,
    #[serde(default)]
    pub join_hyphenated_linebreaks: bool,
    #[serde(default)]
    pub unwrap_hard_wrapped_lines: bool,
    /// Near-dedupe settings, or `None` when the stage was disabled.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub near_dedupe: Option<NearDedupeRecord>,
}

/// The near-dedupe stage as applied by a build.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NearDedupeRecord {
    pub shingle_size: usize,
    pub bands: usize,
    pub rows: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackingRecord {
    pub seq_len: usize,
    pub boundary_policy: String,
    pub remainder_policy: String,
    pub remainder_tokens_dropped: BTreeMap<String, u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CountsRecord {
    pub files_seen: u64,
    pub documents: u64,
    pub bytes: u64,
    pub tokens: u64,
    pub documents_by_split: BTreeMap<String, u64>,
    pub tokens_by_split: BTreeMap<String, u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SecretScanRecord {
    pub patterns: Vec<String>,
    pub findings: u64,
    /// Documents (chunks) dropped because they contained a secret. One hit
    /// drops only its own chunk, never the file it came from.
    #[serde(alias = "files_dropped")]
    pub documents_dropped: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShardRecord {
    pub split: Split,
    pub file: String,
    pub sha256: String,
    pub bytes: u64,
    pub tokens: u64,
    pub documents: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Manifest {
    pub builder: BuilderRecord,
    pub corpus: CorpusRecord,
    pub tokenizer: TokenizerRecord,
    pub split: SplitRecord,
    pub sources: Vec<SourceRecord>,
    pub files: Vec<FileRecord>,
    pub filters: FiltersRecord,
    pub packing: PackingRecord,
    pub counts: CountsRecord,
    pub drop_reasons: BTreeMap<String, u64>,
    pub secret_scan: SecretScanRecord,
    pub shards: Vec<ShardRecord>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexDoc {
    pub source_id: String,
    pub path: String,
    pub sha256: String,
    pub token_start: u64,
    pub token_end: u64,
    pub byte_start: u64,
    pub byte_end: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexShard {
    pub split: Split,
    pub file: String,
    pub tokens: u64,
    pub documents: Vec<IndexDoc>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Index {
    pub seq_len: usize,
    pub tokenizer_id: String,
    pub shards: Vec<IndexShard>,
}

// ---------------------------------------------------------------------------
// Build result
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct BuildSummary {
    pub out_dir: PathBuf,
    pub manifest_sha256: String,
    pub shards: Vec<ShardRecord>,
    pub tokens: u64,
    pub documents: u64,
    pub files_seen: u64,
    pub drop_reasons: BTreeMap<String, u64>,
    pub resumed: bool,
}

impl BuildSummary {
    pub(crate) fn from_manifest(
        out_dir: &Path,
        manifest: &Manifest,
        manifest_sha256: String,
        resumed: bool,
    ) -> Self {
        Self {
            out_dir: out_dir.to_path_buf(),
            manifest_sha256,
            shards: manifest.shards.clone(),
            tokens: manifest.counts.tokens,
            documents: manifest.counts.documents,
            files_seen: manifest.counts.files_seen,
            drop_reasons: manifest.drop_reasons.clone(),
            resumed,
        }
    }
}

// ---------------------------------------------------------------------------
// Internal records
// ---------------------------------------------------------------------------

struct RawFile {
    source_id: String,
    rel_path: String,
    extension: String,
    bytes: Vec<u8>,
    sha256: String,
}

struct Doc {
    source_id: String,
    rel_path: String,
    raw_sha256: String,
    bytes: u64,
    tokens: Vec<u16>,
    split: Split,
}

// ---------------------------------------------------------------------------
// Tokenizer
// ---------------------------------------------------------------------------

/// The tokenizer a plan selects: the v1 byte tokenizer, or a loaded BPE
/// `tokenizer.json`.
enum LoadedTokenizer {
    Byte(SimpleTokenizer),
    Bpe(HfTokenizer),
}

impl LoadedTokenizer {
    fn encode(&self, text: &str) -> Vec<u32> {
        match self {
            LoadedTokenizer::Byte(tokenizer) => tokenizer.encode(text),
            LoadedTokenizer::Bpe(tokenizer) => tokenizer.encode(text),
        }
    }
}

/// Load the tokenizer named by a validated plan and build its manifest record.
/// The BPE record's `sha256` is the hash of the file bytes, not of its path.
fn load_tokenizer(spec: &TokenizerSpec) -> Result<(LoadedTokenizer, TokenizerRecord)> {
    match spec.kind.as_str() {
        "byte" => Ok((
            LoadedTokenizer::Byte(SimpleTokenizer::new()),
            crate::corpus::plan::tokenizer_record(),
        )),
        "bpe" => {
            let path = spec
                .path
                .as_deref()
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .context("plan tokenizer kind 'bpe' requires a path")?;
            let bytes =
                std::fs::read(path).with_context(|| format!("cannot read tokenizer {path}"))?;
            let tokenizer = HfTokenizer::from_tokenizer_json(Path::new(path))
                .map_err(|err| anyhow!("{err}"))?;
            let vocab_size = tokenizer.vocab_size();
            if vocab_size > u16::MAX as usize {
                bail!(
                    "tokenizer vocab size {vocab_size} exceeds 65535; shards store token ids as u16"
                );
            }
            let sha256 = sha256_hex(&bytes);
            let record = TokenizerRecord {
                kind: "bpe".to_string(),
                id: format!("ferrisres-bpe-v1-{sha256}"),
                vocab_size,
                sha256,
            };
            Ok((LoadedTokenizer::Bpe(tokenizer), record))
        }
        other => bail!("plan tokenizer kind '{other}' is not supported (expected 'byte' or 'bpe')"),
    }
}

// ---------------------------------------------------------------------------
// Build
// ---------------------------------------------------------------------------

/// Build a corpus from a local-file plan.
pub fn build(plan_path: &Path, out: &Path, resume: bool) -> Result<BuildSummary> {
    let (plan_bytes, plan) = Plan::load(plan_path)?;
    let plan_sha256 = sha256_hex(&plan_bytes);
    let (tokenizer, tokenizer_record) = load_tokenizer(&plan.tokenizer)?;

    let manifest_path = out.join("manifest.json");
    if manifest_path.exists() {
        if !resume {
            bail!(
                "output directory {} already contains a corpus; pass --resume or choose a new --out",
                out.display()
            );
        }
        let existing_bytes = std::fs::read(&manifest_path)
            .with_context(|| format!("cannot read {}", manifest_path.display()))?;
        let existing: Manifest = serde_json::from_slice(&existing_bytes)
            .with_context(|| format!("{} is not a valid manifest", manifest_path.display()))?;
        if existing.builder.plan_sha256 != plan_sha256 {
            bail!(
                "cannot resume: plan {} changed since the corpus was built",
                plan_path.display()
            );
        }
        if existing.tokenizer.id != tokenizer_record.id {
            bail!(
                "cannot append: output directory tokenizer '{}' differs from plan tokenizer '{}'",
                existing.tokenizer.id,
                tokenizer_record.id
            );
        }
        let verified = crate::corpus::inspect::verify(out).with_context(|| {
            format!(
                "cannot resume: existing corpus at {} failed verification",
                out.display()
            )
        })?;
        return Ok(BuildSummary::from_manifest(
            out,
            &existing,
            verified.manifest_sha256,
            true,
        ));
    }

    if out.exists() && !resume && dir_has_entries(out)? {
        bail!(
            "output directory {} is not empty; pass --resume or choose a new --out",
            out.display()
        );
    }
    std::fs::create_dir_all(out.join("shards"))
        .with_context(|| format!("cannot create {}", out.join("shards").display()))?;

    let mut sources = plan.sources.clone();
    sources.sort_by(|a, b| a.id.cmp(&b.id));

    let mut files_seen_by_source: BTreeMap<String, u64> = BTreeMap::new();
    let mut resolved_revisions: BTreeMap<String, String> = BTreeMap::new();
    let cache = crate::corpus::sources::default_cache_dir();
    let mut raw_files = Vec::new();
    for source in &sources {
        let acquired = crate::corpus::sources::acquire(source, &cache)
            .with_context(|| format!("cannot acquire source '{}'", source.id))?;
        resolved_revisions.insert(source.id.clone(), acquired.revision.clone());

        match acquired.files {
            Some(files) => {
                *files_seen_by_source.entry(source.id.clone()).or_insert(0) += files.len() as u64;
                for file in files {
                    let extension = path_extension(&file.rel_path);
                    let bytes = std::fs::read(&file.path)
                        .with_context(|| format!("cannot read {}", file.path.display()))?;
                    raw_files.push(RawFile {
                        source_id: source.id.clone(),
                        rel_path: file.rel_path,
                        extension,
                        bytes,
                        sha256: file.sha256,
                    });
                }
            }
            None => {
                let discovered = discover_files(&acquired.root)
                    .with_context(|| format!("cannot scan source '{}'", source.id))?;
                *files_seen_by_source.entry(source.id.clone()).or_insert(0) +=
                    discovered.len() as u64;
                for (rel_path, abs_path, extension) in discovered {
                    let bytes = std::fs::read(&abs_path)
                        .with_context(|| format!("cannot read {}", abs_path.display()))?;
                    let sha256 = sha256_hex(&bytes);
                    raw_files.push(RawFile {
                        source_id: source.id.clone(),
                        rel_path,
                        extension,
                        bytes,
                        sha256,
                    });
                }
            }
        }
    }

    raw_files.sort_by(|a, b| {
        a.source_id
            .cmp(&b.source_id)
            .then_with(|| a.rel_path.cmp(&b.rel_path))
            .then_with(|| a.sha256.cmp(&b.sha256))
    });

    let mut docs: Vec<Doc> = Vec::new();
    let mut seen_hashes: BTreeSet<String> = BTreeSet::new();
    let mut drop_reasons: BTreeMap<String, u64> = BTreeMap::new();
    let mut secret_findings = 0u64;
    let mut secret_documents_dropped = 0u64;
    let filters = DocumentFilters::from_spec(&plan.filters);
    let mut near_dedupe = if plan.near_dedupe.enabled {
        Some(NearDedupe::new(MinHashConfig {
            shingle_size: plan.near_dedupe.shingle_size,
            bands: plan.near_dedupe.bands,
            rows: plan.near_dedupe.rows,
            seed: plan.seed,
        }))
    } else {
        None
    };

    for raw in raw_files {
        // One JSONL row is one document (with its own publication year). Raw
        // text is split into bounded, independent chunks before scanning, so
        // one secret paragraph or one invalid UTF-8 sequence drops only its
        // own chunk.
        let chunks: Vec<TextDocument> = if raw.extension == "jsonl" {
            match jsonl_documents(&raw.bytes) {
                Ok(documents) => documents,
                Err(reason) => {
                    *drop_reasons.entry(reason.to_string()).or_insert(0) += 1;
                    continue;
                }
            }
        } else {
            split_text_documents(&raw.bytes)
                .into_iter()
                .map(|chunk| TextDocument::from_text(chunk.to_vec()))
                .collect()
        };

        if chunks.is_empty() {
            *drop_reasons.entry("empty".to_string()).or_insert(0) += 1;
            continue;
        }

        for chunk in chunks {
            let text = match String::from_utf8(chunk.text) {
                Ok(text) => text,
                Err(_) => {
                    *drop_reasons.entry("invalid_utf8".to_string()).or_insert(0) += 1;
                    continue;
                }
            };

            let transformed = filters.transform(&text);
            let trimmed = transformed.trim();
            if trimmed.is_empty() {
                *drop_reasons.entry("empty".to_string()).or_insert(0) += 1;
                continue;
            }

            if let Some(reason) = filters.drop_reason(trimmed, chunk.publication_year) {
                *drop_reasons.entry(reason.to_string()).or_insert(0) += 1;
                continue;
            }

            let hits = secret::scan(&transformed);
            if !hits.is_empty() {
                secret_findings += hits.len() as u64;
                secret_documents_dropped += 1;
                *drop_reasons.entry("secret".to_string()).or_insert(0) += 1;
                continue;
            }

            let dedupe_hash = sha256_hex(trimmed.as_bytes());
            if !seen_hashes.insert(dedupe_hash.clone()) {
                *drop_reasons.entry("duplicate".to_string()).or_insert(0) += 1;
                continue;
            }

            if let Some(near_dedupe) = near_dedupe.as_mut() {
                if !near_dedupe.insert(trimmed) {
                    *drop_reasons
                        .entry("near_duplicate".to_string())
                        .or_insert(0) += 1;
                    continue;
                }
            }

            let split = classify_split(&dedupe_hash, plan.split.val, plan.split.heldout);
            let tokens: Vec<u16> = tokenizer
                .encode(&transformed)
                .into_iter()
                .map(|id| id as u16)
                .collect();

            docs.push(Doc {
                source_id: raw.source_id.clone(),
                rel_path: raw.rel_path.clone(),
                raw_sha256: raw.sha256.clone(),
                bytes: transformed.len() as u64,
                tokens,
                split,
            });
        }
    }

    let mut documents_by_split: BTreeMap<String, u64> = BTreeMap::new();
    let mut tokens_by_split: BTreeMap<String, u64> = BTreeMap::new();
    let mut remainder_by_split: BTreeMap<String, u64> = BTreeMap::new();
    for split in [Split::Train, Split::Val, Split::Heldout] {
        documents_by_split.insert(split.as_str().to_string(), 0);
        tokens_by_split.insert(split.as_str().to_string(), 0);
        remainder_by_split.insert(split.as_str().to_string(), 0);
    }

    let mut file_records = Vec::new();
    let mut shards = Vec::new();
    let mut index_shards = Vec::new();

    for split in [Split::Train, Split::Val, Split::Heldout] {
        let split_name = split.as_str();
        let mut data: Vec<u8> = Vec::new();
        let mut token_count = 0u64;
        let mut shard_documents = 0u64;
        let mut index_docs = Vec::new();

        for doc in docs.iter().filter(|doc| doc.split == split) {
            *documents_by_split.get_mut(split_name).expect("split key") += 1;

            let full_windows = doc.tokens.len() / plan.seq_len;
            let kept_tokens = full_windows * plan.seq_len;
            let remainder = doc.tokens.len() - kept_tokens;
            *remainder_by_split.get_mut(split_name).expect("split key") += remainder as u64;

            let token_start = token_count;
            for token in &doc.tokens[..kept_tokens] {
                data.extend_from_slice(&token.to_le_bytes());
            }
            token_count += kept_tokens as u64;

            if kept_tokens > 0 {
                index_docs.push(IndexDoc {
                    source_id: doc.source_id.clone(),
                    path: doc.rel_path.clone(),
                    sha256: doc.raw_sha256.clone(),
                    token_start,
                    token_end: token_count,
                    byte_start: token_start * 2,
                    byte_end: token_count * 2,
                });
                shard_documents += 1;
            }

            file_records.push(FileRecord {
                source_id: doc.source_id.clone(),
                path: doc.rel_path.clone(),
                sha256: doc.raw_sha256.clone(),
                bytes: doc.bytes,
                tokens: kept_tokens as u64,
                split,
            });
        }

        tokens_by_split.insert(split_name.to_string(), token_count);
        let file = format!("shards/{split_name}-00000.bin");
        let path = out.join(&file);
        std::fs::write(&path, &data).with_context(|| format!("cannot write {}", path.display()))?;
        shards.push(ShardRecord {
            split,
            file: file.clone(),
            sha256: sha256_hex(&data),
            bytes: data.len() as u64,
            tokens: token_count,
            documents: shard_documents,
        });
        index_shards.push(IndexShard {
            split,
            file,
            tokens: token_count,
            documents: index_docs,
        });
    }

    let mut files_kept_by_source: BTreeMap<String, u64> = BTreeMap::new();
    for doc in &docs {
        *files_kept_by_source
            .entry(doc.source_id.clone())
            .or_insert(0) += 1;
    }

    let source_records: Vec<SourceRecord> = sources
        .iter()
        .map(|source| SourceRecord {
            id: source.id.clone(),
            kind: source.kind.as_str().to_string(),
            path: crate::corpus::sources::redact_credentials(&source.path),
            licence: source.licence.clone().unwrap_or_default(),
            revision: resolved_revisions
                .get(&source.id)
                .cloned()
                .unwrap_or_else(|| source.revision.clone().unwrap_or_default()),
            weight: source.weight,
            files_seen: files_seen_by_source.get(&source.id).copied().unwrap_or(0),
            files_kept: files_kept_by_source.get(&source.id).copied().unwrap_or(0),
        })
        .collect();

    let total_tokens: u64 = tokens_by_split.values().sum();
    let total_bytes: u64 = docs.iter().map(|doc| doc.bytes).sum();

    let manifest = Manifest {
        builder: BuilderRecord {
            name: "ferrisres-corpus".to_string(),
            version: env!("CARGO_PKG_VERSION").to_string(),
            plan_sha256,
        },
        corpus: CorpusRecord {
            name: plan.name.clone(),
            version: plan.version.clone(),
            seq_len: plan.seq_len,
            seed: plan.seed,
        },
        tokenizer: tokenizer_record,
        split: SplitRecord {
            val: plan.split.val,
            heldout: plan.split.heldout,
            rule: "sha256_document_heldout_then_val_then_train".to_string(),
        },
        sources: source_records,
        files: file_records,
        filters: FiltersRecord {
            extensions: SUPPORTED_EXTENSIONS
                .iter()
                .map(|ext| ext.to_string())
                .collect(),
            boundary_policy: BOUNDARY_POLICY.to_string(),
            remainder_policy: REMAINDER_POLICY.to_string(),
            min_publication_year: plan.filters.min_publication_year,
            max_non_ascii_ratio: plan.filters.max_non_ascii_ratio,
            join_hyphenated_linebreaks: plan.filters.join_hyphenated_linebreaks,
            unwrap_hard_wrapped_lines: plan.filters.unwrap_hard_wrapped_lines,
            near_dedupe: plan.near_dedupe.enabled.then(|| NearDedupeRecord {
                shingle_size: plan.near_dedupe.shingle_size,
                bands: plan.near_dedupe.bands,
                rows: plan.near_dedupe.rows,
            }),
        },
        packing: PackingRecord {
            seq_len: plan.seq_len,
            boundary_policy: BOUNDARY_POLICY.to_string(),
            remainder_policy: REMAINDER_POLICY.to_string(),
            remainder_tokens_dropped: remainder_by_split,
        },
        counts: CountsRecord {
            files_seen: files_seen_by_source.values().sum(),
            documents: docs.len() as u64,
            bytes: total_bytes,
            tokens: total_tokens,
            documents_by_split,
            tokens_by_split,
        },
        drop_reasons,
        secret_scan: SecretScanRecord {
            patterns: secret::pattern_names(),
            findings: secret_findings,
            documents_dropped: secret_documents_dropped,
        },
        shards: shards.clone(),
    };

    let index = Index {
        seq_len: plan.seq_len,
        tokenizer_id: manifest.tokenizer.id.clone(),
        shards: index_shards,
    };

    let index_bytes = json_bytes(&index)?;
    let stats = Stats::from_manifest(&manifest);
    let stats_bytes = json_bytes(&stats)?;
    let manifest_bytes = json_bytes(&manifest)?;

    std::fs::write(out.join("index.json"), &index_bytes)
        .with_context(|| format!("cannot write {}", out.join("index.json").display()))?;
    std::fs::write(out.join("stats.json"), &stats_bytes)
        .with_context(|| format!("cannot write {}", out.join("stats.json").display()))?;
    std::fs::write(&manifest_path, &manifest_bytes)
        .with_context(|| format!("cannot write {}", manifest_path.display()))?;

    let mut sums = String::new();
    for shard in &shards {
        sums.push_str(&format!("{}  {}\n", shard.sha256, shard.file));
    }
    sums.push_str(&format!("{}  index.json\n", sha256_hex(&index_bytes)));
    sums.push_str(&format!("{}  manifest.json\n", sha256_hex(&manifest_bytes)));
    sums.push_str(&format!("{}  stats.json\n", sha256_hex(&stats_bytes)));
    std::fs::write(out.join("SHA256SUMS"), sums)
        .with_context(|| format!("cannot write {}", out.join("SHA256SUMS").display()))?;

    Ok(BuildSummary::from_manifest(
        out,
        &manifest,
        sha256_hex(&manifest_bytes),
        false,
    ))
}

fn dir_has_entries(dir: &Path) -> Result<bool> {
    let mut entries = std::fs::read_dir(dir)
        .with_context(|| format!("cannot read directory {}", dir.display()))?;
    Ok(entries.next().is_some())
}

fn discover_files(root: &Path) -> Result<Vec<(String, PathBuf, String)>> {
    let mut found = Vec::new();
    if root.is_file() {
        if let Some(ext) = supported_extension(root) {
            let name = root
                .file_name()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_default();
            found.push((name, root.to_path_buf(), ext));
        }
        return Ok(found);
    }

    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let mut entries: Vec<_> = std::fs::read_dir(&dir)
            .with_context(|| format!("cannot read directory {}", dir.display()))?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        entries.sort_by_key(|entry| entry.file_name());
        for entry in entries {
            let file_type = entry.file_type()?;
            let path = entry.path();
            if file_type.is_dir() {
                // A git clone lives under the source root; its internals are
                // not corpus documents.
                if entry.file_name() != ".git" {
                    stack.push(path);
                }
            } else if file_type.is_file() {
                if let Some(ext) = supported_extension(&path) {
                    let rel = path
                        .strip_prefix(root)
                        .unwrap_or(&path)
                        .components()
                        .map(|component| component.as_os_str().to_string_lossy().into_owned())
                        .collect::<Vec<_>>()
                        .join("/");
                    found.push((rel, path, ext));
                }
            }
        }
    }
    Ok(found)
}

fn supported_extension(path: &Path) -> Option<String> {
    let ext = path.extension()?.to_string_lossy().to_ascii_lowercase();
    if SUPPORTED_EXTENSIONS.contains(&ext.as_str()) {
        Some(ext)
    } else {
        None
    }
}

fn path_extension(rel_path: &str) -> String {
    Path::new(rel_path)
        .extension()
        .map(|ext| ext.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default()
}

/// Split raw text bytes into bounded documents. Paragraphs (blank lines) are
/// grouped up to [`TEXT_DOCUMENT_MAX_BYTES`]; a single over-long paragraph is
/// cut at a UTF-8 lead byte, never inside a multi-byte sequence. Each returned
/// slice is scanned and tokenised independently, so a drop is local.
fn split_text_documents(bytes: &[u8]) -> Vec<&[u8]> {
    let mut chunks = Vec::new();
    let mut current: Option<(usize, usize)> = None;

    for (start, end) in paragraph_ranges(bytes) {
        if end - start > TEXT_DOCUMENT_MAX_BYTES {
            if let Some((chunk_start, chunk_end)) = current.take() {
                chunks.push(&bytes[chunk_start..chunk_end]);
            }
            chunks.extend(split_long_paragraph(&bytes[start..end]));
            continue;
        }
        match current {
            Some((chunk_start, chunk_end))
                if chunk_end - chunk_start + (end - start) > TEXT_DOCUMENT_MAX_BYTES =>
            {
                chunks.push(&bytes[chunk_start..chunk_end]);
                current = Some((start, end));
            }
            Some((chunk_start, _)) => current = Some((chunk_start, end)),
            None => current = Some((start, end)),
        }
    }
    if let Some((chunk_start, chunk_end)) = current {
        chunks.push(&bytes[chunk_start..chunk_end]);
    }
    chunks
}

/// Byte ranges of each paragraph, including its trailing blank-line separator.
/// Separators are ASCII (LF and CR), so a range never starts inside a
/// multi-byte UTF-8 sequence.
fn paragraph_ranges(bytes: &[u8]) -> Vec<(usize, usize)> {
    let mut ranges = Vec::new();
    let mut start = 0usize;
    let mut index = 0usize;
    while index < bytes.len() {
        let boundary = if bytes[index] == b'\n' {
            if index + 1 < bytes.len() && bytes[index + 1] == b'\n' {
                Some(index + 2)
            } else if index + 2 < bytes.len()
                && bytes[index + 1] == b'\r'
                && bytes[index + 2] == b'\n'
            {
                Some(index + 3)
            } else {
                None
            }
        } else {
            None
        };
        if let Some(end) = boundary {
            ranges.push((start, end));
            start = end;
            index = end;
        } else {
            index += 1;
        }
    }
    if start < bytes.len() {
        ranges.push((start, bytes.len()));
    }
    ranges
}

fn split_long_paragraph(mut paragraph: &[u8]) -> Vec<&[u8]> {
    let mut pieces = Vec::new();
    while paragraph.len() > TEXT_DOCUMENT_MAX_BYTES {
        let mut end = TEXT_DOCUMENT_MAX_BYTES;
        while end > 0 && paragraph[end] & 0xC0 == 0x80 {
            end -= 1;
        }
        if end == 0 {
            // No UTF-8 lead byte in the window: split at the bound anyway; the
            // chunk fails UTF-8 validation and is dropped on its own.
            end = TEXT_DOCUMENT_MAX_BYTES;
        }
        pieces.push(&paragraph[..end]);
        paragraph = &paragraph[end..];
    }
    if !paragraph.is_empty() {
        pieces.push(paragraph);
    }
    pieces
}

/// Extract one document per non-empty JSONL line: its `text` field and the
/// optional `publication_date` metadata.
fn jsonl_documents(bytes: &[u8]) -> std::result::Result<Vec<TextDocument>, &'static str> {
    let text = std::str::from_utf8(bytes).map_err(|_| "invalid_utf8")?;
    let mut documents = Vec::new();
    for line in text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let value: serde_json::Value = serde_json::from_str(line).map_err(|_| "jsonl_invalid")?;
        let field = value
            .get("text")
            .and_then(|field| field.as_str())
            .ok_or("jsonl_missing_text")?;
        documents.push(TextDocument {
            text: field.as_bytes().to_vec(),
            publication_year: value
                .get("publication_date")
                .and_then(|date| date.as_str())
                .and_then(parse_publication_year),
        });
    }
    Ok(documents)
}

fn json_bytes<T: Serialize>(value: &T) -> Result<Vec<u8>> {
    let mut bytes = serde_json::to_vec_pretty(value).context("cannot serialize JSON")?;
    bytes.push(b'\n');
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn artefact() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("artifacts/frs-tokenizer-32k/0.1.0/tokenizer.json")
    }

    fn temp_root(name: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!(
            "ferrisres-corpus-bpe-{name}-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp root");
        path
    }

    fn write_plan(root: &Path, seq_len: usize, tokenizer: serde_json::Value) -> (PathBuf, String) {
        let source_dir = root.join("source");
        fs::create_dir_all(&source_dir).expect("create source dir");
        let source_text = "the quick brown fox jumps over the lazy dog. ".repeat(40);
        fs::write(source_dir.join("document.txt"), &source_text).expect("write source document");
        let plan = serde_json::json!({
            "name": "bpe-tokenizer",
            "version": "0.1.0",
            "seq_len": seq_len,
            "seed": 17,
            "tokenizer": tokenizer,
            "sources": [{
                "id": "fixture",
                "path": source_dir.to_string_lossy(),
                "licence": "MIT OR Apache-2.0",
                "revision": "abc123",
                "weight": 1.0
            }],
            "split": {"val": 0.0, "heldout": 0.0}
        });
        let plan_path = root.join("plan.json");
        fs::write(
            &plan_path,
            serde_json::to_vec_pretty(&plan).expect("plan json"),
        )
        .expect("write plan");
        (plan_path, source_text)
    }

    fn read_manifest(out: &Path) -> Manifest {
        let bytes = fs::read(out.join("manifest.json")).expect("read manifest");
        serde_json::from_slice(&bytes).expect("parse manifest")
    }

    #[test]
    fn corpus_bpe_uses_the_trained_tokenizer() {
        let root = temp_root("trained");
        let tokenizer_path = artefact();
        assert!(tokenizer_path.exists(), "committed 32k artefact is missing");
        let tokenizer_bytes = fs::read(&tokenizer_path).expect("read 32k artefact");
        let expected_sha256 = sha256_hex(&tokenizer_bytes);

        let (plan_path, source_text) = write_plan(
            &root,
            16,
            serde_json::json!({"kind": "bpe", "path": tokenizer_path.to_string_lossy()}),
        );

        let out_one = root.join("out-one");
        let out_two = root.join("out-two");
        let first = build(&plan_path, &out_one, false).expect("bpe build");
        let second = build(&plan_path, &out_two, false).expect("second bpe build");

        let manifest = read_manifest(&out_one);
        assert_eq!(manifest.tokenizer.kind, "bpe");
        assert_eq!(manifest.tokenizer.vocab_size, 32768, "manifest vocab_size");
        assert_eq!(
            manifest.tokenizer.sha256, expected_sha256,
            "manifest tokenizer sha256"
        );

        let shard = manifest
            .shards
            .iter()
            .find(|shard| shard.tokens > 0)
            .expect("a shard with tokens");
        let data = fs::read(out_one.join(&shard.file)).expect("read shard");
        let ids: Vec<u32> = data
            .chunks_exact(2)
            .take(manifest.corpus.seq_len)
            .map(|chunk| u16::from_le_bytes([chunk[0], chunk[1]]) as u32)
            .collect();
        let decoded = HfTokenizer::from_tokenizer_json(&tokenizer_path)
            .expect("reload 32k artefact")
            .decode(&ids);
        assert!(!decoded.is_empty(), "first window must decode to text");
        assert!(
            source_text.starts_with(&decoded),
            "first window {:?} is not the source prefix {:?}",
            decoded,
            &source_text[..decoded.len().min(source_text.len())]
        );

        assert_eq!(
            first.shards, second.shards,
            "two builds must produce identical shards"
        );

        let (byte_plan, _) = write_plan(&root, 16, serde_json::json!({"kind": "byte"}));
        let byte_out = root.join("out-byte");
        build(&byte_plan, &byte_out, false).expect("byte build");
        let byte_manifest = read_manifest(&byte_out);
        assert_eq!(
            byte_manifest.tokenizer.vocab_size, 259,
            "byte tokenizer keeps 259 ids"
        );
        assert_eq!(byte_manifest.tokenizer.kind, "byte");

        let _ = fs::remove_dir_all(&root);
    }

    fn write_custom_plan(root: &Path, seq_len: usize, files: &[(&str, &[u8])]) -> PathBuf {
        let source_dir = root.join("source");
        fs::create_dir_all(&source_dir).expect("create source dir");
        for (name, bytes) in files {
            fs::write(source_dir.join(name), bytes).expect("write source document");
        }
        let plan = serde_json::json!({
            "name": "chunk-granularity",
            "version": "0.1.0",
            "seq_len": seq_len,
            "seed": 17,
            "tokenizer": {"kind": "byte"},
            // These tests are about chunk granularity, not near-dedupe; the
            // repeated filler paragraphs would otherwise collapse to one doc.
            "near_dedupe": {"enabled": false},
            "sources": [{
                "id": "fixture",
                "path": source_dir.to_string_lossy(),
                "licence": "MIT OR Apache-2.0",
                "revision": "abc123",
                "weight": 1.0
            }],
            "split": {"val": 0.0, "heldout": 0.0}
        });
        let plan_path = root.join("plan.json");
        fs::write(
            &plan_path,
            serde_json::to_vec_pretty(&plan).expect("plan json"),
        )
        .expect("write plan");
        plan_path
    }

    fn paragraph(index: usize, filler: &str) -> String {
        format!("paragraph {index}: {} {} {}\n\n", filler, filler, filler)
    }

    #[test]
    fn secret_chunk_drops_only_that_chunk() {
        let root = temp_root("secret-chunk");
        let key = "AKIAIOSFODNN7EXAMPLE";
        let filler = "ordinary clean prose without credentials ".repeat(700);
        let mut body = String::new();
        for index in 0..9 {
            if index == 4 {
                body.push_str("credentials\nAWS_ACCESS_KEY=");
                body.push_str(key);
                body.push('\n');
                body.push_str(&"leak padding ".repeat(2_000));
                body.push_str("\n\n");
            } else {
                body.push_str(&paragraph(index, &filler));
            }
        }
        let plan = write_custom_plan(&root, 64, &[("mixed.txt", body.as_bytes())]);
        let out = root.join("out");
        let summary = build(&plan, &out, false).expect("build");

        assert_eq!(summary.drop_reasons.get("secret"), Some(&1));
        assert!(summary.tokens > 0, "clean chunks must still produce tokens");
        let manifest = read_manifest(&out);
        assert_eq!(manifest.secret_scan.documents_dropped, 1);
        assert!(manifest.secret_scan.findings >= 1);
        assert!(
            manifest.counts.tokens > 0,
            "clean chunks must still produce tokens"
        );
        assert!(
            manifest.counts.documents >= 2,
            "the file must keep several clean documents, got {}",
            manifest.counts.documents
        );
        assert!(manifest.counts.bytes > 0, "clean bytes must be counted");

        for shard in &manifest.shards {
            let bytes = fs::read(out.join(&shard.file)).expect("read shard");
            assert!(
                !bytes
                    .windows(key.len())
                    .any(|window| window == key.as_bytes()),
                "secret bytes must be absent from {}",
                shard.file
            );
        }
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn secret_only_text_yields_no_tokens() {
        let root = temp_root("secret-only");
        let body = "private note\nAWS_ACCESS_KEY=AKIAIOSFODNN7EXAMPLE\n";
        let plan = write_custom_plan(&root, 16, &[("leak.txt", body.as_bytes())]);
        let out = root.join("out");
        let summary = build(&plan, &out, false).expect("build");

        assert_eq!(summary.tokens, 0);
        assert_eq!(summary.documents, 0);
        assert_eq!(summary.drop_reasons.get("secret"), Some(&1));
        let manifest = read_manifest(&out);
        assert_eq!(manifest.counts.documents, 0);
        assert_eq!(manifest.counts.tokens, 0);
        assert_eq!(manifest.secret_scan.documents_dropped, 1);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn invalid_utf8_drops_only_its_chunk() {
        let root = temp_root("invalid-utf8");
        let filler = "valid utf8 prose that can still be trained on ".repeat(700);
        let mut body: Vec<u8> = Vec::new();
        for index in 0..9 {
            if index == 4 {
                body.extend_from_slice(b"broken paragraph: \xff\xfe invalid bytes\n\n");
            } else {
                body.extend_from_slice(paragraph(index, &filler).as_bytes());
            }
        }
        let plan = write_custom_plan(&root, 32, &[("mixed.txt", &body)]);
        let out = root.join("out");
        build(&plan, &out, false).expect("build");
        let manifest = read_manifest(&out);

        assert_eq!(manifest.drop_reasons.get("invalid_utf8"), Some(&1));
        assert!(
            manifest.counts.tokens > 0,
            "valid chunks must survive one invalid chunk"
        );
        assert!(manifest.counts.documents >= 2);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn empty_and_whitespace_chunks_are_counted() {
        let root = temp_root("empty");
        let plan = write_custom_plan(&root, 16, &[("blank.txt", b"\n\n\n\n"), ("empty.txt", b"")]);
        let out = root.join("out");
        build(&plan, &out, false).expect("build");
        let manifest = read_manifest(&out);

        assert!(
            manifest.drop_reasons.get("empty").copied().unwrap_or(0) >= 1,
            "empty chunks must be counted: {:?}",
            manifest.drop_reasons
        );
        assert_eq!(manifest.counts.tokens, 0);
        assert_eq!(manifest.counts.documents, 0);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn jsonl_publication_date_reaches_the_year_filter() {
        let root = temp_root("publication-year");
        let source_dir = root.join("source");
        fs::create_dir_all(&source_dir).expect("create source dir");
        let rows = concat!(
            "{\"text\":\"an old document\",\"publication_date\":\"1800\"}\n",
            "{\"text\":\"a modern document\",\"publication_date\":\"1900-06-01\"}\n",
            "{\"text\":\"an undated document\"}\n",
        );
        fs::write(source_dir.join("rows.jsonl"), rows).expect("write jsonl");
        let plan = serde_json::json!({
            "name": "publication-year",
            "version": "0.1.0",
            "seq_len": 16,
            "seed": 17,
            "tokenizer": {"kind": "byte"},
            "filters": {"min_publication_year": 1850},
            "near_dedupe": {"enabled": false},
            "sources": [{
                "id": "fixture",
                "path": source_dir.to_string_lossy(),
                "licence": "MIT OR Apache-2.0",
                "revision": "abc123",
                "weight": 1.0
            }],
            "split": {"val": 0.0, "heldout": 0.0}
        });
        let plan_path = root.join("plan.json");
        fs::write(
            &plan_path,
            serde_json::to_vec_pretty(&plan).expect("plan json"),
        )
        .expect("write plan");
        let out = root.join("out");
        let summary = build(&plan_path, &out, false).expect("build");

        assert_eq!(
            summary.drop_reasons.get("publication_year"),
            Some(&1),
            "only the dated document below the threshold is dropped"
        );
        let manifest = read_manifest(&out);
        assert_eq!(manifest.counts.documents, 2, "undated document is kept");
        assert_eq!(manifest.filters.min_publication_year, Some(1850));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn near_duplicate_documents_are_counted() {
        let root = temp_root("near-duplicate");
        let source_dir = root.join("source");
        fs::create_dir_all(&source_dir).expect("create source dir");
        let text = (0..200)
            .map(|index| format!("word{index} "))
            .collect::<String>();
        let changed = format!("{text}one different trailing word");
        fs::write(source_dir.join("changed.txt"), &changed).expect("write changed");
        fs::write(source_dir.join("original.txt"), &text).expect("write original");
        let plan = serde_json::json!({
            "name": "near-duplicate",
            "version": "0.1.0",
            "seq_len": 64,
            "seed": 17,
            "tokenizer": {"kind": "byte"},
            "sources": [{
                "id": "fixture",
                "path": source_dir.to_string_lossy(),
                "licence": "MIT OR Apache-2.0",
                "revision": "abc123",
                "weight": 1.0
            }],
            "split": {"val": 0.0, "heldout": 0.0}
        });
        let plan_path = root.join("plan.json");
        fs::write(
            &plan_path,
            serde_json::to_vec_pretty(&plan).expect("plan json"),
        )
        .expect("write plan");
        let out = root.join("out");
        let summary = build(&plan_path, &out, false).expect("build");

        assert_eq!(
            summary.drop_reasons.get("near_duplicate"),
            Some(&1),
            "the later near-copy is dropped: {:?}",
            summary.drop_reasons
        );
        assert_eq!(summary.documents, 1);
        let manifest = read_manifest(&out);
        assert_eq!(
            manifest.filters.near_dedupe,
            Some(NearDedupeRecord {
                shingle_size: 5,
                bands: 16,
                rows: 4,
            })
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn text_chunks_are_bounded_at_utf8_boundaries() {
        // No blank line: one 200 KB paragraph of two-byte characters.
        let text = "é".repeat(100_000);
        let chunks = split_text_documents(text.as_bytes());
        assert!(chunks.len() > 1, "an over-long paragraph must be cut");
        for chunk in &chunks {
            assert!(chunk.len() <= TEXT_DOCUMENT_MAX_BYTES);
            std::str::from_utf8(chunk).expect("chunk boundary is a UTF-8 boundary");
        }
        assert_eq!(
            chunks.iter().map(|chunk| chunk.len()).sum::<usize>(),
            text.len()
        );
    }
}
