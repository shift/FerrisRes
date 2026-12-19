//! `ferrisres tokenizer train`: deterministic BPE training over a sorted corpus.
//!
//! The build order is fixed so two runs on the same inputs produce the same
//! `tokenizer.json`:
//!
//! 1. collect the corpus files, skip non-files, sort by relative path;
//! 2. hash every file with SHA-256 and record it in `sample-manifest.jsonl`;
//! 3. feed the files to the BPE trainer in that order;
//! 4. write the artefacts and the hashes of the artefacts.
//!
//! The tokenizer uses byte-level pre-tokenisation with no normaliser and a
//! byte-level decoder. That makes every byte representable, so there is no
//! unknown token, and indentation, tabs, trailing spaces and `\n` survive a
//! round trip exactly.
//!
//! `--pre-tokenizer code` swaps the GPT-2 byte-level regex for a
//! Llama-3/StarCoder-style `Split` regex (followed by the same byte mapping),
//! `--digits-split` splits numbers into single digits, and `--indent-tokens`
//! registers multi-space indentation as added tokens. The defaults keep the
//! historical byte-level behaviour.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use clap::ValueEnum;
use serde::Serialize;
use tokenizers::decoders::DecoderWrapper;
use tokenizers::models::bpe::{BpeTrainerBuilder, BPE};
use tokenizers::normalizers::NormalizerWrapper;
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::pre_tokenizers::sequence::Sequence;
use tokenizers::pre_tokenizers::split::{Split, SplitPattern};
use tokenizers::pre_tokenizers::PreTokenizerWrapper;
use tokenizers::processors::PostProcessorWrapper;
use tokenizers::{AddedToken, SplitDelimiterBehavior, TokenizerImpl};

use super::{sha256_hex, SPECIAL_TOKENS};

/// Multi-space indentation tokens registered by `--indent-tokens`.
///
/// They are ordinary (non-special) added tokens: 2, 4, 8 and 12 spaces, so a
/// 2-space indent is one token per level up to six levels and longer runs are
/// matched longest-first by the added-token trie.
pub const INDENT_TOKENS: [&str; 4] = ["  ", "    ", "        ", "            "];

/// Pre-tokenization strategy for `tokenizer train`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, ValueEnum)]
pub enum PreTokenizerKind {
    /// GPT-2 byte-level regex. The default, unchanged from previous versions.
    #[default]
    ByteLevel,
    /// Llama-3/StarCoder-style code-aware regex followed by byte-level mapping.
    Code,
}

/// Directories that are never part of a source corpus.
const SKIP_DIRS: [&str; 6] = [
    ".git",
    "target",
    "node_modules",
    ".direnv",
    "result",
    "vendor",
];

/// One input file, as recorded in the sample manifest.
#[derive(Debug, Clone)]
pub struct CorpusFile {
    /// Absolute path used for reading.
    pub absolute: PathBuf,
    /// Path relative to the corpus root, with `/` separators.
    pub relative: String,
    pub sha256: String,
    pub bytes: u64,
}

/// Training options.
#[derive(Debug, Clone)]
pub struct TrainConfig {
    /// A directory or a single file.
    pub corpus: PathBuf,
    /// Requested vocabulary size, including the byte alphabet and specials.
    pub vocab_size: usize,
    pub out_dir: PathBuf,
    /// Licence label applied to files with no matching entry in `licence_map`.
    pub default_licence: String,
    /// Path-prefix -> licence. The longest matching prefix wins.
    pub licence_map: BTreeMap<String, String>,
    /// Pre-tokenization strategy. `ByteLevel` keeps the historical behaviour.
    pub pre_tokenizer: PreTokenizerKind,
    /// With `Code`, split numbers into single digits instead of groups of 1-3.
    pub digits_split: bool,
    /// Register `INDENT_TOKENS` as non-special added tokens.
    pub indent_tokens: bool,
}

impl TrainConfig {
    pub fn new(corpus: impl Into<PathBuf>, vocab_size: usize, out_dir: impl Into<PathBuf>) -> Self {
        Self {
            corpus: corpus.into(),
            vocab_size,
            out_dir: out_dir.into(),
            default_licence: "unspecified".to_string(),
            licence_map: BTreeMap::new(),
            pre_tokenizer: PreTokenizerKind::ByteLevel,
            digits_split: false,
            indent_tokens: false,
        }
    }

    fn licence_for(&self, relative: &str) -> &str {
        self.licence_map
            .iter()
            .filter(|(prefix, _)| relative.starts_with(prefix.as_str()))
            .max_by_key(|(prefix, _)| prefix.len())
            .map(|(_, licence)| licence.as_str())
            .unwrap_or(self.default_licence.as_str())
    }
}

/// What training produced.
#[derive(Debug, Clone, Serialize)]
pub struct TrainReport {
    pub vocab_size: usize,
    pub tokenizer_sha256: String,
    pub files: usize,
    pub skipped_non_utf8: usize,
    pub out_dir: PathBuf,
}

/// One manifest line. Field order is fixed, so the file is reproducible.
#[derive(Debug, Serialize)]
struct ManifestLine<'a> {
    path: &'a str,
    sha256: &'a str,
    bytes: u64,
    licence: &'a str,
}

/// The code-aware pre-tokenizer regex, in the Llama-3/StarCoder style.
///
/// Alternatives, in order: contractions; letters with an optional leading
/// non-letter; numbers (up to three digits, or one digit with `digits_split`);
/// punctuation clusters with an optional leading space and trailing newlines;
/// newline-terminated whitespace; trailing whitespace; any other whitespace.
fn code_pretokenizer_pattern(digits_split: bool) -> String {
    let number = if digits_split {
        r"\p{N}"
    } else {
        r"\p{N}{1,3}"
    };
    [
        r"'(?i:[sdmt]|ll|ve|re)",
        r"[^\r\n\p{L}\p{N}]?+\p{L}+",
        number,
        r" ?[^\s\p{L}\p{N}]++[\r\n]*",
        r"\s*[\r\n]",
        r"\s+(?!\S)",
        r"\s+",
    ]
    .join("|")
}

/// Build the pre-tokenizer selected by `kind`.
///
/// The code variant is a `Split` on the code regex followed by `ByteLevel`
/// with `use_regex = false`: the regex decides the word boundaries, then the
/// byte-to-unicode mapping is applied exactly as in the default mode, so the
/// byte-level decoder still round-trips every input.
fn build_pre_tokenizer(kind: PreTokenizerKind, digits_split: bool) -> Result<PreTokenizerWrapper> {
    match kind {
        PreTokenizerKind::ByteLevel => Ok(PreTokenizerWrapper::ByteLevel(ByteLevel::new(
            false, false, true,
        ))),
        PreTokenizerKind::Code => {
            let split = Split::new(
                SplitPattern::Regex(code_pretokenizer_pattern(digits_split)),
                SplitDelimiterBehavior::Isolated,
                false,
            )
            .map_err(|e| anyhow::anyhow!("invalid code pre-tokenizer regex: {e}"))?;
            Ok(PreTokenizerWrapper::Sequence(Sequence::new(vec![
                PreTokenizerWrapper::Split(split),
                PreTokenizerWrapper::ByteLevel(ByteLevel::new(false, false, false)),
            ])))
        }
    }
}

/// Train a tokenizer and write the artefacts into `config.out_dir`.
pub fn train(config: &TrainConfig) -> Result<TrainReport> {
    // 256 byte tokens plus the fixed special block must fit in the vocabulary.
    let minimum = 256 + SPECIAL_TOKENS.len();
    if config.vocab_size < minimum {
        anyhow::bail!(
            "--vocab {} is too small: byte-level BPE needs at least {} (256 bytes + {} specials)",
            config.vocab_size,
            minimum,
            SPECIAL_TOKENS.len()
        );
    }

    let files = collect_corpus_files(&config.corpus)?;
    if files.is_empty() {
        anyhow::bail!(
            "corpus {} contains no readable files",
            config.corpus.display()
        );
    }

    let mut texts: Vec<String> = Vec::with_capacity(files.len());
    let mut used: Vec<&CorpusFile> = Vec::with_capacity(files.len());
    let mut skipped_non_utf8 = 0usize;
    for file in &files {
        let bytes = std::fs::read(&file.absolute)
            .with_context(|| format!("read corpus file {}", file.absolute.display()))?;
        match String::from_utf8(bytes) {
            Ok(text) => {
                used.push(file);
                texts.push(text);
            }
            Err(_) => skipped_non_utf8 += 1,
        }
    }
    if texts.is_empty() {
        anyhow::bail!(
            "corpus {} has no UTF-8 text ({} non-UTF-8 file(s) skipped)",
            config.corpus.display(),
            skipped_non_utf8
        );
    }

    let specials: Vec<AddedToken> = SPECIAL_TOKENS
        .iter()
        .map(|token| AddedToken::from(*token, true))
        .collect();
    let mut trainer = BpeTrainerBuilder::new()
        .show_progress(false)
        .min_frequency(2)
        .vocab_size(config.vocab_size)
        // Seed all 256 byte-level characters. Without this the alphabet is only
        // the bytes the sample happened to contain, so an unseen byte would
        // encode as an unknown token and the round trip would fail.
        .initial_alphabet(ByteLevel::alphabet().into_iter().collect())
        .special_tokens(specials)
        .build();

    let mut tokenizer: TokenizerImpl<
        BPE,
        NormalizerWrapper,
        PreTokenizerWrapper,
        PostProcessorWrapper,
        DecoderWrapper,
    > = TokenizerImpl::new(BPE::default());
    // The byte-level decoder is always kept, even in code mode: the code
    // pre-tokenizer still ends with the byte-to-unicode mapping, so
    // encode/decode stays lossless.
    tokenizer
        .with_pre_tokenizer(Some(build_pre_tokenizer(
            config.pre_tokenizer,
            config.digits_split,
        )?))
        .with_decoder(Some(ByteLevel::new(false, false, true)));
    // Deliberately no normaliser and no post-processor: no NFC, no lowercase.
    tokenizer
        .train(&mut trainer, texts.iter().map(String::as_str))
        .map_err(|e| anyhow::anyhow!("BPE training failed: {e}"))?;

    for token in SPECIAL_TOKENS {
        if tokenizer.token_to_id(token).is_none() {
            anyhow::bail!("trained tokenizer is missing special token {token}");
        }
    }

    // Indentation tokens are registered once the BPE model exists: added-token
    // ids are assigned from the current model size, so registering them on an
    // empty model would hand them ids 0..3 and shadow the byte alphabet during
    // decode. Added tokens are matched before pre-tokenization, so BPE never
    // splits an indentation run that matches one of them.
    if config.indent_tokens {
        let tokens: Vec<AddedToken> = INDENT_TOKENS
            .iter()
            .map(|token| AddedToken::from(*token, false))
            .collect();
        tokenizer.add_tokens(&tokens);
        for token in INDENT_TOKENS {
            if tokenizer.token_to_id(token).is_none() {
                anyhow::bail!("tokenizer is missing indent token {token:?}");
            }
        }
    }

    std::fs::create_dir_all(&config.out_dir)
        .with_context(|| format!("create output dir {}", config.out_dir.display()))?;

    let tokenizer_path = config.out_dir.join("tokenizer.json");
    tokenizer
        .save(&tokenizer_path, false)
        .map_err(|e| anyhow::anyhow!("write {}: {e}", tokenizer_path.display()))?;

    let mut special_map = serde_json::Map::new();
    for token in SPECIAL_TOKENS {
        let id = tokenizer
            .token_to_id(token)
            .ok_or_else(|| anyhow::anyhow!("special token {token} has no id"))?;
        special_map.insert(token.to_string(), serde_json::json!(id));
    }
    let specials_path = config.out_dir.join("special_tokens.json");
    std::fs::write(
        &specials_path,
        serde_json::to_vec_pretty(&serde_json::Value::Object(special_map))?,
    )
    .with_context(|| format!("write {}", specials_path.display()))?;

    let manifest_path = config.out_dir.join("sample-manifest.jsonl");
    let mut manifest = String::new();
    for file in &used {
        let licence = config.licence_for(&file.relative);
        let line = ManifestLine {
            path: &file.relative,
            sha256: &file.sha256,
            bytes: file.bytes,
            licence,
        };
        manifest.push_str(&serde_json::to_string(&line)?);
        manifest.push('\n');
    }
    std::fs::write(&manifest_path, manifest.as_bytes())
        .with_context(|| format!("write {}", manifest_path.display()))?;

    let tokenizer_bytes = std::fs::read(&tokenizer_path)?;
    let tokenizer_sha256 = sha256_hex(&tokenizer_bytes);

    let mut sums = String::new();
    for name in [
        "sample-manifest.jsonl",
        "special_tokens.json",
        "tokenizer.json",
    ] {
        let bytes = std::fs::read(config.out_dir.join(name))?;
        sums.push_str(&format!("{}  {}\n", sha256_hex(&bytes), name));
    }
    let sums_path = config.out_dir.join("SHA256SUMS");
    std::fs::write(&sums_path, sums.as_bytes())
        .with_context(|| format!("write {}", sums_path.display()))?;

    Ok(TrainReport {
        vocab_size: tokenizer.get_vocab_size(true),
        tokenizer_sha256,
        files: used.len(),
        skipped_non_utf8,
        out_dir: config.out_dir.clone(),
    })
}

/// Collect the corpus files in a stable order.
///
/// A single file is returned as-is. A directory is walked recursively; hidden
/// entries and the directories in `SKIP_DIRS` are skipped. The result is sorted
/// by relative path, so the training order does not depend on readdir order.
pub fn collect_corpus_files(corpus: &Path) -> Result<Vec<CorpusFile>> {
    let mut found: Vec<(PathBuf, String)> = Vec::new();
    if corpus.is_file() {
        let name = corpus
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| corpus.display().to_string());
        found.push((corpus.to_path_buf(), name));
    } else if corpus.is_dir() {
        walk(corpus, corpus, &mut found)?;
    } else {
        anyhow::bail!("corpus {} does not exist", corpus.display());
    }

    found.sort_by(|a, b| a.1.cmp(&b.1));

    let mut files = Vec::with_capacity(found.len());
    for (absolute, relative) in found {
        let bytes = std::fs::read(&absolute)
            .with_context(|| format!("read corpus file {}", absolute.display()))?;
        files.push(CorpusFile {
            absolute,
            relative,
            sha256: sha256_hex(&bytes),
            bytes: bytes.len() as u64,
        });
    }
    Ok(files)
}

fn walk(root: &Path, dir: &Path, out: &mut Vec<(PathBuf, String)>) -> Result<()> {
    let entries =
        std::fs::read_dir(dir).with_context(|| format!("read directory {}", dir.display()))?;
    for entry in entries {
        let entry = entry.with_context(|| format!("read directory entry in {}", dir.display()))?;
        let file_type = entry
            .file_type()
            .with_context(|| format!("file type of {}", entry.path().display()))?;
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if name.starts_with('.') {
            continue;
        }
        let path = entry.path();
        if file_type.is_dir() {
            if SKIP_DIRS.contains(&name.as_ref()) {
                continue;
            }
            walk(root, &path, out)?;
        } else if file_type.is_file() {
            let relative = path
                .strip_prefix(root)
                .unwrap_or(&path)
                .components()
                .map(|c| c.as_os_str().to_string_lossy().into_owned())
                .collect::<Vec<_>>()
                .join("/");
            out.push((path, relative));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokenizers::{OffsetReferential, OffsetType, PreTokenizedString, PreTokenizer};

    /// The fixture vocabulary: small enough to train quickly, large enough for
    /// the byte alphabet (256) plus the special block.
    const TEST_VOCAB: usize = 512;

    const CORPUS: [(&str, &str); 5] = [
        (
            "en/prose.txt",
            "The quick brown fox jumps over the lazy dog. The build is slow \
             because four crates compile twice. A tokenizer maps text to tokens \
             and back again without losing a byte.\n\
             The quick brown fox jumps over the lazy dog again.\n",
        ),
        (
            "de/prose.txt",
            "Die Quelle bleibt unverändert. Groß- und Kleinschreibung ist wichtig, \
             und Umlaute dürfen nicht normalisiert werden: ä ö ü ß.\n\
             Ein Werkzeug liest eine Datei und gibt den Inhalt zurück.\n\
             Die Größe der Datei ändert sich nicht.\n",
        ),
        (
            "rust/lib.rs",
            "use std::collections::HashMap;\n\
             \n\
             /// A cache keyed by name.\n\
             pub struct Cache<'a> {\n\
             \tentries: HashMap<&'a str, Vec<u8>>,\n\
             }\n\
             \n\
             impl<'a> Cache<'a> {\n\
             \tpub fn insert(&mut self, key: &'a str, value: Vec<u8>) -> Option<Vec<u8>> {\n\
             \t\tself.entries.insert(key, value)\n\
             \t}\n\
             \tpub fn get(&self, key: &str) -> Option<&Vec<u8>> {\n\
             \t\tself.entries.get(key)\n\
             \t}\n\
             }\n\
             \n\
             fn main() -> Result<(), Box<dyn std::error::Error>> {\n\
             \tlet mut cache = Cache { entries: HashMap::new() };\n\
             \tcache.insert(\"answer\", b\"forty-two\".to_vec());\n\
             \tmatch cache.get(\"answer\") {\n\
             \t\tSome(v) => println!(\"{v:?}\"),\n\
             \t\tNone => return Ok(()),\n\
             \t}\n\
             \tOk(())\n\
             }\n",
        ),
        (
            "rust/macros.rs",
            "#[derive(Debug, Clone, Default)]\n\
             pub struct Pair<T> {\n\
             \tleft: T,\n\
             \tright: T,\n\
             }\n\
             \n\
             impl<T> Pair<T> {\n\
             \tpub fn map<U>(self, mut f: impl FnMut(T) -> U) -> (U, U) {\n\
             \t\t(f(self.left), f(self.right))\n\
             \t}\n\
             }\n",
        ),
        (
            "json/schema.json",
            "{\n\
             \t\"name\": \"ferrisres\",\n\
             \t\"version\": \"0.1.0\",\n\
             \t\"tools\": [\n\
             \t\t{ \"name\": \"read_file\", \"description\": \"Read a UTF-8 file.\", \"count\": 42 },\n\
             \t\t{ \"name\": \"run_tests\", \"description\": \"Run the test suite.\", \"count\": 7 }\n\
             \t],\n\
             \t\"messages\": [\n\
             \t\t{ \"role\": \"user\", \"content\": \"why is the build slow?\" },\n\
             \t\t{ \"role\": \"assistant\", \"content\": \"Because four crates compile twice.\" }\n\
             \t]\n\
             }\n",
        ),
    ];

    fn temp_root(name: &str) -> PathBuf {
        let root = std::env::temp_dir().join(format!(
            "ferrisres-tokenizer-train-{}-{}",
            std::process::id(),
            name
        ));
        let _ = std::fs::remove_dir_all(&root);
        root
    }

    fn write_corpus(name: &str) -> PathBuf {
        let corpus = temp_root(name).join("corpus");
        for (relative, contents) in CORPUS {
            let path = corpus.join(relative);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, contents).unwrap();
        }
        corpus
    }

    /// Train on the fixture corpus and reload the saved tokenizer.
    fn train_with(
        name: &str,
        pre_tokenizer: PreTokenizerKind,
        digits_split: bool,
        indent_tokens: bool,
    ) -> (tokenizers::Tokenizer, TrainReport) {
        let corpus = write_corpus(name);
        let out = corpus.parent().unwrap().join("out");
        let mut config = TrainConfig::new(&corpus, TEST_VOCAB, &out);
        config.pre_tokenizer = pre_tokenizer;
        config.digits_split = digits_split;
        config.indent_tokens = indent_tokens;
        let report = train(&config).unwrap();
        let tokenizer = tokenizers::Tokenizer::from_file(out.join("tokenizer.json")).unwrap();
        (tokenizer, report)
    }

    /// The raw pre-token splits, before BPE. ASCII input stays readable.
    fn pretok_splits(kind: PreTokenizerKind, digits_split: bool, text: &str) -> Vec<String> {
        let mut pretokenized = PreTokenizedString::from(text);
        let pretok = build_pre_tokenizer(kind, digits_split).unwrap();
        pretok.pre_tokenize(&mut pretokenized).unwrap();
        pretokenized
            .get_splits(OffsetReferential::Original, OffsetType::Byte)
            .into_iter()
            .map(|(segment, _, _)| segment.to_owned())
            .collect()
    }

    fn assert_round_trip(tokenizer: &tokenizers::Tokenizer, cases: &[&str]) {
        for text in cases {
            let encoding = tokenizer.encode(*text, false).unwrap();
            let decoded = tokenizer.decode(encoding.get_ids(), false).unwrap();
            assert_eq!(decoded, *text, "round trip failed for {text:?}");
        }
    }

    #[test]
    fn code_pre_tokenizer_round_trips_rust_json_and_german() {
        let (tokenizer, _) = train_with("code-round-trip", PreTokenizerKind::Code, false, false);
        assert_round_trip(
            &tokenizer,
            &[
                "fn main() -> Result<()> { Ok(()) }\n",
                "use std::collections::HashMap;\n",
                "impl<'a> Parser<'a> { fn next(&mut self) -> Option<&'a str> { None } }\n",
                "match value { Some(v) => v, None => return, }\n",
                "#[derive(Debug, Clone)]\npub struct Foo { field: usize }\n",
                "let mut xs = vec![1, 2, 3];\n",
                "{\"a\": [1, 2], \"b\": {\"c\": true}}\n",
                "Die Größe ändert sich: äöüß – „Zitat“.\n",
                "  indented\n        deeply indented\n",
                "\t\ttab indented\n",
                "trailing spaces stay   ",
                "mixed\r\nline endings\r\n",
            ],
        );
    }

    #[test]
    fn code_pre_tokenizer_splits_operators_and_json() {
        let text = "std::mem->42=>#[inline]&mut x'a{\"a\":[1,2]}";
        let splits = pretok_splits(PreTokenizerKind::Code, false, text);
        // The byte-level mapping turns a space into 'Ġ' (U+0120).
        assert_eq!(
            splits.concat(),
            text.replace(' ', "\u{0120}"),
            "splits must cover the input"
        );
        for expected in [
            "::", "->", "=>#[", "]&", "mut", "Ġx", "'a", "{\"", "\":[", "]}",
        ] {
            assert!(
                splits.iter().any(|split| split == expected),
                "expected a {expected:?} split in {splits:?}"
            );
        }
    }

    #[test]
    fn digits_split_is_off_by_default_and_single_digits_when_enabled() {
        assert_eq!(
            pretok_splits(PreTokenizerKind::Code, false, "12345"),
            ["123", "45"]
        );
        assert_eq!(
            pretok_splits(PreTokenizerKind::Code, true, "12345"),
            ["1", "2", "3", "4", "5"]
        );

        // The flag only applies to the code pre-tokenizer: byte-level keeps
        // its GPT-2 number run.
        assert_eq!(
            pretok_splits(PreTokenizerKind::ByteLevel, true, "12345"),
            ["12345"]
        );
        let (code, _) = train_with("digits-code", PreTokenizerKind::Code, true, false);
        assert_round_trip(&code, &["{\"n\": 12345, \"x\": -7.5e10}"]);
    }

    #[test]
    fn indent_tokens_are_added_only_when_requested() {
        let (with, report_with) = train_with("indent-on", PreTokenizerKind::Code, false, true);
        let (without, report_without) =
            train_with("indent-off", PreTokenizerKind::Code, false, false);
        assert!(report_without.vocab_size >= 256 + SPECIAL_TOKENS.len());

        let added = with.get_added_tokens_decoder();
        for token in INDENT_TOKENS {
            let id = with
                .token_to_id(token)
                .unwrap_or_else(|| panic!("missing indent token {token:?}"));
            let added_token = added
                .get(&id)
                .unwrap_or_else(|| panic!("{token:?} must be an added token"));
            assert!(
                !added_token.special,
                "indent token {token:?} must not be special"
            );
        }
        assert!(
            report_with.vocab_size <= TEST_VOCAB + INDENT_TOKENS.len(),
            "indent tokens are added on top of the trained vocabulary, got {}",
            report_with.vocab_size
        );

        let added = without.get_added_tokens_decoder();
        for token in INDENT_TOKENS {
            assert!(
                !added.values().any(|added| added.content == token),
                "indent token {token:?} must be absent by default"
            );
        }
    }

    #[test]
    fn default_training_is_deterministic() {
        let corpus = write_corpus("determinism");
        let root = corpus.parent().unwrap();
        let first = train(&TrainConfig::new(&corpus, TEST_VOCAB, root.join("a"))).unwrap();
        let second = train(&TrainConfig::new(&corpus, TEST_VOCAB, root.join("b"))).unwrap();
        assert_eq!(
            first.tokenizer_sha256, second.tokenizer_sha256,
            "default training must be deterministic"
        );
    }
}
