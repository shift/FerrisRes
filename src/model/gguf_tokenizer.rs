//! GGUF tokenizer for GPT-2-style BPE vocabularies.
//!
//! The reference is llama.cpp b13016's `llama-vocab.cpp`. In particular this
//! implements the `qwen4` pre-tokenizer (`LLAMA_VOCAB_PRE_TYPE_QWEN35`):
//!
//! ```text
//! (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])
//! |[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
//! |\p{N}
//! | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
//! |\s*[\r\n]+
//! |\s+(?!\S)
//! |\s+
//! ```
//!
//! with `ignore_merges = true` and `clean_spaces = false`. Whitespace is kept
//! verbatim; `clean_spaces = false` means no Llama-style space cleanup is
//! applied during decoding. Byte-level BPE uses the GPT-2 byte alphabet.
//!
//! The module reads the tokenizer directly from a GGUF file, so a GGUF
//! artefact can be tokenised without a sibling `tokenizer.json`. A converter
//! to HuggingFace `tokenizer.json` is provided as well because other parts of
//! FerrisRes still accept that format.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};
use regex::Regex;
use serde_json::{json, Map, Value};

use crate::model::gguf::{load_gguf, GgufFile, GgufValue};

/// The QWEN35 pre-tokenizer regex used by `tokenizer.ggml.pre = "qwen4"`.
///
/// This is the exact llama.cpp expression (the one in its `tokenizer.json`).
/// It is emitted in the converted tokenizer.json, where the `tokenizers` crate
/// uses Oniguruma and supports the lookahead.
pub const QWEN4_PRE_TOKENIZER_REGEX: &str = concat!(
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])",
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+",
    r"|\p{N}",
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*",
    r"|\s*[\r\n]+",
    r"|\s+(?!\S)",
    r"|\s+",
);

/// The MiniCPM5 pre-tokenizer regex, matching llama.cpp's
/// `LLAMA_VOCAB_PRE_TYPE_MINICPM5` (two sequential expressions collapsed into
/// one union; the `\p{N}{1,3}` alternative comes first so digit runs split
/// into groups of at most three, as the reference does).
pub const MINICPM5_PRE_TOKENIZER_REGEX_RUST: &str = concat!(
    r"\p{N}{1,3}",
    r"|(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])",
    r"|[^\r\n\p{L}\p{N}]?[\p{L}]+",
    r"|\p{N}+",
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*",
    r"|\s*[\r\n]+",
    r"|\s+",
);

/// The same regex without the negative lookahead, for Rust's `regex` crate.
///
/// Encoding adds the `\s+(?!\S)` split in `pre_tokenize` instead, re-running
/// the union after the split so the last space can prefix the next word.
pub const QWEN4_PRE_TOKENIZER_REGEX_RUST: &str = concat!(
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])",
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+",
    r"|\p{N}",
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*",
    r"|\s*[\r\n]+",
    r"|\s+",
);

/// The exact Tekken-num3 pre-tokenizer regex from llama.cpp's
/// `LLAMA_VOCAB_PRE_TYPE_TEKKEN_NUM3`, including the lookahead that splits
/// digit runs into right-aligned groups of three. Emitted in tokenizer.json.
pub const TEKKEN_NUM3_PRE_TOKENIZER_REGEX: &str = concat!(
    r"[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))*((?=[\p{L}\p{M}])([^A-Z]))+",
    r"|[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))+((?=[\p{L}\p{M}])([^A-Z]))*",
    r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))",
    r"|\p{N}{1,2}",
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*",
    r"|\s*[\r\n]+",
    r"|\s+(?!\S)",
    r"|\s+",
);

/// The same Tekken-num3 regex adapted for Rust's `regex` crate.
///
/// Rust's regex has no lookahead, so the letter/mark lookaheads are folded
/// into character-class intersections and the right-aligned digit grouping is
/// applied in `pre_tokenize` after matching a whole `\p{N}+` run. The
/// `\s+(?!\S)` alternative is likewise handled in `pre_tokenize`.
pub const TEKKEN_NUM3_PRE_TOKENIZER_REGEX_RUST: &str = concat!(
    r"[^\r\n\p{L}\p{N}]?(?:[\p{L}\p{M}&&[^a-z]])*(?:[\p{L}\p{M}&&[^A-Z]])+",
    r"|[^\r\n\p{L}\p{N}]?(?:[\p{L}\p{M}&&[^a-z]])+(?:[\p{L}\p{M}&&[^A-Z]])*",
    r"|\p{N}+",
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*",
    r"|\s*[\r\n]+",
    r"|\s+",
);

/// The GPT-2-style pre-tokenizer regex used by
/// `tokenizer.ggml.pre = "llama-bpe"` (llama.cpp's
/// `LLAMA_VOCAB_PRE_TYPE_LLAMA_BPE`, the classic GPT-2 expression).
///
/// The case-insensitive contraction group is expanded explicitly because
/// Rust's `regex` crate does not support the `(?i)` inline flag here; the
/// `\s+(?!\S)` lookahead is handled in `pre_tokenize` as for the other
/// pre-tokenizers.
pub const LLAMA_BPE_PRE_TOKENIZER_REGEX_RUST: &str = concat!(
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])",
    r"|[^\r\n\p{L}\p{N}]?[\p{L}]+",
    r"|\p{N}{1,3}",
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*",
    r"|\s*[\r\n]+",
    r"|\s+",
);

/// GGUF token types (`llama_token_type`).
pub const TOKEN_TYPE_NORMAL: u32 = 1;
pub const TOKEN_TYPE_UNKNOWN: u32 = 2;
pub const TOKEN_TYPE_CONTROL: u32 = 3;
pub const TOKEN_TYPE_USER_DEFINED: u32 = 4;
pub const TOKEN_TYPE_UNUSED: u32 = 5;
pub const TOKEN_TYPE_BYTE: u32 = 6;

/// A tokenizer loaded from GGUF metadata.
#[derive(Debug, Clone)]
pub struct GgufTokenizer {
    /// `tokenizer.ggml.model`, normally `gpt2`.
    pub model: String,
    /// `tokenizer.ggml.pre`, e.g. `qwen4`.
    pub pre: String,
    /// Token surface forms in id order. Normal BPE tokens are byte-encoded.
    pub tokens: Vec<String>,
    /// `tokenizer.ggml.token_type` in id order.
    pub token_types: Vec<u32>,
    /// `tokenizer.ggml.bos_token_id`, when present.
    pub bos_id: Option<u32>,
    /// `tokenizer.ggml.eos_token_id`, when present.
    pub eos_id: Option<u32>,
    /// `tokenizer.ggml.unknown_token_id`, when present.
    pub unknown_id: Option<u32>,
    /// `tokenizer.ggml.padding_token_id`, when present.
    pub padding_id: Option<u32>,
    /// `tokenizer.ggml.add_bos_token`, default false.
    pub add_bos_token: bool,
    /// `tokenizer.ggml.add_space_prefix` / legacy `tokenizer.ggml.add_prefix`.
    ///
    /// llama.cpp only uses this for BPE decoding (remove one leading space),
    /// not for prepending a space before encoding. We mirror that.
    pub add_space_prefix: bool,
    /// `tokenizer.ggml.clean_spaces`, default false for `qwen4`.
    pub clean_spaces: bool,
    /// `ignore_merges` is true for `qwen4`: a whole pre-token that is already
    /// in the vocabulary bypasses the merge loop.
    pub ignore_merges: bool,
    /// `tokenizer.chat_template`, when present.
    pub chat_template: Option<String>,

    token_to_id: HashMap<String, u32>,
    /// Interned strings used during BPE. Ids below `tokens.len()` are token ids.
    intern: HashMap<String, u32>,
    intern_texts: Vec<String>,
    /// Merge rank keyed by interned left/right symbols.
    merge_ranks: HashMap<(u32, u32), u32>,
    byte_encoder: [char; 256],
    byte_decoder: HashMap<char, u8>,
    pre_regex: Regex,
    /// Control/user-defined/unknown tokens, longest surface form first.
    specials: Vec<(String, u32)>,
}

impl GgufTokenizer {
    /// Load a tokenizer from a GGUF file path.
    pub fn from_path(path: &Path) -> Result<Self> {
        let gguf = load_gguf(path)
            .with_context(|| format!("read GGUF tokenizer metadata from {}", path.display()))?;
        Self::from_gguf(&gguf)
    }

    /// Load a tokenizer from already-parsed GGUF metadata.
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let model = metadata_string(gguf, "tokenizer.ggml.model")
            .ok_or_else(|| anyhow!("GGUF has no tokenizer.ggml.model"))?
            .to_string();
        if model != "gpt2" {
            bail!(
                "unsupported GGUF tokenizer model '{}' (only gpt2 byte-level BPE is implemented)",
                model
            );
        }
        let pre = metadata_string(gguf, "tokenizer.ggml.pre")
            .unwrap_or("default")
            .to_string();
        if pre != "qwen4"
            && pre != "qwen35"
            && pre != "minicpm5"
            && pre != "llama-bpe"
            && pre != "tekken-num3"
            && pre != "default"
        {
            bail!(
                "unsupported GGUF pre-tokenizer '{}' (implemented: qwen4, qwen35, minicpm5, llama-bpe, tekken-num3, default)",
                pre
            );
        }

        let tokens = metadata_string_array(gguf, "tokenizer.ggml.tokens")?;
        if tokens.is_empty() {
            bail!("GGUF tokenizer vocabulary is empty");
        }
        let token_types = match gguf.metadata.get("tokenizer.ggml.token_type") {
            Some(value) => int_array(value, "tokenizer.ggml.token_type")?,
            None => vec![TOKEN_TYPE_NORMAL; tokens.len()],
        };
        if token_types.len() != tokens.len() {
            bail!(
                "tokenizer.ggml.token_type has {} entries for {} tokens",
                token_types.len(),
                tokens.len()
            );
        }

        let mut token_to_id = HashMap::with_capacity(tokens.len());
        for (id, token) in tokens.iter().enumerate() {
            token_to_id.entry(token.clone()).or_insert(id as u32);
        }

        let mut byte_encoder = ['\0'; 256];
        let mut byte_decoder = HashMap::with_capacity(256);
        for (byte, ch) in bytes_to_unicode() {
            byte_encoder[byte as usize] = ch;
            byte_decoder.insert(ch, byte);
        }

        // Intern every token, then every merge operand and result. Merge
        // operands are usually tokens too, but the format does not require it.
        let mut intern = HashMap::with_capacity(tokens.len() * 2);
        let mut intern_texts: Vec<String> = Vec::with_capacity(tokens.len() * 2);
        for (id, token) in tokens.iter().enumerate() {
            intern.insert(token.clone(), id as u32);
            intern_texts.push(token.clone());
        }
        let merge_strings = metadata_string_array(gguf, "tokenizer.ggml.merges")?;
        let mut merge_ranks = HashMap::with_capacity(merge_strings.len());
        for (rank, merge) in merge_strings.iter().enumerate() {
            let (left, right) = split_merge(merge)
                .ok_or_else(|| anyhow!("malformed GGUF merge at rank {rank}: {merge:?}"))?;
            let left = intern_string(&mut intern, &mut intern_texts, left);
            let right = intern_string(&mut intern, &mut intern_texts, right);
            merge_ranks.insert((left, right), rank as u32);
            // Also intern the result so merging is allocation-free at encode
            // time. This is normally already a vocabulary token.
            let result = format!(
                "{}{}",
                intern_texts[left as usize], intern_texts[right as usize]
            );
            intern_string(&mut intern, &mut intern_texts, &result);
        }

        let ignore_merges = pre == "qwen4" || pre == "minicpm5" || pre == "tekken-num3";
        let clean_spaces = match gguf.metadata.get("tokenizer.ggml.clean_spaces") {
            Some(GgufValue::Bool(v)) => *v,
            _ => false,
        };
        let add_space_prefix = bool_metadata(gguf, "tokenizer.ggml.add_space_prefix")
            .or_else(|| bool_metadata(gguf, "tokenizer.ggml.add_prefix"))
            .unwrap_or(false);
        let add_bos_token = bool_metadata(gguf, "tokenizer.ggml.add_bos_token").unwrap_or(false);

        let mut specials = Vec::new();
        for (id, token) in tokens.iter().enumerate() {
            let ty = token_types[id];
            if matches!(
                ty,
                TOKEN_TYPE_CONTROL | TOKEN_TYPE_USER_DEFINED | TOKEN_TYPE_UNKNOWN
            ) {
                specials.push((token.clone(), id as u32));
            }
        }
        // Longest first, matching llama.cpp's cache_special_tokens ordering.
        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then(a.1.cmp(&b.1)));

        let pre_regex = if pre == "minicpm5" {
            Regex::new(MINICPM5_PRE_TOKENIZER_REGEX_RUST)
                .expect("the built-in MiniCPM5 pre-tokenizer regex is valid")
        } else if pre == "llama-bpe" {
            Regex::new(LLAMA_BPE_PRE_TOKENIZER_REGEX_RUST)
                .expect("the built-in llama-bpe pre-tokenizer regex is valid")
        } else if pre == "tekken-num3" {
            Regex::new(TEKKEN_NUM3_PRE_TOKENIZER_REGEX_RUST)
                .expect("the built-in Tekken-num3 pre-tokenizer regex is valid")
        } else {
            Regex::new(QWEN4_PRE_TOKENIZER_REGEX_RUST)
                .expect("the built-in Qwen4 pre-tokenizer regex is valid")
        };

        Ok(Self {
            model,
            pre,
            tokens,
            token_types,
            bos_id: optional_id(gguf, "tokenizer.ggml.bos_token_id"),
            eos_id: optional_id(gguf, "tokenizer.ggml.eos_token_id"),
            unknown_id: optional_id(gguf, "tokenizer.ggml.unknown_token_id"),
            padding_id: optional_id(gguf, "tokenizer.ggml.padding_token_id"),
            add_bos_token,
            add_space_prefix,
            clean_spaces,
            ignore_merges,
            chat_template: metadata_string(gguf, "tokenizer.chat_template").map(str::to_string),
            token_to_id,
            intern,
            intern_texts,
            merge_ranks,
            byte_encoder,
            byte_decoder,
            pre_regex,
            specials,
        })
    }

    /// Encode text, adding BOS when the model metadata requests it.
    ///
    /// Special/control tokens in `text` are parsed as single tokens. This is
    /// the normal prompt/training entry point.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.encode_with(text, self.add_bos_token, true)
    }

    /// Encode text without BOS and without parsing special tokens. This is
    /// the byte-level BPE result for the literal input.
    pub fn encode_raw(&self, text: &str) -> Vec<u32> {
        self.encode_with(text, false, false)
    }

    /// Encode text with explicit controls.
    pub fn encode_with(&self, text: &str, add_bos: bool, parse_special: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if add_bos {
            if let Some(bos) = self.bos_id {
                out.push(bos);
            }
        }
        if text.is_empty() {
            return out;
        }

        if !parse_special || self.specials.is_empty() {
            self.encode_plain(text, &mut out);
            return out;
        }

        let mut pos = 0usize;
        while pos < text.len() {
            let mut matched = None;
            for (surface, id) in &self.specials {
                if text[pos..].starts_with(surface) {
                    matched = Some((surface.len(), *id));
                    break;
                }
            }
            if let Some((len, id)) = matched {
                out.push(id);
                pos += len;
                continue;
            }

            // No special at this byte: find the next special, then pre-tokenize
            // the raw span in one piece.
            let next = self
                .specials
                .iter()
                .filter_map(|(surface, _)| text[pos..].find(surface).map(|i| pos + i))
                .min()
                .unwrap_or(text.len());
            if next == pos {
                // Unreachable: a match would have been found above.
                pos += text[pos..].chars().next().map(char::len_utf8).unwrap_or(1);
                continue;
            }
            self.encode_plain(&text[pos..next], &mut out);
            pos = next;
        }
        out
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        for piece in self.pre_tokenize(text) {
            self.encode_piece(&piece, out);
        }
    }

    /// Split text with the QWEN35 regex, including the `\s+(?!\S)` behaviour.
    pub fn pre_tokenize(&self, text: &str) -> Vec<String> {
        let mut pieces = Vec::new();
        let mut start = 0usize;
        while start < text.len() {
            let Some(m) = self.pre_regex.find_at(text, start) else {
                // The union covers every codepoint; keep a defensive tail.
                pieces.push(text[start..].to_string());
                break;
            };
            if m.start() > start {
                pieces.push(text[start..m.start()].to_string());
            }
            let piece = m.as_str();
            if self.pre == "tekken-num3"
                && piece.chars().count() > 3
                && piece.chars().all(|ch| ch.is_numeric())
            {
                // Tekken-num3 splits digit runs right-aligned into groups of
                // three (`1234567` -> `1`, `234`, `567`).
                let chars: Vec<char> = piece.chars().collect();
                let first = match chars.len() % 3 {
                    0 => 3,
                    n => n,
                };
                let mut at = 0;
                while at < chars.len() {
                    let end = if at == 0 { first } else { at + 3 };
                    pieces.push(chars[at..end].iter().collect());
                    at = end;
                }
                start = m.end();
                continue;
            }
            let only_spaces = piece.chars().all(char::is_whitespace)
                && !piece.contains('\n')
                && !piece.contains('\r');
            let n_chars = piece.chars().count();
            if only_spaces && n_chars > 1 && m.end() < text.len() {
                // `\s+(?!\S)`: emit all but the last whitespace, then re-run the
                // full regex at that last whitespace. Re-running matters: the
                // next match may consume it as the optional prefix of a word
                // (`" leading"`), exactly as the reference does.
                let mut chars: Vec<char> = piece.chars().collect();
                let last = chars.pop().expect("non-empty whitespace run");
                pieces.push(chars.into_iter().collect());
                start = m.end() - last.len_utf8();
            } else {
                pieces.push(piece.to_string());
                start = m.end();
            }
        }
        pieces
    }

    fn encode_piece(&self, piece: &str, out: &mut Vec<u32>) {
        let encoded = self.byte_encode(piece);

        // `ignore_merges`: an exact pre-token bypasses BPE.
        if self.ignore_merges {
            if let Some(&id) = self.token_to_id.get(&encoded) {
                out.push(id);
                return;
            }
        }

        let mut symbols: Vec<u32> = Vec::with_capacity(encoded.len());
        for ch in encoded.chars() {
            let key = ch.to_string();
            if let Some(&id) = self.intern.get(&key) {
                symbols.push(id);
            } else if let Some(&id) = self.intern.get(&encoded) {
                // Defensive: an unusual vocabulary with one whole piece but no
                // per-character entry.
                symbols.clear();
                symbols.push(id);
                break;
            } else {
                // No byte token: emit UNK rather than silently dropping input.
                if let Some(unk) = self.unknown_id {
                    out.push(unk);
                }
                return;
            }
        }

        // Standard BPE: repeatedly merge the lowest-rank adjacent pair. Ties
        // go to the leftmost pair, matching llama.cpp's priority queue.
        loop {
            let mut best: Option<(usize, u32)> = None;
            for i in 0..symbols.len().saturating_sub(1) {
                if let Some(&rank) = self.merge_ranks.get(&(symbols[i], symbols[i + 1])) {
                    match best {
                        Some((_, best_rank)) if best_rank <= rank => {}
                        _ => best = Some((i, rank)),
                    }
                }
            }
            let Some((i, _)) = best else { break };
            let result_text = format!(
                "{}{}",
                self.intern_texts[symbols[i] as usize],
                self.intern_texts[symbols[i + 1] as usize]
            );
            let Some(&merged) = self.intern.get(&result_text) else {
                break;
            };
            symbols[i] = merged;
            symbols.remove(i + 1);
        }

        for sym in symbols {
            let id = sym as usize;
            if id < self.tokens.len() {
                out.push(sym);
                continue;
            }
            // A merge operand that never became a token: fall back to the
            // byte-level characters of its interned text.
            let text = &self.intern_texts[id];
            for ch in text.chars() {
                if let Some(&byte_id) = self.token_to_id.get(ch.to_string().as_str()) {
                    out.push(byte_id);
                } else if let Some(unk) = self.unknown_id {
                    out.push(unk);
                }
            }
        }
    }

    /// Decode token ids, skipping control/unknown/unused tokens like
    /// `tokenizer.decode(skip_special_tokens=True)`.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        let mut skip_leading_space = self.add_space_prefix;
        for &id in ids {
            let Some(token) = self.tokens.get(id as usize) else {
                continue;
            };
            let ty = self.token_types[id as usize];
            if matches!(
                ty,
                TOKEN_TYPE_CONTROL | TOKEN_TYPE_UNKNOWN | TOKEN_TYPE_UNUSED
            ) {
                continue;
            }
            if skip_leading_space {
                skip_leading_space = false;
                if token.starts_with(' ') || token.starts_with('\u{0120}') {
                    let rest: String = token.chars().skip(1).collect();
                    bytes.extend(self.decode_token_text(&rest));
                    continue;
                }
            }
            bytes.extend(self.decode_token_text(token));
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Decode every token, including the raw surface form of specials.
    pub fn decode_raw(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            let Some(token) = self.tokens.get(id as usize) else {
                continue;
            };
            let ty = self.token_types[id as usize];
            if matches!(
                ty,
                TOKEN_TYPE_CONTROL
                    | TOKEN_TYPE_UNKNOWN
                    | TOKEN_TYPE_USER_DEFINED
                    | TOKEN_TYPE_UNUSED
            ) {
                bytes.extend_from_slice(token.as_bytes());
            } else {
                bytes.extend(self.decode_token_text(token));
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    fn decode_token_text(&self, token: &str) -> Vec<u8> {
        if token.len() == 1 {
            let ch = token.chars().next().expect("one character");
            if let Some(&byte) = self.byte_decoder.get(&ch) {
                return vec![byte];
            }
        }
        let mut out = Vec::with_capacity(token.len());
        let mut consumed = false;
        for ch in token.chars() {
            if let Some(&byte) = self.byte_decoder.get(&ch) {
                out.push(byte);
                consumed = true;
            } else {
                out.extend_from_slice(ch.to_string().as_bytes());
            }
        }
        if consumed {
            out
        } else {
            token.as_bytes().to_vec()
        }
    }

    fn byte_encode(&self, text: &str) -> String {
        text.bytes()
            .map(|byte| self.byte_encoder[byte as usize])
            .collect()
    }

    /// Vocabulary size (including control/padding entries).
    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    /// Exact id of a token surface form.
    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.token_to_id.get(token).copied()
    }

    /// Encode a stop sequence without BOS or special-token parsing.
    pub fn encode_stop_sequence(&self, text: &str) -> Vec<u32> {
        self.encode_with(text, false, true)
    }

    /// Write a HuggingFace `tokenizer.json` equivalent to this GGUF tokenizer.
    ///
    /// The file uses a `Split` + `ByteLevel` pre-tokenizer with the active
    /// pre-tokenizer regex and BPE `ignore_merges`, so `HfTokenizer` produces
    /// the same ids.
    pub fn write_tokenizer_json(&self, path: &Path) -> Result<()> {
        let pre_regex = if self.pre == "tekken-num3" {
            TEKKEN_NUM3_PRE_TOKENIZER_REGEX
        } else {
            QWEN4_PRE_TOKENIZER_REGEX
        };
        let mut vocab = Map::with_capacity(self.tokens.len());
        for (id, token) in self.tokens.iter().enumerate() {
            vocab.insert(token.clone(), json!(id));
        }
        let merges: Vec<Value> = {
            let mut ranks: Vec<((u32, u32), u32)> =
                self.merge_ranks.iter().map(|(k, v)| (*k, *v)).collect();
            ranks.sort_by_key(|(_, rank)| *rank);
            ranks
                .into_iter()
                .map(|((left, right), _)| {
                    json!([
                        self.intern_texts[left as usize],
                        self.intern_texts[right as usize]
                    ])
                })
                .collect()
        };
        let added_tokens: Vec<Value> = self
            .tokens
            .iter()
            .enumerate()
            .filter(|(id, _)| {
                matches!(
                    self.token_types[*id],
                    TOKEN_TYPE_CONTROL | TOKEN_TYPE_USER_DEFINED | TOKEN_TYPE_UNKNOWN
                )
            })
            .map(|(id, token)| {
                json!({"id": id, "content": token, "special": true, "single_word": false,
                       "lstrip": false, "rstrip": false, "normalized": false})
            })
            .collect();

        let doc = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": added_tokens,
            "normalizer": null,
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {
                        "type": "Split",
                        "pattern": {"Regex": pre_regex},
                        "behavior": "Isolated",
                        "invert": false
                    },
                    {
                        "type": "ByteLevel",
                        "add_prefix_space": self.add_space_prefix,
                        "trim_offsets": false,
                        "use_regex": false
                    }
                ]
            },
            "post_processor": null,
            "decoder": {
                "type": "ByteLevel",
                "add_prefix_space": self.add_space_prefix,
                "trim_offsets": true,
                "use_regex": true
            },
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": self.unknown_id.and_then(|id| self.tokens.get(id as usize)),
                "continuing_subword_prefix": null,
                "end_of_word_suffix": null,
                "fuse_unk": false,
                "byte_fallback": false,
                "ignore_merges": self.ignore_merges,
                "vocab": vocab,
                "merges": merges
            }
        });
        let bytes = serde_json::to_vec_pretty(&doc)?;
        std::fs::write(path, bytes)
            .with_context(|| format!("write tokenizer.json {}", path.display()))?;
        Ok(())
    }
}

fn intern_string(intern: &mut HashMap<String, u32>, texts: &mut Vec<String>, s: &str) -> u32 {
    if let Some(&id) = intern.get(s) {
        return id;
    }
    let id = texts.len() as u32;
    texts.push(s.to_string());
    intern.insert(s.to_string(), id);
    id
}

/// Split a GGUF merge `"left right"` at the separator space.
///
/// Byte-level token text never contains a literal ASCII space, so the first
/// space after the first character is the separator. Use `char_indices` to
/// stay on UTF-8 boundaries (a token such as `Ġ` starts with two bytes).
fn split_merge(merge: &str) -> Option<(&str, &str)> {
    let sep = merge
        .char_indices()
        .skip(1)
        .find(|(_, ch)| *ch == ' ')
        .map(|(i, _)| i)?;
    Some((&merge[..sep], &merge[sep + 1..]))
}

fn metadata_string<'a>(gguf: &'a GgufFile, key: &str) -> Option<&'a str> {
    gguf.metadata.get(key).and_then(|value| match value {
        GgufValue::String(s) => Some(s.as_str()),
        _ => None,
    })
}

fn metadata_string_array(gguf: &GgufFile, key: &str) -> Result<Vec<String>> {
    let value = gguf
        .metadata
        .get(key)
        .ok_or_else(|| anyhow!("GGUF has no {key}"))?;
    let GgufValue::Array(items) = value else {
        bail!("{key} is not an array");
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        match item {
            GgufValue::String(s) => out.push(s.clone()),
            _ => bail!("{key} contains a non-string element"),
        }
    }
    Ok(out)
}

fn int_array(value: &GgufValue, key: &str) -> Result<Vec<u32>> {
    let GgufValue::Array(items) = value else {
        bail!("{key} is not an array");
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let n = match item {
            GgufValue::UInt8(n) => *n as u32,
            GgufValue::Int8(n) => *n as u32,
            GgufValue::UInt16(n) => *n as u32,
            GgufValue::Int16(n) => *n as u32,
            GgufValue::UInt32(n) => *n,
            GgufValue::Int32(n) => *n as u32,
            GgufValue::UInt64(n) => *n as u32,
            GgufValue::Int64(n) => *n as u32,
            _ => bail!("{key} contains a non-integer element"),
        };
        out.push(n);
    }
    Ok(out)
}

fn optional_id(gguf: &GgufFile, key: &str) -> Option<u32> {
    match gguf.metadata.get(key) {
        Some(GgufValue::UInt32(n)) => Some(*n),
        Some(GgufValue::Int32(n)) => Some(*n as u32),
        Some(GgufValue::UInt64(n)) => Some(*n as u32),
        Some(GgufValue::Int64(n)) => Some(*n as u32),
        _ => None,
    }
}

fn bool_metadata(gguf: &GgufFile, key: &str) -> Option<bool> {
    match gguf.metadata.get(key) {
        Some(GgufValue::Bool(v)) => Some(*v),
        _ => None,
    }
}

/// GPT-2 `bytes_to_unicode`: maps every byte to a printable Unicode scalar.
pub fn bytes_to_unicode() -> Vec<(u8, char)> {
    let mut bytes: Vec<u8> = (b'!'..=b'~')
        .chain(0xA1..=0xAC)
        .chain(0xAE..=0xFF)
        .collect();
    let mut chars: Vec<u32> = bytes.iter().map(|&b| b as u32).collect();
    let mut next = 0u32;
    for byte in 0u8..=255u8 {
        if !bytes.contains(&byte) {
            bytes.push(byte);
            chars.push(256 + next);
            next += 1;
        }
    }
    bytes
        .into_iter()
        .zip(chars.into_iter().map(|c| char::from_u32(c).unwrap()))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::path::PathBuf;

    fn tiny_metadata() -> HashMap<String, GgufValue> {
        // Build a byte-level GPT-2 vocabulary with a handful of merges:
        //   "hello", " world" and the control token "<|im_start|>".
        let table = bytes_to_unicode();
        let mut tokens: Vec<String> = table.iter().map(|(_, ch)| ch.to_string()).collect();
        let mut merges: Vec<String> = Vec::new();
        let mut add = |text: &str, tokens: &mut Vec<String>| -> u32 {
            if let Some(i) = tokens.iter().position(|t| t == text) {
                return i as u32;
            }
            tokens.push(text.to_string());
            (tokens.len() - 1) as u32
        };
        // h e l l o
        let h = add("h", &mut tokens);
        let e = add("e", &mut tokens);
        let l = add("l", &mut tokens);
        let o = add("o", &mut tokens);
        merges.push(format!("{} {}", tokens[h as usize], tokens[e as usize]));
        let he = add("he", &mut tokens);
        merges.push(format!("{} {}", tokens[l as usize], tokens[l as usize]));
        add("ll", &mut tokens);
        merges.push(format!("{} {}", tokens[he as usize], tokens[l as usize]));
        let hel = add("hel", &mut tokens);
        merges.push(format!("{} {}", tokens[hel as usize], tokens[o as usize]));
        add("hello", &mut tokens);
        // " world"
        let space = add("\u{0120}", &mut tokens); // Ġ is byte 0x20
        let w = add("w", &mut tokens);
        let r = add("r", &mut tokens);
        let d = add("d", &mut tokens);
        merges.push(format!("{} {}", tokens[w as usize], tokens[o as usize]));
        let wo = add("wo", &mut tokens);
        merges.push(format!("{} {}", tokens[wo as usize], tokens[r as usize]));
        let wor = add("wor", &mut tokens);
        merges.push(format!("{} {}", tokens[wor as usize], tokens[l as usize]));
        let worl = add("worl", &mut tokens);
        merges.push(format!("{} {}", tokens[worl as usize], tokens[d as usize]));
        merges.push(format!(
            "{} {}",
            tokens[space as usize], tokens[worl as usize]
        ));
        add("\u{0120}worl", &mut tokens);
        // Full " world" token.
        add("\u{0120}world", &mut tokens);
        let im_start = add("<|im_start|>", &mut tokens) as usize;

        let mut token_types = vec![TOKEN_TYPE_NORMAL; tokens.len()];
        token_types[im_start] = TOKEN_TYPE_CONTROL;

        let mut m = HashMap::new();
        m.insert(
            "tokenizer.ggml.model".into(),
            GgufValue::String("gpt2".into()),
        );
        m.insert(
            "tokenizer.ggml.pre".into(),
            GgufValue::String("qwen4".into()),
        );
        m.insert(
            "tokenizer.ggml.tokens".into(),
            GgufValue::Array(tokens.into_iter().map(GgufValue::String).collect()),
        );
        m.insert(
            "tokenizer.ggml.token_type".into(),
            GgufValue::Array(
                token_types
                    .into_iter()
                    .map(|t| GgufValue::UInt32(t))
                    .collect(),
            ),
        );
        m.insert(
            "tokenizer.ggml.merges".into(),
            GgufValue::Array(merges.into_iter().map(GgufValue::String).collect()),
        );
        m.insert("tokenizer.ggml.bos_token_id".into(), GgufValue::UInt32(0));
        m.insert("tokenizer.ggml.eos_token_id".into(), GgufValue::UInt32(1));
        m.insert(
            "tokenizer.ggml.add_bos_token".into(),
            GgufValue::Bool(false),
        );
        m.insert(
            "tokenizer.ggml.add_space_prefix".into(),
            GgufValue::Bool(false),
        );
        m
    }

    fn gguf(metadata: HashMap<String, GgufValue>) -> GgufFile {
        GgufFile {
            version: 3,
            tensor_count: 0,
            metadata,
            tensor_infos: HashMap::new(),
            data_offset: 0,
            alignment: 32,
            path: PathBuf::from("/nonexistent"),
        }
    }

    fn tiny() -> GgufTokenizer {
        GgufTokenizer::from_gguf(&gguf(tiny_metadata())).unwrap()
    }

    #[test]
    fn pretokenizer_qwen4_edges() {
        let tok = tiny();
        // Leading space attaches to the word, not to the whitespace run.
        assert_eq!(tok.pre_tokenize(" hello"), vec![" hello"]);
        // A whitespace run before a non-space: all but the last is a whitespace
        // piece; the last becomes the optional prefix of the next word.
        assert_eq!(tok.pre_tokenize("a   b"), vec!["a", "  ", " b"]);
        assert_eq!(tok.pre_tokenize("  leading"), vec![" ", " leading"]);
        // Digits split one per token.
        assert_eq!(tok.pre_tokenize("123"), vec!["1", "2", "3"]);
        // Punctuation absorbs trailing CR/LF.
        assert_eq!(tok.pre_tokenize("!\r\n"), vec!["!\r\n"]);
        // Contractions stay together, case-insensitively for the reference set.
        assert_eq!(tok.pre_tokenize("we'Re"), vec!["we", "'Re"]);
        // Newline whitespace is its own piece; the space before `b` prefixes it.
        assert_eq!(tok.pre_tokenize("a\n  b"), vec!["a", "\n", " ", " b"]);
        // Unicode combining marks stay with the word.
        assert_eq!(tok.pre_tokenize("e\u{301}"), vec!["e\u{301}"]);
    }

    #[test]
    fn pretokenizer_llama_bpe_edges() {
        let mut metadata = tiny_metadata();
        metadata.insert(
            "tokenizer.ggml.pre".into(),
            GgufValue::String("llama-bpe".into()),
        );
        let tok = GgufTokenizer::from_gguf(&gguf(metadata)).unwrap();
        assert_eq!(tok.pre, "llama-bpe");
        // The classic GPT-2 split: word-initial capitals carry no prefix,
        // later words carry the space as an optional prefix.
        assert_eq!(
            tok.pre_tokenize("The capital of France is"),
            vec!["The", " capital", " of", " France", " is"]
        );
        // Contractions stay together, case-insensitively.
        assert_eq!(tok.pre_tokenize("we'Re"), vec!["we", "'Re"]);
        // A whitespace run before a non-space: all but the last is a
        // whitespace piece; the last prefixes the next word.
        assert_eq!(tok.pre_tokenize("a   b"), vec!["a", "  ", " b"]);
        assert_eq!(tok.pre_tokenize("  leading"), vec![" ", " leading"]);
        // Digit runs split into groups of at most three (llama-bpe uses
        // \p{N}{1,3}, unlike qwen4's single-digit split).
        assert_eq!(tok.pre_tokenize("12345"), vec!["123", "45"]);
        // Punctuation absorbs trailing CR/LF.
        assert_eq!(tok.pre_tokenize("!\r\n"), vec!["!\r\n"]);
        // Newline whitespace is its own piece; the space before `b`
        // prefixes it.
        assert_eq!(tok.pre_tokenize("a\n  b"), vec!["a", "\n", " ", " b"]);
        // llama-bpe does not bypass merges: an exact vocabulary token still
        // goes through the BPE merge loop (no ignore_merges).
        assert!(!tok.ignore_merges);
    }

    #[test]
    fn byte_level_bpe_and_ignore_merges() {
        let tok = tiny();
        assert_eq!(tok.encode_raw("hello world"), {
            let hello = tok.token_id("hello").unwrap();
            let world = tok.token_id("\u{0120}world").unwrap();
            vec![hello, world]
        });
        // ignore_merges: "hello" is already a token, so no merge loop.
        assert_eq!(
            tok.encode_raw("hello"),
            vec![tok.token_id("hello").unwrap()]
        );
    }

    #[test]
    fn encode_adds_bos_only_when_configured() {
        let mut metadata = tiny_metadata();
        metadata.insert("tokenizer.ggml.add_bos_token".into(), GgufValue::Bool(true));
        let tok = GgufTokenizer::from_gguf(&gguf(metadata)).unwrap();
        assert_eq!(tok.encode("hello")[0], 0);
        assert_eq!(tok.encode_raw("hello")[0], tok.token_id("hello").unwrap());
    }

    #[test]
    fn control_tokens_are_special() {
        let tok = tiny();
        let id = tok.token_id("<|im_start|>").unwrap();
        assert_eq!(
            tok.encode("<|im_start|>hello"),
            vec![id, tok.token_id("hello").unwrap()]
        );
        // Raw encoding does not partition specials.
        assert_ne!(tok.encode_raw("<|im_start|>hello")[0], id);
        // Decode skips control tokens; decode_raw keeps their surface form.
        assert_eq!(tok.decode(&[id, tok.token_id("hello").unwrap()]), "hello");
        assert_eq!(tok.decode_raw(&[id]), "<|im_start|>");
    }

    #[test]
    fn roundtrip_unicode_and_whitespace() {
        let tok = tiny();
        let text = "hello  world\n\nhello";
        let ids = tok.encode_raw(text);
        assert_eq!(tok.decode(&ids), text);
    }

    #[test]
    fn add_space_prefix_strips_one_decoded_space() {
        let mut metadata = tiny_metadata();
        metadata.insert(
            "tokenizer.ggml.add_space_prefix".into(),
            GgufValue::Bool(true),
        );
        let tok = GgufTokenizer::from_gguf(&gguf(metadata)).unwrap();
        let ids = vec![tok.token_id("\u{0120}world").unwrap()];
        assert_eq!(tok.decode(&ids), "world");
    }

    #[test]
    fn pretokenizer_tekken_num3_edges() {
        let mut metadata = tiny_metadata();
        metadata.insert(
            "tokenizer.ggml.pre".into(),
            GgufValue::String("tekken-num3".into()),
        );
        let tok = GgufTokenizer::from_gguf(&gguf(metadata)).unwrap();
        assert_eq!(tok.pre, "tekken-num3");
        assert!(tok.ignore_merges);
        assert!(!tok.clean_spaces);

        // Numbers split into right-aligned groups of three digits.
        assert_eq!(tok.pre_tokenize("1"), vec!["1"]);
        assert_eq!(tok.pre_tokenize("12"), vec!["12"]);
        assert_eq!(tok.pre_tokenize("123"), vec!["123"]);
        assert_eq!(tok.pre_tokenize("1234"), vec!["1", "234"]);
        assert_eq!(tok.pre_tokenize("12345"), vec!["12", "345"]);
        assert_eq!(tok.pre_tokenize("1234567"), vec!["1", "234", "567"]);
        assert_eq!(
            tok.pre_tokenize("abc 12345 def"),
            vec!["abc", " ", "12", "345", " def"]
        );
        // Letter/mark case runs split camel case, as in the reference.
        assert_eq!(tok.pre_tokenize("HelloWorld"), vec!["Hello", "World"]);
        // A non-letter prefix is absorbed into the following word by the
        // optional prefix of the letter alternatives (as in the reference).
        assert_eq!(tok.pre_tokenize("a/b!\r\n"), vec!["a", "/b", "!\r\n"]);
        // The "\\s+(?!\\S)" split stays the same as the other pre-tokenizers.
        assert_eq!(tok.pre_tokenize("a   b"), vec!["a", "  ", " b"]);
        // Unicode marks stay attached to their base letter.
        assert_eq!(tok.pre_tokenize("e\u{301}"), vec!["e\u{301}"]);

        // The converted tokenizer.json carries the exact lookahead regex.
        let json_path = std::env::temp_dir().join(format!(
            "ferrisres-tekken-num3-tokenizer-{}.json",
            std::process::id()
        ));
        tok.write_tokenizer_json(&json_path).unwrap();
        let doc: Value =
            serde_json::from_str(&std::fs::read_to_string(&json_path).unwrap()).unwrap();
        assert_eq!(
            doc["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"],
            Value::String(TEKKEN_NUM3_PRE_TOKENIZER_REGEX.into())
        );
        let _ = std::fs::remove_file(json_path);
    }

    #[test]
    fn tekken_num3_header_when_present() {
        let Ok(path) = std::env::var("FERRISRES_NEMOCHONK_HEADER") else {
            return;
        };
        let path = Path::new(&path);
        if !path.exists() {
            return;
        }
        let tok = GgufTokenizer::from_path(path).unwrap();
        assert_eq!(tok.model, "gpt2");
        assert_eq!(tok.pre, "tekken-num3");
        assert!(tok.ignore_merges);
        assert!(!tok.clean_spaces);
        assert!(tok.add_bos_token);
        assert_eq!(tok.vocab_size(), 262_144);
        assert_eq!(tok.bos_id, Some(1));
        assert_eq!(tok.eos_id, Some(2));
        assert_eq!(tok.unknown_id, Some(0));
        assert_eq!(tok.padding_id, Some(11));
        assert_eq!(
            tok.pre_tokenize("abc 12345 def"),
            vec!["abc", " ", "12", "345", " def"]
        );
    }

    #[test]
    fn qwen4_head_vectors_when_present() {
        let path = std::env::var("FERRIS_QWEN4_GGUF")
            .unwrap_or_else(|_| "/tmp/qwen4_head.gguf".to_string());
        if !Path::new(&path).exists() {
            return;
        }
        let tok = GgufTokenizer::from_path(Path::new(&path)).unwrap();
        assert_eq!(tok.model, "gpt2");
        assert_eq!(tok.pre, "qwen4");
        assert!(tok.ignore_merges);
        assert!(!tok.clean_spaces);
        assert_eq!(tok.vocab_size(), 248_320);
        assert_eq!(tok.bos_id, Some(248_044));
        assert_eq!(tok.eos_id, Some(248_046));
        assert_eq!(tok.padding_id, Some(248_044));
        assert!(!tok.add_bos_token);

        // Exact vectors captured from llama.cpp b13016 `llama-tokenize -m
        // Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS.gguf --ids -p ...`.
        let cases: &[(&str, &[u32])] = &[
            ("The capital of France is", &[760, 6511, 314, 9338, 369]),
            ("Hello, world!", &[9419, 11, 1814, 0]),
            ("  leading spaces", &[220, 6187, 12258]),
            (
                "fn main() {\n    println!(\"hi\");\n}",
                &[8556, 1822, 363, 313, 198, 262, 13356, 16715, 5834, 4876, 198, 92],
            ),
            (
                "{\"a\": 1, \"b\": [true, null]}",
                &[4754, 64, 763, 220, 16, 11, 328, 65, 763, 498, 1802, 11, 819, 13587],
            ),
            ("Grüße aus München", &[6262, 2314, 22723, 9142, 86193]),
            ("你好，世界", &[109266, 3709, 96748]),
            (
                "Hello, world! Grüße 123\nFn main() {}",
                &[9419, 11, 1814, 0, 196321, 220, 16, 17, 18, 198, 24121, 1822, 363, 4535],
            ),
            (
                "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n",
                &[248045, 846, 198, 9419, 248046, 198, 248045, 74455, 198],
            ),
            (
                "<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}</tool_call>",
                &[248058, 4754, 591, 3147, 447, 67017, 2129, 15889, 21624, 8656, 3147, 57590, 29958, 248059],
            ),
            ("we'Re they'LL I'M don'T", &[868, 47764, 781, 6, 3950, 353, 26708, 1459, 16813]),
            ("1234567890", &[16, 17, 18, 19, 20, 21, 22, 23, 24, 15]),
            ("a   b\n  c\t d", &[64, 256, 292, 198, 220, 272, 197, 293]),
            (
                "emoji 😀🚀 and CJK 漢字",
                &[36280, 87209, 9008, 248, 222, 321, 351, 32942, 220, 101306, 96356],
            ),
        ];
        for (text, expected) in cases {
            assert_eq!(&tok.encode(text), expected, "prompt {text:?}");
        }
        for text in [
            "Hello, world! Grüße 123\nFn main() {}",
            "  leading spaces and trailing spaces   \n\t",
            "Grüße aus München, Привет, 你好，世界",
            "fn main() {\n    println!(\"hi\");\n}\n",
            "😀🚀 e\u{301} 👨\u{200d}👩\u{200d}👧\u{200d}👦",
        ] {
            assert_eq!(tok.decode(&tok.encode(text)), text, "round-trip {text:?}");
        }
        // Literal special text is not partitioned by encode_raw; encode does.
        let im_end = tok.token_id("<|im_end|>").unwrap();
        assert_eq!(tok.encode("<|im_end|>"), vec![im_end]);
        assert_ne!(tok.encode_raw("<|im_end|>"), vec![im_end]);

        // The converter emits a tokenizer.json the existing HfTokenizer loads
        // and that agrees with the direct GGUF tokenizer.
        let json_path = std::env::temp_dir().join(format!(
            "ferrisres-qwen4-tokenizer-{}.json",
            std::process::id()
        ));
        tok.write_tokenizer_json(&json_path).unwrap();
        let hf = crate::model::tokenizer::HfTokenizer::from_tokenizer_json(&json_path).unwrap();
        for (text, expected) in cases {
            assert_eq!(&hf.encode(text), expected, "converted tokenizer {text:?}");
        }
        let _ = std::fs::remove_file(json_path);
    }
}
