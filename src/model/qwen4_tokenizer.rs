//! Minimal Qwen4 tokenizer read from GGUF metadata.
//!
//! This is a byte-level BPE with the GPT-2 byte alphabet and the Qwen35/Qwen4
//! pre-tokenizer. It exists so `ferrisres infer` can run before the dedicated
//! tokenizer branch lands; it does not depend on `tokenizer.json`.

use std::collections::HashMap;
use std::path::Path;

use crate::error::{FerrisResError, Result};
use crate::model::gguf::{load_gguf, GgufFile, GgufValue};

pub struct Qwen4Tokenizer {
    vocab: Vec<String>,
    token_to_id: HashMap<String, u32>,
    token_type: Vec<u32>,
    merge_rank: HashMap<(String, String), usize>,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
    pub eos_token_id: u32,
    pub pad_token_id: u32,
    pub add_bos: bool,
}

impl Qwen4Tokenizer {
    pub fn from_gguf(path: &Path) -> Result<Self> {
        let gguf = load_gguf(path)?;
        Self::from_gguf_file(&gguf)
    }

    pub fn from_gguf_file(gguf: &GgufFile) -> Result<Self> {
        let tokens = metadata_string_array(gguf, "tokenizer.ggml.tokens")?;
        let token_type = metadata_u32_array(gguf, "tokenizer.ggml.token_type")?;
        let merges = metadata_string_array(gguf, "tokenizer.ggml.merges")?;
        let eos_token_id = metadata_u32(gguf, "tokenizer.ggml.eos_token_id").unwrap_or(0);
        let pad_token_id =
            metadata_u32(gguf, "tokenizer.ggml.padding_token_id").unwrap_or(eos_token_id);
        let add_bos = metadata_bool(gguf, "tokenizer.ggml.add_bos_token").unwrap_or(false);
        let pre = gguf
            .metadata_string("tokenizer.ggml.pre")
            .unwrap_or("qwen4");
        if pre != "qwen4" && pre != "qwen35" {
            return Err(FerrisResError::Unsupported(format!(
                "unsupported GGUF tokenizer pre-tokenizer '{}'",
                pre
            )));
        }

        let mut token_to_id = HashMap::with_capacity(tokens.len());
        for (i, tok) in tokens.iter().enumerate() {
            token_to_id.insert(tok.clone(), i as u32);
        }
        let mut merge_rank = HashMap::with_capacity(merges.len());
        for (rank, merge) in merges.iter().enumerate() {
            if let Some((a, b)) = merge.split_once(' ') {
                merge_rank.insert((a.to_string(), b.to_string()), rank);
            }
        }

        let (byte_to_char, char_to_byte) = gpt2_byte_alphabet();
        Ok(Self {
            vocab: tokens,
            token_to_id,
            token_type,
            merge_rank,
            byte_to_char,
            char_to_byte,
            eos_token_id,
            pad_token_id,
            add_bos,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        if self.add_bos {
            if let Some(&id) = self.token_to_id.get("<|endoftext|>") {
                ids.push(id);
            }
        }
        for chunk in pretokenize(text) {
            self.encode_chunk(&chunk, &mut ids);
        }
        ids
    }

    fn encode_chunk(&self, chunk: &str, ids: &mut Vec<u32>) {
        let mut syms: Vec<String> = chunk
            .as_bytes()
            .iter()
            .map(|&b| self.byte_to_char[b as usize].to_string())
            .collect();
        if syms.is_empty() {
            return;
        }
        loop {
            let mut best: Option<(usize, usize)> = None;
            for i in 0..syms.len().saturating_sub(1) {
                if let Some(&rank) = self.merge_rank.get(&(syms[i].clone(), syms[i + 1].clone())) {
                    if best.map_or(true, |(br, _)| rank < br) {
                        best = Some((rank, i));
                    }
                }
            }
            let Some((_, at)) = best else { break };
            let merged = format!("{}{}", syms[at], syms[at + 1]);
            syms.splice(at..at + 2, [merged]);
        }
        for sym in syms {
            match self.token_to_id.get(&sym) {
                Some(&id) => ids.push(id),
                None => {
                    // Should not happen for byte-level vocab; fall back to the
                    // first byte token rather than dropping data silently.
                    if let Some(&id) = self
                        .token_to_id
                        .get(&sym.chars().next().unwrap_or('?').to_string())
                    {
                        ids.push(id);
                    } else {
                        ids.push(0);
                    }
                }
            }
        }
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            let Some(tok) = self.vocab.get(id as usize) else {
                continue;
            };
            let ty = self.token_type.get(id as usize).copied().unwrap_or(1);
            if ty == 3 || ty == 4 {
                // Control/user-defined special token: append its literal text.
                bytes.extend_from_slice(tok.as_bytes());
                continue;
            }
            let mut mapped = true;
            let mut tok_bytes = Vec::new();
            for ch in tok.chars() {
                match self.char_to_byte.get(&ch) {
                    Some(&b) => tok_bytes.push(b),
                    None => {
                        mapped = false;
                        break;
                    }
                }
            }
            if mapped {
                bytes.extend_from_slice(&tok_bytes);
            } else {
                bytes.extend_from_slice(tok.as_bytes());
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn is_eos(&self, id: u32) -> bool {
        id == self.eos_token_id
    }
}

fn metadata_string_array(gguf: &GgufFile, key: &str) -> Result<Vec<String>> {
    match gguf.metadata.get(key) {
        Some(GgufValue::Array(items)) => items
            .iter()
            .map(|v| match v {
                GgufValue::String(s) => Ok(s.clone()),
                _ => Err(FerrisResError::Shape(format!(
                    "GGUF key '{}' contains a non-string",
                    key
                ))),
            })
            .collect(),
        _ => Err(FerrisResError::Shape(format!(
            "missing or non-array GGUF key '{}'",
            key
        ))),
    }
}

fn metadata_u32_array(gguf: &GgufFile, key: &str) -> Result<Vec<u32>> {
    match gguf.metadata.get(key) {
        Some(GgufValue::Array(items)) => items
            .iter()
            .map(|v| match v {
                GgufValue::UInt32(x) => Ok(*x),
                GgufValue::Int32(x) if *x >= 0 => Ok(*x as u32),
                _ => Err(FerrisResError::Shape(format!(
                    "GGUF key '{}' contains a non-u32",
                    key
                ))),
            })
            .collect(),
        _ => Err(FerrisResError::Shape(format!(
            "missing or non-array GGUF key '{}'",
            key
        ))),
    }
}

fn metadata_u32(gguf: &GgufFile, key: &str) -> Option<u32> {
    match gguf.metadata.get(key) {
        Some(GgufValue::UInt32(x)) => Some(*x),
        Some(GgufValue::Int32(x)) if *x >= 0 => Some(*x as u32),
        _ => None,
    }
}

fn metadata_bool(gguf: &GgufFile, key: &str) -> Option<bool> {
    match gguf.metadata.get(key) {
        Some(GgufValue::Bool(b)) => Some(*b),
        _ => None,
    }
}

fn is_letter(c: char) -> bool {
    c.is_alphabetic()
}

fn is_mark(c: char) -> bool {
    // Combining marks are in Mn/Mc/Me. Rust's `is_alphabetic` excludes most
    // combining marks; include the common ranges explicitly.
    matches!(c as u32, 0x0300..=0x036F | 0x1AB0..=0x1AFF | 0x1DC0..=0x1DFF | 0x20D0..=0x20FF | 0xFE20..=0xFE2F)
}

fn is_word(c: char) -> bool {
    is_letter(c) || is_mark(c)
}

fn is_number(c: char) -> bool {
    c.is_numeric()
}

fn is_space(c: char) -> bool {
    c.is_whitespace()
}

fn contraction_len(rest: &str) -> Option<usize> {
    let lower: String = rest.chars().take(3).collect::<String>().to_lowercase();
    if lower.starts_with("'s")
        || lower.starts_with("'t")
        || lower.starts_with("'m")
        || lower.starts_with("'d")
    {
        return Some(2);
    }
    if lower.starts_with("'re") || lower.starts_with("'ve") || lower.starts_with("'ll") {
        return Some(3);
    }
    None
}

/// Approximate Qwen35/Qwen4 pre-tokenizer. The output chunks follow the
/// reference alternatives closely enough for inference; the dedicated
/// tokenizer branch will replace this with the exact regex.
fn pretokenize(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < chars.len() {
        let rest: String = chars[i..].iter().collect();
        if chars[i] == '\'' {
            if let Some(n) = contraction_len(&rest) {
                out.push(chars[i..i + n].iter().collect());
                i += n;
                continue;
            }
        }
        let c = chars[i];
        if is_word(c) {
            let start = i;
            i += 1;
            while i < chars.len() && is_word(chars[i]) {
                i += 1;
            }
            out.push(chars[start..i].iter().collect());
            continue;
        }
        if is_number(c) {
            out.push(c.to_string());
            i += 1;
            continue;
        }
        // [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ : one prefix, then a word.
        if c != '\r'
            && c != '\n'
            && !is_letter(c)
            && !is_number(c)
            && i + 1 < chars.len()
            && is_word(chars[i + 1])
        {
            let start = i;
            i += 2;
            while i < chars.len() && is_word(chars[i]) {
                i += 1;
            }
            out.push(chars[start..i].iter().collect());
            continue;
        }
        // Optional space + punctuation run + trailing CR/LF.
        if c == ' '
            && i + 1 < chars.len()
            && !is_space(chars[i + 1])
            && !is_word(chars[i + 1])
            && !is_number(chars[i + 1])
        {
            let start = i;
            i += 2;
            while i < chars.len()
                && !is_space(chars[i])
                && !is_word(chars[i])
                && !is_number(chars[i])
            {
                i += 1;
            }
            while i < chars.len() && (chars[i] == '\r' || chars[i] == '\n') {
                i += 1;
            }
            out.push(chars[start..i].iter().collect());
            continue;
        }
        if is_space(c) {
            let start = i;
            i += 1;
            while i < chars.len() && is_space(chars[i]) {
                i += 1;
            }
            // Keep the last space attached to a following word if there is one
            // and the run did not contain a newline.
            let run: String = chars[start..i].iter().collect();
            if !run.contains('\n')
                && !run.contains('\r')
                && i < chars.len()
                && is_word(chars[i])
                && run.len() > 1
            {
                out.push(chars[start..i - 1].iter().collect());
                out.push(chars[i - 1..i].iter().collect());
            } else {
                out.push(run);
            }
            continue;
        }
        // Fallback: punctuation/symbol run.
        let start = i;
        i += 1;
        while i < chars.len() && !is_space(chars[i]) && !is_word(chars[i]) && !is_number(chars[i]) {
            i += 1;
        }
        out.push(chars[start..i].iter().collect());
    }
    out
}

fn gpt2_byte_alphabet() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = (b'!'..=b'~').collect();
    bs.extend(b'\xA1'..=b'\xAC');
    bs.extend(b'\xAE'..=b'\xFF');
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u16..=255 {
        if !bs.contains(&(b as u8)) {
            bs.push(b as u8);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut forward = [' '; 256];
    let mut inverse = HashMap::new();
    for (b, c) in bs.iter().zip(cs.iter()) {
        let ch = char::from_u32(*c).unwrap();
        forward[*b as usize] = ch;
        inverse.insert(ch, *b);
    }
    (forward, inverse)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_alphabet_roundtrips() {
        let (fwd, inv) = gpt2_byte_alphabet();
        for b in 0u16..=255 {
            assert_eq!(inv[&fwd[b as usize]], b as u8);
        }
    }

    #[test]
    fn pretokenizer_keeps_contractions_words_numbers_and_spaces() {
        let chunks = pretokenize("Hello world! It's 42.");
        assert_eq!(chunks[0], "Hello");
        assert_eq!(chunks[1], " world");
        assert_eq!(chunks[2], "!");
        assert!(chunks.iter().any(|c| c == "'s"));
        assert!(chunks.iter().any(|c| c == "4"));
        assert!(chunks.iter().any(|c| c == "2"));
    }
}
