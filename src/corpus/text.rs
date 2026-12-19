//! Document representation, transforms and filters for the corpus builder.
//!
//! A [`TextDocument`] is one unit of text on its way through the pipeline: a
//! JSONL row (which may carry a publication year) or a bounded chunk of a raw
//! text file. [`DocumentFilters`] applies the plan-selected transforms before
//! the builder scans or tokenises the text.

use crate::corpus::plan::FiltersSpec;

/// Drop reason: the known publication year is below the plan minimum.
pub const DROP_PUBLICATION_YEAR: &str = "publication_year";
/// Drop reason: too many non-ASCII characters (OCR noise, Fraktur).
pub const DROP_NON_ASCII_RATIO: &str = "non_ascii_ratio";

/// One document on its way through the builder.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextDocument {
    pub text: Vec<u8>,
    /// Year parsed from a JSONL `publication_date`; `None` for raw text and
    /// for rows without one.
    pub publication_year: Option<i32>,
}

impl TextDocument {
    /// A document with no metadata (raw text chunks).
    pub fn from_text(text: Vec<u8>) -> Self {
        Self {
            text,
            publication_year: None,
        }
    }
}

/// Parse the leading year out of a publication date such as `"1875"` or
/// `"1875-06-01"`. A value with no leading year (`"ca. 1875"`) is unknown.
pub fn parse_publication_year(value: &str) -> Option<i32> {
    let digits: String = value
        .trim()
        .chars()
        .take_while(|character| character.is_ascii_digit())
        .collect();
    if digits.is_empty() {
        return None;
    }
    digits.parse().ok()
}

/// Share of non-ASCII characters in `text` (0.0 for empty text).
pub fn non_ascii_ratio(text: &str) -> f32 {
    let mut total = 0u64;
    let mut non_ascii = 0u64;
    for character in text.chars() {
        total += 1;
        if !character.is_ascii() {
            non_ascii += 1;
        }
    }
    if total == 0 {
        0.0
    } else {
        non_ascii as f32 / total as f32
    }
}

/// Repair hard-wrapped hyphenation: `-\n` (or `-\r\n`) between word fragments
/// is removed, so `"Thor-\nn"` becomes `"Thorn"`. A dash that is not between
/// alphanumeric fragments (`"foo -\nbar"`, a rule of dashes) is kept.
pub fn join_hyphenated_linebreaks(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut index = 0usize;
    while index < chars.len() {
        let character = chars[index];
        if character == '-' {
            let mut next = index + 1;
            if chars.get(next) == Some(&'\r') {
                next += 1;
            }
            if chars.get(next) == Some(&'\n') {
                let before = out.chars().next_back();
                let after = chars.get(next + 1);
                if before.is_some_and(|value| value.is_alphanumeric())
                    && after.is_some_and(|value| value.is_alphanumeric())
                {
                    index = next + 1;
                    continue;
                }
            }
        }
        out.push(character);
        index += 1;
    }
    out
}

/// Join hard-wrapped lines inside a paragraph with a space. A line break that
/// is followed by a blank line (a paragraph boundary) is kept, so paragraphs
/// are never joined.
pub fn unwrap_hard_wrapped_lines(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut pending_ending: Option<&str> = None;
    let mut previous_blank = true;
    for segment in text.split_inclusive('\n') {
        let (content, ending) = match segment.strip_suffix('\n') {
            Some(rest) => match rest.strip_suffix('\r') {
                Some(line) => (line, &segment[line.len()..]),
                None => (rest, "\n"),
            },
            None => (segment, ""),
        };
        let blank = content.trim().is_empty();
        if let Some(pending) = pending_ending.take() {
            if previous_blank || blank {
                out.push_str(pending);
            } else {
                out.push(' ');
            }
        }
        out.push_str(content);
        previous_blank = blank;
        if !ending.is_empty() {
            pending_ending = Some(ending);
        }
    }
    if let Some(ending) = pending_ending {
        out.push_str(ending);
    }
    out
}

/// The document-level transforms and filters selected by a plan.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DocumentFilters {
    pub min_publication_year: Option<i32>,
    pub max_non_ascii_ratio: Option<f32>,
    pub join_hyphenated_linebreaks: bool,
    pub unwrap_hard_wrapped_lines: bool,
    pub normalize_nfc: bool,
}

impl DocumentFilters {
    pub fn from_spec(spec: &FiltersSpec) -> Self {
        Self {
            min_publication_year: spec.min_publication_year,
            max_non_ascii_ratio: spec.max_non_ascii_ratio,
            join_hyphenated_linebreaks: spec.join_hyphenated_linebreaks,
            unwrap_hard_wrapped_lines: spec.unwrap_hard_wrapped_lines,
            normalize_nfc: spec.normalize_nfc,
        }
    }

    /// Apply the configured transforms. Hyphenation is repaired first, so a
    /// `-\n` is joined before a remaining hard wrap becomes a space.
    pub fn transform(&self, text: &str) -> String {
        let mut transformed = text.to_string();
        if self.join_hyphenated_linebreaks {
            transformed = join_hyphenated_linebreaks(&transformed);
        }
        if self.unwrap_hard_wrapped_lines {
            transformed = unwrap_hard_wrapped_lines(&transformed);
        }
        if self.normalize_nfc {
            use unicode_normalization::UnicodeNormalization;
            transformed = transformed.nfc().collect();
        }
        transformed
    }

    /// The drop reason for a transformed document, or `None` when it passes.
    /// A document with no known publication year is never dropped by the year
    /// filter.
    pub fn drop_reason(&self, text: &str, publication_year: Option<i32>) -> Option<&'static str> {
        if let (Some(minimum), Some(year)) = (self.min_publication_year, publication_year) {
            if year < minimum {
                return Some(DROP_PUBLICATION_YEAR);
            }
        }
        if let Some(maximum) = self.max_non_ascii_ratio {
            if non_ascii_ratio(text) > maximum {
                return Some(DROP_NON_ASCII_RATIO);
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn publication_year_is_parsed_from_iso_dates() {
        assert_eq!(parse_publication_year("1875"), Some(1875));
        assert_eq!(parse_publication_year("1875-06-01"), Some(1875));
        assert_eq!(parse_publication_year(" 1999 "), Some(1999));
        assert_eq!(parse_publication_year("ca. 1875"), None);
        assert_eq!(parse_publication_year(""), None);
        assert_eq!(parse_publication_year("unknown"), None);
    }

    #[test]
    fn publication_year_threshold_keeps_unknown_years() {
        let filters = DocumentFilters {
            min_publication_year: Some(1870),
            ..DocumentFilters::default()
        };
        assert_eq!(filters.drop_reason("text", Some(1870)), None);
        assert_eq!(filters.drop_reason("text", Some(1871)), None);
        assert_eq!(
            filters.drop_reason("text", Some(1869)),
            Some(DROP_PUBLICATION_YEAR)
        );
        assert_eq!(
            filters.drop_reason("text", None),
            None,
            "an unknown year is kept"
        );
    }

    #[test]
    fn non_ascii_ratio_boundary_is_inclusive() {
        // "aé" is exactly one half non-ASCII.
        assert_eq!(non_ascii_ratio("aé"), 0.5);
        let at_limit = DocumentFilters {
            max_non_ascii_ratio: Some(0.5),
            ..DocumentFilters::default()
        };
        assert_eq!(at_limit.drop_reason("aé", None), None, "equal is kept");
        let below = DocumentFilters {
            max_non_ascii_ratio: Some(0.49),
            ..DocumentFilters::default()
        };
        assert_eq!(below.drop_reason("aé", None), Some(DROP_NON_ASCII_RATIO));
        assert_eq!(below.drop_reason("abc", None), None);
    }

    #[test]
    fn hyphenated_linebreaks_are_repaired() {
        assert_eq!(join_hyphenated_linebreaks("Thor-\nn"), "Thorn");
        assert_eq!(join_hyphenated_linebreaks("Thor-\r\nn"), "Thorn");
        assert_eq!(join_hyphenated_linebreaks("Über-\nsetzung"), "Übersetzung");
        // Not between word fragments: keep the dash and the newline.
        assert_eq!(join_hyphenated_linebreaks("foo -\nbar"), "foo -\nbar");
        assert_eq!(join_hyphenated_linebreaks("----\n----"), "----\n----");
    }

    #[test]
    fn unwrap_never_crosses_a_paragraph_boundary() {
        assert_eq!(
            unwrap_hard_wrapped_lines("a\nb\n\nc\nd"),
            "a b\n\nc d",
            "single newlines join, blank lines stay"
        );
        assert_eq!(unwrap_hard_wrapped_lines("a\nb\n"), "a b\n");
        assert_eq!(unwrap_hard_wrapped_lines("a\r\nb\r\n\r\nc"), "a b\r\n\r\nc");
        assert_eq!(unwrap_hard_wrapped_lines("\n\na"), "\n\na");
    }

    #[test]
    fn transforms_run_before_filters() {
        let filters = DocumentFilters {
            join_hyphenated_linebreaks: true,
            unwrap_hard_wrapped_lines: true,
            ..DocumentFilters::default()
        };
        assert_eq!(filters.transform("Thor-\nn went\nhome"), "Thorn went home");
    }

    #[test]
    fn nfc_normalisation_composes_umlauts() {
        let filters = DocumentFilters {
            normalize_nfc: true,
            ..DocumentFilters::default()
        };
        // "a" + combining diaeresis becomes the precomposed umlaut.
        assert_eq!(filters.transform("Ba\u{308}r"), "B\u{e4}r");
        // Already-composed text is unchanged.
        assert_eq!(filters.transform("Gr\u{fc}\u{df}e"), "Gr\u{fc}\u{df}e");
        // Off by default: the decomposed sequence is preserved byte for byte.
        let off = DocumentFilters::default();
        assert_eq!(off.transform("Ba\u{308}r"), "Ba\u{308}r");
    }
}
