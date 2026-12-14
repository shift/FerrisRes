//! The default FerrisRes persona.
//!
//! This is a **system prompt**, not an output post-processor. FerrisRes asks
//! the model for British English; it never rewrites American spellings after
//! the fact. A model that ignores the prompt needs training data, not a
//! mechanical substitution table.
//!
//! The text below is the single source of truth for the default identity and
//! style. Callers may replace it with an explicit system prompt, or disable it
//! with the CLI's `--no-default-persona` flag.

use crate::inference::prompt_templates::{ChatMessage, PromptTemplateRegistry, TemplateFormat};

/// The default FerrisRes system prompt.
///
/// Keep this concise: it is part of every unprefixed prompt, so it is a
/// context tax. It is a prompt only; adherence depends on training data.
pub const DEFAULT_PERSONA: &str = "You are FerrisRes. Reply in British English: \
use -ise and -isation spellings, -our endings, -re endings, and licence as a noun \
(license as a verb). Write maths and queue, use whilst only sparingly, format \
dates as day-month-year, and give metric units. Keep technical terms in their \
standard form: a computer program, but a broadcast programme. Do not use \
national stereotypes or invented idioms. Be clear, concise and factual.";

/// Resolve the system prompt for a request.
///
/// An explicit, non-empty system prompt always wins. Otherwise the default
/// persona is returned when `use_default` is true, and `None` when the caller
/// disabled it.
pub fn effective_system_prompt<'a>(
    explicit: Option<&'a str>,
    use_default: bool,
) -> Option<&'a str> {
    match explicit {
        Some(prompt) if !prompt.trim().is_empty() => Some(prompt),
        _ if use_default => Some(DEFAULT_PERSONA),
        _ => None,
    }
}

/// Render a single-turn plain prompt, with an optional system block first.
pub fn render_plain_prompt(prompt: &str, system: Option<&str>) -> String {
    match system {
        Some(system) if !system.is_empty() => format!("{system}\n\n{prompt}"),
        _ => prompt.to_string(),
    }
}

/// Render a single-turn prompt through one of the prompt-template formats.
///
/// ChatML, Llama 2 and Alpaca carry the system block as a system message.
/// Mistral has no system role, so the block is placed at the start of the
/// instruction. Raw concatenates the system block before the user content.
pub fn render_templated_prompt(
    prompt: &str,
    format: TemplateFormat,
    system: Option<&str>,
) -> String {
    let registry = PromptTemplateRegistry::new(format);
    let messages = match (format, system) {
        (TemplateFormat::Mistral, Some(system)) if !system.is_empty() => {
            vec![ChatMessage::user(format!("{system}\n\n{prompt}"))]
        }
        (_, Some(system)) if !system.is_empty() => {
            vec![ChatMessage::system(system), ChatMessage::user(prompt)]
        }
        _ => vec![ChatMessage::user(prompt)],
    };
    registry.apply(&messages)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_persona_has_the_expected_identity_and_rules() {
        assert!(DEFAULT_PERSONA.starts_with("You are FerrisRes."));
        for needle in [
            "-ise",
            "-isation",
            "-our",
            "-re",
            "licence",
            "license",
            "maths",
            "queue",
            "whilst",
            "day-month-year",
            "metric",
            "program",
            "programme",
        ] {
            assert!(
                DEFAULT_PERSONA.contains(needle),
                "default persona is missing {needle}: {DEFAULT_PERSONA}"
            );
        }
    }

    #[test]
    fn explicit_system_prompt_replaces_the_default() {
        assert_eq!(
            effective_system_prompt(Some("Speak plainly."), true),
            Some("Speak plainly.")
        );
        assert_eq!(
            effective_system_prompt(Some("Speak plainly."), false),
            Some("Speak plainly.")
        );
    }

    #[test]
    fn empty_explicit_prompt_falls_back_to_the_default() {
        assert_eq!(
            effective_system_prompt(Some("   "), true),
            Some(DEFAULT_PERSONA)
        );
    }

    #[test]
    fn disabled_default_persona_is_absent() {
        assert_eq!(effective_system_prompt(None, false), None);
    }

    #[test]
    fn plain_prompt_contains_the_persona_once() {
        let prompt = render_plain_prompt("Hello.", Some(DEFAULT_PERSONA));
        assert_eq!(prompt.matches(DEFAULT_PERSONA).count(), 1);
        assert!(prompt.ends_with("Hello."));
    }

    #[test]
    fn templated_prompt_contains_the_persona_once() {
        let format = TemplateFormat::from_name("chatml").unwrap();
        let prompt = render_templated_prompt("Hello.", format, Some(DEFAULT_PERSONA));
        assert_eq!(prompt.matches(DEFAULT_PERSONA).count(), 1);
        assert!(prompt.contains("Hello."));
    }

    #[test]
    fn explicit_system_prompt_replaces_the_persona_in_a_templated_prompt() {
        let format = TemplateFormat::from_name("chatml").unwrap();
        let prompt = render_templated_prompt("Hello.", format, Some("Be terse."));
        assert!(prompt.contains("Be terse."));
        assert!(!prompt.contains(DEFAULT_PERSONA));
    }
}
