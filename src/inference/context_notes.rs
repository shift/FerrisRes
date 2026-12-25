//! Context notes: the structured conversation state for the realtime path.
//!
//! This is milestone 1 of the design in `docs/context-management.md` §3.2: a
//! pure, CPU-side module that owns the rolling summary, pinned facts and open
//! jobs, scores them, and compacts a message list under a token budget. It
//! depends on nothing from the model, the GPU or the agentic loop.
//!
//! Milestone 2 (not implemented here) wires it into the loop: call
//! [`ContextNotes::compact`] when the context band hint fires, route the result
//! through the `compact_context` control action, and prepend
//! [`ContextNotes::render_prompt_prefix`] to the next prompt.
//!
//! Everything here is deterministic: no randomness, no clocks, and ordering
//! ties are broken by the original message order.

use std::cmp::Ordering;

/// Default number of trailing turns compaction never drops.
pub const DEFAULT_MIN_KEEP_TURNS: usize = 3;

/// Importance added to a pinned fact so it outranks every unpinned one.
///
/// Added rather than clamped: a floor of `score.max(FLOOR)` would erase the
/// recency and source ordering *between* pinned facts.
pub const PINNED_IMPORTANCE_FLOOR: f32 = 100.0;

/// Extra importance granted by [`ContextNotes::touch_fact`].
pub const TOUCH_IMPORTANCE_BOOST: f32 = 0.15;

/// Hard bound on the rolling summary, in bytes.
pub const SUMMARY_MAX_BYTES: usize = 8 * 1024;

/// Characters of a dropped message kept in the summary digest.
pub const DIGEST_PREVIEW_CHARS: usize = 80;

/// Approximate token count for a text: one token per four bytes, rounded up.
///
/// The design uses this cheap estimate everywhere; rounding up keeps short
/// messages from costing zero tokens.
pub fn approx_tokens(text: &str) -> usize {
    (text.len() + 3) / 4
}

/// Where a pinned fact came from. The variant order is the trust order used by
/// [`FactSource::weight`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FactSource {
    /// The user said it directly.
    UserAsserted,
    /// A tool returned it.
    ToolResult,
    /// The model inferred it.
    ModelInferred,
}

impl FactSource {
    /// Source weight added to a fact's importance score.
    pub fn weight(self) -> f32 {
        match self {
            FactSource::UserAsserted => 0.30,
            FactSource::ToolResult => 0.20,
            FactSource::ModelInferred => 0.10,
        }
    }

    /// Stable short name for prompts and logs.
    pub fn as_str(self) -> &'static str {
        match self {
            FactSource::UserAsserted => "user-asserted",
            FactSource::ToolResult => "tool-result",
            FactSource::ModelInferred => "model-inferred",
        }
    }
}

/// A fact worth carrying across compactions.
#[derive(Debug, Clone, PartialEq)]
pub struct PinnedFact {
    /// The fact, as prose.
    pub text: String,
    /// Who established it.
    pub source: FactSource,
    /// References (claim ids, spans, URLs) that justify it.
    pub evidence: Vec<String>,
    /// Base importance in `[0, 1]`, before source weight and recency.
    pub importance: f32,
    /// Whether the fact may never be dropped by compaction.
    pub pinned: bool,
    /// Turn the fact was last used in.
    pub last_used_turn: u64,
}

/// A question the model has asked and not yet answered.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpenJob {
    /// Stable id the arrival handler attaches a result to.
    pub job_id: String,
    /// The question, kept verbatim while the job is open.
    pub question: String,
    /// Turn the job was accepted at.
    pub accepted_at: u64,
    /// What kind of result is expected, when known.
    pub expected_kind: Option<String>,
    /// Whether the job is pinned in the rendered prefix.
    pub pinned: bool,
}

/// Speaker of a message.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Role {
    /// Policy or system rule.
    System,
    /// The user.
    User,
    /// The model.
    Assistant,
    /// A tool result.
    Tool,
}

impl Role {
    /// Stable short name for the summary digest and the rendered prefix.
    pub fn as_str(self) -> &'static str {
        match self {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
            Role::Tool => "tool",
        }
    }
}

/// One message in the conversation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Message {
    /// Who spoke.
    pub role: Role,
    /// What was said.
    pub text: String,
    /// Conversation turn the message belongs to.
    pub turn: u64,
}

/// Structured conversation state, compacted by importance.
#[derive(Debug, Clone, PartialEq)]
pub struct ContextNotes {
    /// Rolling prose digest of everything compaction has dropped.
    pub summary: String,
    /// Questions still waiting for an answer.
    pub open_jobs: Vec<OpenJob>,
    /// Facts carried across compactions.
    pub pinned_facts: Vec<PinnedFact>,
    /// Number of trailing turns compaction always keeps.
    pub min_keep_turns: usize,
}

impl Default for ContextNotes {
    fn default() -> Self {
        Self {
            summary: String::new(),
            open_jobs: Vec::new(),
            pinned_facts: Vec::new(),
            min_keep_turns: DEFAULT_MIN_KEEP_TURNS,
        }
    }
}

impl ContextNotes {
    /// Empty notes with [`DEFAULT_MIN_KEEP_TURNS`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a fact, merging it into an existing one with the same normalized text.
    ///
    /// On merge the higher importance wins, evidence is unioned, `pinned` is
    /// kept if either copy had it, the later `last_used_turn` survives, and the
    /// stronger source is kept.
    pub fn pin_fact(&mut self, fact: PinnedFact) {
        let key = normalize_fact_text(&fact.text);
        if let Some(index) = self
            .pinned_facts
            .iter()
            .position(|existing| normalize_fact_text(&existing.text) == key)
        {
            let existing = &mut self.pinned_facts[index];
            existing.importance = existing.importance.max(fact.importance);
            existing.pinned |= fact.pinned;
            existing.last_used_turn = existing.last_used_turn.max(fact.last_used_turn);
            if fact.source.weight() > existing.source.weight() {
                existing.source = fact.source;
            }
            for evidence in fact.evidence {
                if !existing.evidence.contains(&evidence) {
                    existing.evidence.push(evidence);
                }
            }
            return;
        }
        self.pinned_facts.push(fact);
    }

    /// Record that a fact was used at `turn`: boost importance, move recency.
    ///
    /// Out-of-range indices are ignored; callers may hold stale indices.
    pub fn touch_fact(&mut self, index: usize, turn: u64) {
        if let Some(fact) = self.pinned_facts.get_mut(index) {
            fact.importance =
                (sanitize_importance(fact.importance) + TOUCH_IMPORTANCE_BOOST).min(1.0);
            fact.last_used_turn = fact.last_used_turn.max(turn);
        }
    }

    /// Score a fact for compaction ordering.
    ///
    /// `base importance + source weight + recency`, where recency decays as
    /// `1 / (1 + age in turns)`. Pinned facts add [`PINNED_IMPORTANCE_FLOOR`].
    pub fn importance_score(&self, fact: &PinnedFact, now_turn: u64) -> f32 {
        let age = now_turn.saturating_sub(fact.last_used_turn);
        let recency = 1.0 / (1.0 + age as f32);
        let mut score = sanitize_importance(fact.importance) + fact.source.weight() + recency;
        if fact.pinned {
            score += PINNED_IMPORTANCE_FLOOR;
        }
        score
    }

    /// Compact `messages` to `budget_tokens` and append everything dropped to
    /// the summary digest.
    ///
    /// Kept, always, regardless of budget:
    /// 1. every `System` message (pinned by role),
    /// 2. every message in the last `min_keep_turns` turns,
    /// 3. every message whose turn is a pinned fact's `last_used_turn` or an
    ///    open job's `accepted_at`.
    ///
    /// The remaining budget goes to the highest-scoring older messages, and
    /// messages are returned in their original order. Deterministic: stable
    /// sort, ties keep original order, no randomness.
    pub fn compact(
        &mut self,
        messages: &[Message],
        budget_tokens: usize,
        now_turn: u64,
    ) -> Vec<Message> {
        let mut kept = vec![false; messages.len()];
        let mut used_tokens = 0usize;

        // 1. The policy prefix is pinned by role.
        for (index, message) in messages.iter().enumerate() {
            if message.role == Role::System {
                kept[index] = true;
                used_tokens = used_tokens.saturating_add(approx_tokens(&message.text));
            }
        }

        // 2. The last `min_keep_turns` turns are kept verbatim.
        if self.min_keep_turns > 0 {
            if let Some(latest_turn) = messages.iter().map(|message| message.turn).max() {
                let keep_from = latest_turn.saturating_sub(self.min_keep_turns as u64 - 1);
                for (index, message) in messages.iter().enumerate() {
                    if !kept[index] && message.turn >= keep_from {
                        kept[index] = true;
                        used_tokens = used_tokens.saturating_add(approx_tokens(&message.text));
                    }
                }
            }
        }

        // 3. A pending job's question and a pinned fact's turn are never dropped.
        let protected_turns = self.protected_turns();
        if !protected_turns.is_empty() {
            for (index, message) in messages.iter().enumerate() {
                if !kept[index] && protected_turns.binary_search(&message.turn).is_ok() {
                    kept[index] = true;
                    used_tokens = used_tokens.saturating_add(approx_tokens(&message.text));
                }
            }
        }

        // 4. Fill what is left with the highest-scoring older messages. The
        //    sort is stable, so equal scores keep the original message order.
        let mut candidates: Vec<(usize, f32)> = messages
            .iter()
            .enumerate()
            .filter(|(index, _)| !kept[*index])
            .map(|(index, message)| (index, message_score(message, now_turn)))
            .collect();
        candidates.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
        for (index, _) in candidates {
            let cost = approx_tokens(&messages[index].text);
            if used_tokens.saturating_add(cost) <= budget_tokens {
                kept[index] = true;
                used_tokens = used_tokens.saturating_add(cost);
            }
        }

        // 5. Split, and digest everything dropped into the rolling summary.
        let mut out = Vec::with_capacity(messages.len());
        for (index, message) in messages.iter().enumerate() {
            if kept[index] {
                out.push(message.clone());
            } else {
                self.summary.push_str(&digest_line(message));
                self.summary.push('\n');
            }
        }
        self.truncate_summary();
        out
    }

    /// Render the summary, pinned facts and open jobs as a compact prompt block.
    ///
    /// This is the milestone-2 hook: prepend the result to the next prompt
    /// after [`ContextNotes::compact`] has run.
    pub fn render_prompt_prefix(&self) -> String {
        let mut out = String::from("[context notes]\n");
        if !self.summary.is_empty() {
            out.push_str("summary:\n");
            out.push_str(&self.summary);
            if !self.summary.ends_with('\n') {
                out.push('\n');
            }
        }
        if !self.pinned_facts.is_empty() {
            out.push_str("pinned facts:\n");
            for fact in &self.pinned_facts {
                out.push_str(&format!("- ({}", fact.source.as_str()));
                if fact.pinned {
                    out.push_str(", pinned");
                }
                out.push_str(&format!(") {}", fact.text));
                if !fact.evidence.is_empty() {
                    out.push_str(&format!(" [evidence: {}]", fact.evidence.join(", ")));
                }
                out.push('\n');
            }
        }
        if !self.open_jobs.is_empty() {
            out.push_str("open jobs:\n");
            for job in &self.open_jobs {
                out.push_str(&format!(
                    "- {}: {} (accepted turn {}",
                    job.job_id, job.question, job.accepted_at
                ));
                if let Some(kind) = &job.expected_kind {
                    out.push_str(&format!(", expected: {kind}"));
                }
                if job.pinned {
                    out.push_str(", pinned");
                }
                out.push_str(")\n");
            }
        }
        out
    }

    /// Turns that may not be summarised away: pinned facts' last use and every
    /// open job's acceptance turn. Sorted and deduped for binary search.
    fn protected_turns(&self) -> Vec<u64> {
        let mut turns: Vec<u64> = self
            .pinned_facts
            .iter()
            .filter(|fact| fact.pinned)
            .map(|fact| fact.last_used_turn)
            .chain(self.open_jobs.iter().map(|job| job.accepted_at))
            .collect();
        turns.sort_unstable();
        turns.dedup();
        turns
    }

    /// Keep the summary under [`SUMMARY_MAX_BYTES`] by dropping the oldest
    /// whole digest lines.
    fn truncate_summary(&mut self) {
        const ELISION: &str = "[... older notes elided ...]\n";
        if self.summary.len() <= SUMMARY_MAX_BYTES {
            return;
        }
        let keep = SUMMARY_MAX_BYTES.saturating_sub(ELISION.len());
        let mut start = self.summary.len().saturating_sub(keep);
        while start < self.summary.len() && !self.summary.is_char_boundary(start) {
            start += 1;
        }
        if let Some(newline) = self.summary[start..].find('\n') {
            start += newline + 1;
        }
        let tail = self.summary[start..].to_string();
        self.summary = format!("{ELISION}{tail}");
        debug_assert!(self.summary.len() <= SUMMARY_MAX_BYTES);
    }
}

/// Normalize fact text for dedupe: lowercase, collapsed whitespace, no edge
/// punctuation. Two facts that differ only in formatting merge.
fn normalize_fact_text(text: &str) -> String {
    text.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
        .trim_matches(|c: char| c.is_ascii_punctuation() || c.is_whitespace())
        .to_string()
}

/// Importance as a finite value in `[0, 1]`; NaN and infinity become 0.
fn sanitize_importance(importance: f32) -> f32 {
    if importance.is_finite() {
        importance.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Score an older message for the remaining budget: recency plus role weight.
fn message_score(message: &Message, now_turn: u64) -> f32 {
    let age = now_turn.saturating_sub(message.turn);
    let recency = 1.0 / (1.0 + age as f32);
    let role_weight = match message.role {
        Role::User => 0.40,
        Role::Assistant => 0.30,
        Role::Tool => 0.20,
        Role::System => 0.10,
    };
    recency + role_weight
}

/// One summary line: `turn N role: first 80 chars`, single line.
fn digest_line(message: &Message) -> String {
    let collapsed = message
        .text
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    let preview: String = collapsed.chars().take(DIGEST_PREVIEW_CHARS).collect();
    format!(
        "turn {} {}: {}",
        message.turn,
        message.role.as_str(),
        preview
    )
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn message(role: Role, text: &str, turn: u64) -> Message {
        Message {
            role,
            text: text.to_string(),
            turn,
        }
    }

    fn fact(
        text: &str,
        source: FactSource,
        importance: f32,
        pinned: bool,
        last_used_turn: u64,
    ) -> PinnedFact {
        PinnedFact {
            text: text.to_string(),
            source,
            evidence: Vec::new(),
            importance,
            pinned,
            last_used_turn,
        }
    }

    #[test]
    fn test_system_messages_are_pinned_by_role() {
        let mut notes = ContextNotes::new();
        notes.min_keep_turns = 0;
        let messages = vec![
            message(Role::System, "policy prefix", 0),
            message(Role::User, "a user turn", 1),
            message(Role::Assistant, "an assistant turn", 2),
        ];

        let kept = notes.compact(&messages, 0, 2);

        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].role, Role::System);
        assert!(notes.summary.contains("turn 1 user"));
        assert!(notes.summary.contains("turn 2 assistant"));
    }

    #[test]
    fn test_pinned_fact_turn_survives_budget_pressure() {
        let mut notes = ContextNotes::new();
        notes.min_keep_turns = 1;
        notes.pin_fact(fact(
            "deploy target is staging",
            FactSource::UserAsserted,
            0.9,
            true,
            1,
        ));
        let filler = "filler ".repeat(30);
        let messages = vec![
            message(Role::System, "sys", 0),
            message(Role::User, "we deploy to staging", 1),
            message(Role::User, &filler, 2),
            message(Role::User, "latest", 5),
        ];

        let kept = notes.compact(&messages, 0, 5);

        let turns: Vec<u64> = kept.iter().map(|m| m.turn).collect();
        assert!(
            turns.contains(&1),
            "pinned fact turn was dropped: {turns:?}"
        );
        assert!(turns.contains(&5), "recent turn was dropped: {turns:?}");
        assert!(!turns.contains(&2), "filler should not fit: {turns:?}");
        assert!(notes.summary.contains("turn 2 user"));
    }

    #[test]
    fn test_unpinned_fact_turn_is_not_protected() {
        let mut notes = ContextNotes::new();
        notes.min_keep_turns = 1;
        notes.pin_fact(fact(
            "unconfirmed guess",
            FactSource::ModelInferred,
            0.2,
            false,
            1,
        ));
        let messages = vec![
            message(Role::User, "guess turn", 1),
            message(Role::User, "latest", 5),
        ];

        let kept = notes.compact(&messages, 0, 5);

        let turns: Vec<u64> = kept.iter().map(|m| m.turn).collect();
        assert_eq!(turns, vec![5]);
        assert!(notes.summary.contains("turn 1 user"));
    }

    #[test]
    fn test_open_job_turn_survives_budget_pressure() {
        let mut notes = ContextNotes::new();
        notes.min_keep_turns = 1;
        notes.open_jobs.push(OpenJob {
            job_id: "job-1".to_string(),
            question: "which branch is the release cut from?".to_string(),
            accepted_at: 2,
            expected_kind: Some("git".to_string()),
            pinned: false,
        });
        let messages = vec![
            message(Role::System, "sys", 0),
            message(Role::User, "unrelated older turn", 1),
            message(Role::User, "which branch is the release cut from?", 2),
            message(Role::User, "latest", 5),
        ];

        let kept = notes.compact(&messages, 0, 5);

        let turns: Vec<u64> = kept.iter().map(|m| m.turn).collect();
        assert!(turns.contains(&2), "open job turn was dropped: {turns:?}");
        assert!(!turns.contains(&1));
    }

    #[test]
    fn test_recency_ordering_fills_budget_newest_first() {
        let mut notes = ContextNotes::new();
        notes.min_keep_turns = 1;
        let messages = vec![
            message(Role::System, "sys", 0),
            message(Role::User, "old message", 1),
            message(Role::User, "mid message", 2),
            message(Role::User, "new message", 3),
        ];

        // Mandatory: system (1 token) + turn 3 (3 tokens) = 4. Budget 7 leaves
        // room for exactly one 3-token candidate, and turn 2 scores higher.
        let kept = notes.compact(&messages, 7, 3);

        let turns: Vec<u64> = kept.iter().map(|m| m.turn).collect();
        assert_eq!(turns, vec![0, 2, 3]);
        assert!(notes.summary.contains("turn 1 user"));
    }

    #[test]
    fn test_importance_monotonicity() {
        let notes = ContextNotes::new();
        let now = 10;

        let pinned = fact("pinned", FactSource::ModelInferred, 0.1, true, 1);
        let unpinned = fact("unpinned", FactSource::UserAsserted, 0.9, false, 9);
        assert!(
            notes.importance_score(&pinned, now) > notes.importance_score(&unpinned, now),
            "pinned must outrank unpinned"
        );

        let newer = fact("newer", FactSource::ToolResult, 0.5, false, 9);
        let older = fact("older", FactSource::ToolResult, 0.5, false, 1);
        assert!(
            notes.importance_score(&newer, now) > notes.importance_score(&older, now),
            "newer must outrank older"
        );

        let user = fact("user", FactSource::UserAsserted, 0.5, false, 5);
        let tool = fact("tool", FactSource::ToolResult, 0.5, false, 5);
        let model = fact("model", FactSource::ModelInferred, 0.5, false, 5);
        let user_score = notes.importance_score(&user, now);
        let tool_score = notes.importance_score(&tool, now);
        let model_score = notes.importance_score(&model, now);
        assert!(user_score > tool_score, "UserAsserted > ToolResult");
        assert!(tool_score > model_score, "ToolResult > ModelInferred");
    }

    #[test]
    fn test_compaction_is_deterministic() {
        let build_notes = || {
            let mut notes = ContextNotes::new();
            notes.min_keep_turns = 1;
            notes.pin_fact(fact("keep me", FactSource::UserAsserted, 0.8, true, 1));
            notes
        };
        let messages = vec![
            message(Role::System, "sys", 0),
            message(Role::User, "aaaa", 2),
            message(Role::User, "bbbb", 2),
            message(Role::User, "latest", 5),
        ];

        let mut first = build_notes();
        let mut second = build_notes();
        let kept_first = first.compact(&messages, 4, 5);
        let kept_second = second.compact(&messages, 4, 5);

        assert_eq!(kept_first, kept_second);
        assert_eq!(first.summary, second.summary);
        // Equal scores: the stable sort keeps the earlier message.
        assert!(kept_first.iter().any(|m| m.text == "aaaa"));
        assert!(!kept_first.iter().any(|m| m.text == "bbbb"));
    }

    #[test]
    fn test_summary_is_bounded() {
        let mut notes = ContextNotes::new();
        notes.min_keep_turns = 1;
        let long = "x".repeat(200);

        for batch in 0..2u64 {
            let messages: Vec<Message> = (0..400u64)
                .map(|i| {
                    let turn = batch * 400 + i;
                    message(Role::Assistant, &long, turn)
                })
                .collect();
            notes.compact(&messages, 4, batch * 400 + 400);
        }

        assert!(
            notes.summary.len() <= SUMMARY_MAX_BYTES,
            "summary grew to {} bytes",
            notes.summary.len()
        );
        assert!(notes.summary.contains("turn 798 assistant"));
    }

    #[test]
    fn test_render_contains_pinned_facts_and_jobs() {
        let mut notes = ContextNotes::new();
        notes.pin_fact(PinnedFact {
            text: "the API base is https://example.test".to_string(),
            source: FactSource::UserAsserted,
            evidence: vec!["claim-42".to_string()],
            importance: 0.9,
            pinned: true,
            last_used_turn: 3,
        });
        notes.open_jobs.push(OpenJob {
            job_id: "job-7".to_string(),
            question: "which branch?".to_string(),
            accepted_at: 4,
            expected_kind: Some("git".to_string()),
            pinned: true,
        });
        notes.summary.push_str("turn 1 user: earlier.\n");

        let rendered = notes.render_prompt_prefix();

        assert!(rendered.contains("the API base is https://example.test"));
        assert!(rendered.contains("user-asserted"));
        assert!(rendered.contains("claim-42"));
        assert!(rendered.contains("job-7"));
        assert!(rendered.contains("which branch?"));
        assert!(rendered.contains("expected: git"));
        assert!(rendered.contains("earlier."));
    }

    #[test]
    fn test_pin_fact_dedupes_by_normalized_text() {
        let mut notes = ContextNotes::new();
        let mut first = fact(
            "Deploy target is staging.",
            FactSource::ToolResult,
            0.4,
            false,
            1,
        );
        first.evidence.push("span-a".to_string());
        notes.pin_fact(first);

        let mut second = fact(
            "deploy   target IS staging",
            FactSource::UserAsserted,
            0.8,
            true,
            4,
        );
        second.evidence.push("span-b".to_string());
        second.evidence.push("span-a".to_string());
        notes.pin_fact(second);

        assert_eq!(notes.pinned_facts.len(), 1);
        let merged = &notes.pinned_facts[0];
        assert_eq!(merged.importance, 0.8);
        assert!(merged.pinned);
        assert_eq!(merged.last_used_turn, 4);
        assert_eq!(merged.source, FactSource::UserAsserted);
        assert_eq!(merged.evidence, vec!["span-a", "span-b"]);
    }

    #[test]
    fn test_touch_fact_boosts_importance_and_turn() {
        let mut notes = ContextNotes::new();
        notes.pin_fact(fact("a fact", FactSource::UserAsserted, 0.5, true, 1));

        notes.touch_fact(0, 7);

        assert!(notes.pinned_facts[0].importance > 0.5);
        assert_eq!(notes.pinned_facts[0].last_used_turn, 7);
        // Stale indices must not panic.
        notes.touch_fact(99, 9);
    }
}
