//! Streaming training-data loading and chat-template rendering.
//!
//! # Accepted input
//!
//! A dataset is one file. [`DataFormat::Auto`] picks the format from the file
//! extension:
//!
//! | Extension          | Format |
//! |--------------------|--------|
//! | `.txt`, `.text`, anything else | [`DataFormat::Text`] — the whole file is one example |
//! | `.jsonl`, `.json`  | [`DataFormat::Jsonl`] — one JSON object per line |
//! | `.zst`, `.zstd`    | refused: decompress first with `zstd -dc` |
//!
//! zstd is deliberately not a dependency: a compressed path is refused with a
//! message that names the command to run, and zstd-compressed bytes are also
//! detected by their magic number so a mislabelled file cannot slip through.
//!
//! # JSONL shapes
//!
//! Raw text, one document per line:
//!
//! ```json
//! {"text": "The quick brown fox.", "source": "book-1", "licence": "public-domain", "redacted": false}
//! ```
//!
//! A chat example:
//!
//! ```json
//! {"messages": [{"role": "system", "content": "Be terse."},
//!               {"role": "user", "content": "Hi"},
//!               {"role": "assistant", "content": "Hello."}],
//!  "tools": [{"type": "function", "function": {"name": "now", "parameters": {"type": "object"}}}],
//!  "reasoning": "The user greeted me, so I greet back.",
//!  "source": "synthetic", "licence": "cc-by-4.0", "redacted": true}
//! ```
//!
//! A line must carry exactly one of `text` or `messages`. `tools` and
//! `reasoning` are only valid with `messages`. Message objects accept
//! `role` (required), `content` (string or null), `name`, `tool_calls` and
//! `tool_call_id`; `tool_calls` is either an array of
//! `{"name", "arguments"}` objects or the OpenAI form
//! `[{"id", "type": "function", "function": {"name", "arguments"}}]`.
//! `arguments` may be a JSON object or a JSON-encoded string.
//!
//! `source`, `licence` (alias `license`) and `redacted` are optional on every
//! example. With [`DatasetOptions::require_provenance`] the first example that
//! is missing any of them aborts the run with the line number and the field
//! name. Without it the missing fields are counted in [`DatasetStats`] and the
//! caller reports them once at the end.
//!
//! # Rendering
//!
//! [`TrainingExample::render`] turns an example into the text that is tokenised
//! with `HfTokenizer::encode_raw`, exactly as the previous whole-file path did.
//! [`TrainingExample::Text`] is returned unchanged for every template, so a
//! `.txt` corpus tokenises byte-for-byte as before.
//!
//! [`ChatTemplate::Gemma`] uses the Gemma 2/3 turn format:
//!
//! ```text
//! <start_of_turn>user
//! ...<end_of_turn>
//! <start_of_turn>model
//! ...<end_of_turn>
//! ```
//!
//! A leading `system` message is folded into the first user turn (Gemma has no
//! system role). Tool definitions are appended to that same user turn inside
//! `<tools>...</tools>`. Tool calls are rendered inside the model turn as
//! `<tool_call>{...}</tool_call>`, and `tool` messages become user turns
//! prefixed with `Tool response:`. Gemma has no reasoning channel, so
//! `reasoning` is dropped for this template.
//!
//! [`ChatTemplate::Qwen`] uses ChatML:
//!
//! ```text
//! <|im_start|>system
//! ...<|im_end|>
//! <|im_start|>user
//! ...<|im_end|>
//! <|im_start|>assistant
//! ...<|im_end|>
//! ```
//!
//! Tool definitions go in the system turn between `<tools>` and `</tools>`;
//! tool calls go in the assistant turn as
//! `<tool_call>{"name": ..., "arguments": ...}</tool_call>`. `reasoning` is
//! rendered at the start of the last assistant turn as
//! ` thinking...</think>`.
//!
//! [`ChatTemplate::Lfm`] is the LFM2/LFM2.5 format: the same ChatML turns,
//! preceded by the `<|startoftext|>` BOS token, with tool definitions in the
//! system turn as `List of tools: [...]`, tool calls wrapped in
//! `<|tool_call_start|>[...]<|tool_call_end|>`, and reasoning in
//! ` thinking...</think>`. LFM carries reasoning, so it is rendered.
//!
//! [`ChatTemplate::Plain`] is a debugging format with one `role: content` line
//! per message, plus `tools: ...`, `tool_calls: ...` and `reasoning: ...`
//! lines. It renders every field.
//!
//! [`ChatTemplate::Agentic`] is the v2 FerrisRes loop template. The first
//! `system` message becomes `<system>` with the agent speaking as
//! `identity> persona`; every later `system` is also `<system>`; a `user`
//! message becomes `<user>` with the principal speaking as
//! `identity> request`; assistant turns are `<step>` and never carry an
//! identity. `<plan>` is reserved for plans. See
//! `docs/design/principal-identity.md` for the grammar and the golden fixture
//! that is the train/eval contract.
//!
//! JSON is emitted by `serde_json`, whose object maps are sorted, so the tool
//! blocks are byte-stable across runs.
//!
//! # Streaming
//!
//! [`DatasetIter`] owns a [`BufReader`] and one reusable line buffer. It never
//! reads more than one line ahead, so a 10 GB `.jsonl` corpus is not loaded
//! into RAM. [`DatasetStats::bytes_read`] exposes the number of bytes consumed
//! so callers (and tests) can prove that the first example is produced long
//! before the file is exhausted. `.txt` input is inherently one example and is
//! read in full once.
//!
//! # Not supported
//!
//! - zstd input (decompress with `zstd -dc` first).
//! - Multimodal message content (arrays of image/audio parts); `content` must
//!   be a string or null.
//! - Loss masking: rendering produces one flat token stream, so the trainer
//!   cannot mask prompt tokens or train only on assistant turns.

use std::fmt;
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::str::FromStr;

use serde::{Deserialize, Deserializer, Serialize};

/// Magic number at the start of every zstd frame.
const ZSTD_MAGIC: [u8; 4] = [0x28, 0xB5, 0x2F, 0xFD];

// ---------------------------------------------------------------------------
// Formats
// ---------------------------------------------------------------------------

/// How a dataset file is interpreted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DataFormat {
    /// Choose by file extension (see the module docs).
    #[default]
    Auto,
    /// The whole file is a single [`TrainingExample::Text`].
    Text,
    /// One JSON object per line.
    Jsonl,
    /// Little-endian `u16` token ids, as written by `corpus build` under
    /// `shards/`. No tokenizer is applied: the caller supplies the vocabulary
    /// the ids were produced with.
    Tokens,
}

impl DataFormat {
    /// Resolve [`DataFormat::Auto`] against a path.
    ///
    /// `.jsonl`/`.json` are JSONL, `.zst`/`.zstd` are refused, and everything
    /// else (including `.txt` and extension-less paths) is raw text so that
    /// existing `--data corpus.txt` invocations keep working.
    pub fn resolve(self, path: &Path) -> Result<DataFormat, DatasetError> {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();

        // Compressed input is refused regardless of the requested format.
        if ext == "zst" || ext == "zstd" {
            return Err(DatasetError::CompressedInput {
                path: path.to_path_buf(),
            });
        }

        match self {
            DataFormat::Auto => match ext.as_str() {
                "jsonl" | "json" => Ok(DataFormat::Jsonl),
                "bin" => Ok(DataFormat::Tokens),
                _ => Ok(DataFormat::Text),
            },
            other => Ok(other),
        }
    }

    /// Stable name used in logs and error messages.
    pub fn as_str(self) -> &'static str {
        match self {
            DataFormat::Auto => "auto",
            DataFormat::Text => "text",
            DataFormat::Jsonl => "jsonl",
            DataFormat::Tokens => "tokens",
        }
    }
}

impl FromStr for DataFormat {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "auto" => Ok(DataFormat::Auto),
            "text" | "txt" | "raw" => Ok(DataFormat::Text),
            "jsonl" => Ok(DataFormat::Jsonl),
            "tokens" | "bin" | "packed" => Ok(DataFormat::Tokens),
            other => Err(format!(
                "unknown data format `{}`; expected one of: auto, text, jsonl, tokens",
                other
            )),
        }
    }
}

/// Chat template used to render [`TrainingExample::Chat`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ChatTemplate {
    /// Gemma 2/3 `<start_of_turn>` / `<end_of_turn>` turns.
    #[default]
    Gemma,
    /// Qwen ChatML: `<|im_start|>` / `<|im_end|>`.
    Qwen,
    /// LFM2/LFM2.5: `<|startoftext|>` plus ChatML, LFM tool tokens.
    Lfm,
    /// FerrisRes agentic loop v2: `<system>` / `<user>` / `<step>` turns plus
    /// `<plan>` / `<done>` / `<reasoning>` / `<concept>` / `<quarantine>`
    /// control tokens, with `nick!roles@project` identity lines.
    Agentic,
    /// `role: content` lines, for inspection and raw-text corpora.
    Plain,
}

impl ChatTemplate {
    /// Stable name used in logs and error messages.
    pub fn as_str(self) -> &'static str {
        match self {
            ChatTemplate::Gemma => "gemma",
            ChatTemplate::Qwen => "qwen",
            ChatTemplate::Lfm => "lfm",
            ChatTemplate::Agentic => "agentic",
            ChatTemplate::Plain => "plain",
        }
    }

    /// Whether this template has a channel for [`TrainingExample::Chat`]'s
    /// `reasoning` field.
    ///
    /// Qwen and LFM render it as ` thinking...</think>`; Agentic uses
    /// `<reasoning>...</reasoning>`. Plain renders a `reasoning:` line. Gemma
    /// 2/3 has no reasoning channel and drops it.
    pub fn renders_reasoning(self) -> bool {
        !matches!(self, ChatTemplate::Gemma)
    }
}

impl FromStr for ChatTemplate {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "gemma" => Ok(ChatTemplate::Gemma),
            "qwen" => Ok(ChatTemplate::Qwen),
            "lfm" => Ok(ChatTemplate::Lfm),
            "agentic" => Ok(ChatTemplate::Agentic),
            "plain" => Ok(ChatTemplate::Plain),
            other => Err(format!(
                "unknown chat template `{}`; expected one of: gemma, qwen, lfm, agentic, plain",
                other
            )),
        }
    }
}

// ---------------------------------------------------------------------------
// Examples
// ---------------------------------------------------------------------------

/// One message of a chat example.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Message {
    /// `system`, `user`, `assistant`, `tool`, or a provider-specific role.
    pub role: String,
    /// Text content. JSON `null` and a missing field both become `""`.
    #[serde(default, deserialize_with = "string_or_null")]
    pub content: String,
    /// Optional function name, used by some tool-call datasets.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Tool calls requested by an assistant message.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<serde_json::Value>,
    /// Identifier of the tool call this `tool` message answers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

impl Message {
    /// Convenience constructor for tests and callers.
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
            name: None,
            tool_calls: None,
            tool_call_id: None,
        }
    }
}

/// A role a principal or an agent may hold.
///
/// The vocabulary is closed: the runtime owns grants, so the prompt may name a
/// role but never invents one. The declaration order is the canonical display
/// order used by [`Identity::render`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Role {
    /// Ordinary member of the project.
    Member,
    /// May approve a change proposed by another principal.
    Approver,
    /// Administrative authority within the project.
    Admin,
    /// A service identity rather than a human principal.
    Service,
}

impl Role {
    /// Every role, in canonical display order.
    pub const ALL: [Role; 4] = [Role::Member, Role::Approver, Role::Admin, Role::Service];

    /// Stable name used in the rendered identity and in error messages.
    pub fn as_str(self) -> &'static str {
        match self {
            Role::Member => "member",
            Role::Approver => "approver",
            Role::Admin => "admin",
            Role::Service => "service",
        }
    }
}

impl fmt::Display for Role {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Role {
    type Err = IdentityParseError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "member" => Ok(Role::Member),
            "approver" => Ok(Role::Approver),
            "admin" => Ok(Role::Admin),
            "service" => Ok(Role::Service),
            other => Err(IdentityParseError {
                input: other.to_string(),
                reason: format!(
                    "unknown role `{other}`; expected one of: member, approver, admin, service"
                ),
            }),
        }
    }
}

/// The speaker of one turn: `nick!roles@project`.
///
/// This is the v2 principal-identity grammar. The nick and the project match
/// `[a-z0-9][a-z0-9._-]*`; roles are one or more of [`Role`] joined with `+`,
/// and are always rendered in canonical (declaration) order. Parsing accepts
/// any role order but rejects duplicates, because a repeated role is a corpus
/// defect, not a second grant.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Identity {
    nick: String,
    roles: Vec<Role>,
    project: String,
}

/// The nick used for the model's own identity by default.
pub const DEFAULT_AGENT_NICK: &str = "ferrisres";

impl Identity {
    /// Build an identity, validating the nick and project and normalising the
    /// roles into canonical order.
    pub fn new(
        nick: impl Into<String>,
        roles: impl IntoIterator<Item = Role>,
        project: impl Into<String>,
    ) -> Result<Self, IdentityParseError> {
        let nick = nick.into();
        let project = project.into();
        validate_component("nick", &nick, &format!("{nick}!x@{project}"))?;
        validate_component("project", &project, &format!("{nick}!member@{project}"))?;

        let mut roles: Vec<Role> = roles.into_iter().collect();
        if roles.is_empty() {
            return Err(IdentityParseError {
                input: format!("{nick}!@{project}"),
                reason: "an identity needs at least one role".to_string(),
            });
        }
        roles.sort();
        for pair in roles.windows(2) {
            if pair[0] == pair[1] {
                return Err(IdentityParseError {
                    input: format!("{nick}!{}@{project}", render_roles(&roles)),
                    reason: format!("duplicate role `{}`", pair[0]),
                });
            }
        }
        Ok(Self {
            nick,
            roles,
            project,
        })
    }

    /// Parse `nick!roles@project`.
    ///
    /// The error names the offending component (nick, role or project) so a
    /// corpus builder can report the exact defect rather than a generic
    /// "invalid identity".
    pub fn parse(input: &str) -> Result<Self, IdentityParseError> {
        let structural = |reason: &str| IdentityParseError {
            input: input.to_string(),
            reason: reason.to_string(),
        };

        let (nick, rest) = input
            .split_once('!')
            .ok_or_else(|| structural("expected `nick!roles@project`"))?;
        if rest.contains('!') {
            return Err(structural("identity has more than one `!`"));
        }
        let (roles, project) = rest
            .split_once('@')
            .ok_or_else(|| structural("expected roles followed by `@project`"))?;
        if project.contains('@') {
            return Err(structural("identity has more than one `@`"));
        }

        validate_component("nick", nick, input)?;
        validate_component("project", project, input)?;

        if roles.is_empty() {
            return Err(IdentityParseError {
                input: input.to_string(),
                reason: "an identity needs at least one role".to_string(),
            });
        }
        let mut parsed = Vec::new();
        for name in roles.split('+') {
            let role = Role::from_str(name).map_err(|_| IdentityParseError {
                input: input.to_string(),
                reason: format!(
                    "unknown role `{name}`; expected one of: member, approver, admin, service"
                ),
            })?;
            if parsed.contains(&role) {
                return Err(IdentityParseError {
                    input: input.to_string(),
                    reason: format!("duplicate role `{name}`"),
                });
            }
            parsed.push(role);
        }
        parsed.sort();

        Ok(Self {
            nick: nick.to_string(),
            roles: parsed,
            project: project.to_string(),
        })
    }

    /// The model's default identity for a project: `ferrisres!service@<project>`.
    pub fn default_agent(project: &str) -> Result<Self, IdentityParseError> {
        Self::new(DEFAULT_AGENT_NICK, [Role::Service], project)
    }

    /// The nick, without roles or project.
    pub fn nick(&self) -> &str {
        &self.nick
    }

    /// The roles, in canonical display order.
    pub fn roles(&self) -> &[Role] {
        &self.roles
    }

    /// The project shard this identity acts in.
    pub fn project(&self) -> &str {
        &self.project
    }

    /// Whether this identity holds `role`.
    pub fn has_role(&self, role: Role) -> bool {
        self.roles.contains(&role)
    }

    /// Render back to `nick!roles@project` in canonical role order.
    pub fn render(&self) -> String {
        format!(
            "{}!{}@{}",
            self.nick,
            render_roles(&self.roles),
            self.project
        )
    }
}

impl fmt::Display for Identity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.render())
    }
}

impl Serialize for Identity {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        serializer.serialize_str(&self.render())
    }
}

impl<'de> Deserialize<'de> for Identity {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = String::deserialize(deserializer)?;
        Identity::parse(&raw).map_err(serde::de::Error::custom)
    }
}

/// A rejected [`Identity`], with the offending component named in `reason`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IdentityParseError {
    /// The input that failed to parse.
    pub input: String,
    /// What is wrong, naming the component and (for a role) the bad value.
    pub reason: String,
}

impl fmt::Display for IdentityParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "invalid identity `{}`: {}", self.input, self.reason)
    }
}

impl std::error::Error for IdentityParseError {}

fn render_roles(roles: &[Role]) -> String {
    roles
        .iter()
        .map(|role| role.as_str())
        .collect::<Vec<_>>()
        .join("+")
}

/// Validate one `[a-z0-9][a-z0-9._-]*` component and name it on failure.
fn validate_component(component: &str, value: &str, input: &str) -> Result<(), IdentityParseError> {
    let fail = |reason: String| {
        Err(IdentityParseError {
            input: input.to_string(),
            reason,
        })
    };

    let mut chars = value.chars();
    match chars.next() {
        None => return fail(format!("{component} is empty")),
        Some(c) if c.is_ascii_lowercase() || c.is_ascii_digit() => {}
        Some(c) => {
            return fail(format!(
                "{component} must start with a lowercase letter or digit, found `{c}`"
            ))
        }
    }
    if let Some(bad) = chars
        .find(|c| !(c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '.' | '_' | '-')))
    {
        return fail(format!(
            "{component} may only contain lowercase letters, digits, `.`, `_` and `-`, found `{bad}`"
        ));
    }
    Ok(())
}

/// Render one speaker turn as `nick!roles@project> content`.
///
/// The `>` and the single space are the utterance delimiter: the identity and
/// what the speaker says are one line, with IRC semantics. Empty content omits
/// the trailing space, so the line is `nick!roles@project>`.
///
/// [`Identity::render`] never includes the delimiter. The identity grammar and
/// the JSONL `agent`/`principal` values stay `nick!roles@project`; only a turn
/// that utters something carries `>`.
pub fn speaker_line(identity: &Identity, content: &str) -> String {
    if content.is_empty() {
        format!("{}>", identity.render())
    } else {
        format!("{}> {}", identity.render(), content)
    }
}

/// A single training example with optional provenance.
#[derive(Debug, Clone, PartialEq)]
pub enum TrainingExample {
    /// Raw text; rendered unchanged by every template.
    Text {
        text: String,
        source: Option<String>,
        licence: Option<String>,
        redacted: Option<bool>,
    },
    /// A chat conversation, optional tool definitions and optional reasoning.
    ///
    /// `agent` is the model's own identity and `principal` is the speaker of
    /// the user turns. Both are optional so existing JSONL still loads, but a
    /// missing identity is a v2 corpus defect, not a valid training shape: the
    /// renderer then emits `<system>`/`<user>` without an identity line.
    Chat {
        messages: Vec<Message>,
        tools: Option<serde_json::Value>,
        reasoning: Option<String>,
        agent: Option<Identity>,
        principal: Option<Identity>,
        source: Option<String>,
        licence: Option<String>,
        redacted: Option<bool>,
    },
}

impl TrainingExample {
    /// Raw-text example with no provenance.
    pub fn text(text: impl Into<String>) -> Self {
        TrainingExample::Text {
            text: text.into(),
            source: None,
            licence: None,
            redacted: None,
        }
    }

    /// Chat example with no tools, reasoning, identities or provenance.
    pub fn chat(messages: Vec<Message>) -> Self {
        TrainingExample::Chat {
            messages,
            tools: None,
            reasoning: None,
            agent: None,
            principal: None,
            source: None,
            licence: None,
            redacted: None,
        }
    }

    /// Provenance fields that are absent, in the order `source`, `licence`,
    /// `redacted`.
    pub fn missing_provenance(&self) -> Vec<&'static str> {
        let (source, licence, redacted) = match self {
            TrainingExample::Text {
                source,
                licence,
                redacted,
                ..
            } => (source, licence, redacted),
            TrainingExample::Chat {
                source,
                licence,
                redacted,
                ..
            } => (source, licence, redacted),
        };

        let mut missing = Vec::new();
        if source.is_none() {
            missing.push("source");
        }
        if licence.is_none() {
            missing.push("licence");
        }
        if redacted.is_none() {
            missing.push("redacted");
        }
        missing
    }

    /// Render this example into the tokeniser's input text.
    ///
    /// [`TrainingExample::Text`] is returned unchanged for every template.
    pub fn render(&self, template: ChatTemplate) -> String {
        match self {
            TrainingExample::Text { text, .. } => text.clone(),
            TrainingExample::Chat {
                messages,
                tools,
                reasoning,
                agent,
                principal,
                ..
            } => render_chat(
                template,
                messages,
                tools.as_ref(),
                reasoning.as_deref(),
                agent.as_ref(),
                principal.as_ref(),
            ),
        }
    }
}

/// Render a chat conversation as a *generation prompt*.
///
/// This is [`TrainingExample::Chat`]'s renderer minus the terminal sentinel:
/// the agentic template normally ends a complete example with `<done>`, but a
/// server prompt must stop after the final user/tool turn so the model can
/// produce the next `<step>`. Use [`TrainingExample::render`] for training
/// examples and this function for inference.
pub fn render_chat_prompt(
    template: ChatTemplate,
    messages: &[Message],
    tools: Option<&serde_json::Value>,
) -> String {
    render_chat_prompt_with_identity(template, messages, tools, None, None)
}

/// [`render_chat_prompt`] with a principal identity.
///
/// `agent` becomes the first line of the first `<system>` span and `principal`
/// the first line of every `<user>` span. Other templates ignore both: the
/// identity grammar is part of the agentic v2 contract only.
pub fn render_chat_prompt_with_identity(
    template: ChatTemplate,
    messages: &[Message],
    tools: Option<&serde_json::Value>,
    agent: Option<&Identity>,
    principal: Option<&Identity>,
) -> String {
    let mut prompt = render_chat(template, messages, tools, None, agent, principal);
    if template == ChatTemplate::Agentic {
        if let Some(stripped) = prompt.strip_suffix("<done>\n") {
            prompt.truncate(stripped.len());
        } else if let Some(stripped) = prompt.strip_suffix("<done>") {
            prompt.truncate(stripped.len());
        }
    }
    prompt
}

// ---------------------------------------------------------------------------
// Options, stats, errors
// ---------------------------------------------------------------------------

/// Loader options.
#[derive(Debug, Clone, Copy, Default)]
pub struct DatasetOptions {
    /// Abort at the first example that lacks `source`, `licence` or `redacted`.
    pub require_provenance: bool,
}

/// Counters accumulated while a dataset is streamed.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DatasetStats {
    /// Examples yielded so far.
    pub examples: u64,
    /// Examples whose `source` was absent (when provenance is not required).
    pub missing_source: u64,
    /// Examples whose `licence` was absent (when provenance is not required).
    pub missing_licence: u64,
    /// Examples whose `redacted` was absent (when provenance is not required).
    pub missing_redacted: u64,
    /// Bytes consumed from the file so far.
    pub bytes_read: u64,
}

impl DatasetStats {
    /// Total number of missing provenance fields counted.
    pub fn missing_total(&self) -> u64 {
        self.missing_source + self.missing_licence + self.missing_redacted
    }

    /// One-line report, or `None` when every example had full provenance.
    ///
    /// Callers log this once after the iterator is exhausted; the loader never
    /// logs per line.
    pub fn provenance_summary(&self) -> Option<String> {
        if self.missing_total() == 0 {
            return None;
        }
        Some(format!(
            "{} missing provenance field(s) across {} example(s): source={}, licence={}, redacted={}",
            self.missing_total(),
            self.examples,
            self.missing_source,
            self.missing_licence,
            self.missing_redacted
        ))
    }
}

/// Errors produced while loading a dataset.
#[derive(Debug)]
pub enum DatasetError {
    /// The file could not be opened or read.
    Io {
        path: PathBuf,
        line: Option<u64>,
        source: std::io::Error,
    },
    /// zstd input is not supported.
    CompressedInput { path: PathBuf },
    /// A JSONL line is not valid JSON.
    InvalidJson {
        line: u64,
        source: serde_json::Error,
    },
    /// A JSONL line is valid JSON but not a usable example.
    InvalidExample { line: u64, message: String },
    /// `--require-provenance` was set and a field is absent.
    MissingProvenance { line: u64, field: &'static str },
}

impl fmt::Display for DatasetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DatasetError::Io { path, line, source } => match line {
                Some(line) => {
                    write!(
                        f,
                        "line {}: failed to read {}: {}",
                        line,
                        path.display(),
                        source
                    )
                }
                None => write!(f, "failed to read {}: {}", path.display(), source),
            },
            DatasetError::CompressedInput { path } => {
                let suggestion = path.with_extension("");
                write!(
                    f,
                    "refusing zstd-compressed input `{}`: zstd input is not supported. \
                     Decompress it first, for example: zstd -dc `{}` > `{}`",
                    path.display(),
                    path.display(),
                    suggestion.display()
                )
            }
            DatasetError::InvalidJson { line, source } => {
                write!(f, "line {}: invalid JSON: {}", line, source)
            }
            DatasetError::InvalidExample { line, message } => {
                write!(f, "line {}: invalid example: {}", line, message)
            }
            DatasetError::MissingProvenance { line, field } => write!(
                f,
                "line {}: example is missing required provenance field `{}` \
                 (--require-provenance)",
                line, field
            ),
        }
    }
}

impl std::error::Error for DatasetError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            DatasetError::Io { source, .. } => Some(source),
            DatasetError::InvalidJson { source, .. } => Some(source),
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------
// Loading
// ---------------------------------------------------------------------------

/// Stream a dataset with default options.
///
/// The returned [`DatasetIter`] is the `impl Iterator<Item = Result<TrainingExample>>`;
/// it is a named type so callers can read [`DatasetIter::stats`] afterwards.
pub fn load_dataset(path: &Path, format: DataFormat) -> Result<DatasetIter, DatasetError> {
    load_dataset_with(path, format, &DatasetOptions::default())
}

/// Stream a dataset with explicit options.
pub fn load_dataset_with(
    path: &Path,
    format: DataFormat,
    options: &DatasetOptions,
) -> Result<DatasetIter, DatasetError> {
    let format = format.resolve(path)?;

    let mut file = File::open(path).map_err(|e| DatasetError::Io {
        path: path.to_path_buf(),
        line: None,
        source: e,
    })?;

    // Refuse zstd content even when the extension lies.
    let mut magic = [0u8; 4];
    let mut filled = 0usize;
    while filled < magic.len() {
        match file.read(&mut magic[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => {
                return Err(DatasetError::Io {
                    path: path.to_path_buf(),
                    line: None,
                    source: e,
                })
            }
        }
    }
    if filled == magic.len() && magic == ZSTD_MAGIC {
        return Err(DatasetError::CompressedInput {
            path: path.to_path_buf(),
        });
    }

    file.seek(SeekFrom::Start(0))
        .map_err(|e| DatasetError::Io {
            path: path.to_path_buf(),
            line: None,
            source: e,
        })?;

    let inner = match format {
        DataFormat::Tokens => {
            return Err(DatasetError::InvalidExample {
                line: 0,
                message: format!(
                    "`{}` is a packed token shard; read it with `train --data-format tokens`",
                    path.display()
                ),
            })
        }
        DataFormat::Auto => unreachable!("resolve() never returns Auto"),
        DataFormat::Text => {
            let mut text = String::new();
            file.read_to_string(&mut text)
                .map_err(|e| DatasetError::Io {
                    path: path.to_path_buf(),
                    line: None,
                    source: e,
                })?;
            let bytes = text.len() as u64;
            Inner::Text {
                example: Some(TrainingExample::Text {
                    text,
                    source: None,
                    licence: None,
                    redacted: None,
                }),
                bytes,
            }
        }
        DataFormat::Jsonl => Inner::Jsonl(JsonlReader {
            path: path.to_path_buf(),
            reader: BufReader::new(file),
            line_no: 0,
            consumed: 0,
            eof: false,
        }),
    };

    let mut iter = DatasetIter {
        inner,
        options: *options,
        stats: DatasetStats::default(),
        finished: false,
    };
    if let Inner::Text { bytes, .. } = &iter.inner {
        iter.stats.bytes_read = *bytes;
    }
    Ok(iter)
}

#[derive(Debug)]
enum Inner {
    Text {
        example: Option<TrainingExample>,
        bytes: u64,
    },
    Jsonl(JsonlReader),
}

#[derive(Debug)]
struct JsonlReader {
    path: PathBuf,
    reader: BufReader<File>,
    line_no: u64,
    consumed: u64,
    eof: bool,
}

impl JsonlReader {
    /// Read the next non-blank line. Returns `None` at EOF.
    fn next_line(&mut self) -> Option<Result<(u64, String), DatasetError>> {
        loop {
            if self.eof {
                return None;
            }
            let mut line = String::new();
            match self.reader.read_line(&mut line) {
                Ok(0) => {
                    self.eof = true;
                    return None;
                }
                Ok(n) => {
                    self.consumed += n as u64;
                    self.line_no += 1;
                    if line.trim().is_empty() {
                        continue;
                    }
                    return Some(Ok((self.line_no, line)));
                }
                Err(e) => {
                    self.eof = true;
                    return Some(Err(DatasetError::Io {
                        path: self.path.clone(),
                        line: Some(self.line_no + 1),
                        source: e,
                    }));
                }
            }
        }
    }

    fn next_example(&mut self) -> Option<Result<(u64, TrainingExample), DatasetError>> {
        let (line_no, line) = match self.next_line()? {
            Ok(v) => v,
            Err(e) => return Some(Err(e)),
        };
        Some(parse_jsonl_line(line_no, &line).map(|example| (line_no, example)))
    }
}

/// Iterator over a dataset. See [`load_dataset`].
#[derive(Debug)]
pub struct DatasetIter {
    inner: Inner,
    options: DatasetOptions,
    stats: DatasetStats,
    finished: bool,
}

impl DatasetIter {
    /// Counters accumulated so far. Read after the loop for the final totals.
    pub fn stats(&self) -> &DatasetStats {
        &self.stats
    }

    /// Bytes consumed from the file so far. Useful to prove streaming.
    pub fn bytes_consumed(&self) -> u64 {
        match &self.inner {
            Inner::Text { bytes, .. } => *bytes,
            Inner::Jsonl(reader) => reader.consumed,
        }
    }

    fn check_provenance(
        &mut self,
        line: u64,
        example: &TrainingExample,
    ) -> Result<(), DatasetError> {
        let missing = example.missing_provenance();
        if missing.is_empty() {
            return Ok(());
        }
        if self.options.require_provenance {
            return Err(DatasetError::MissingProvenance {
                line,
                field: missing[0],
            });
        }
        for field in missing {
            match field {
                "source" => self.stats.missing_source += 1,
                "licence" => self.stats.missing_licence += 1,
                "redacted" => self.stats.missing_redacted += 1,
                _ => {}
            }
        }
        Ok(())
    }
}

impl Iterator for DatasetIter {
    type Item = Result<TrainingExample, DatasetError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.finished {
            return None;
        }

        let next = match &mut self.inner {
            Inner::Text { example, .. } => example.take().map(|e| Ok((1, e))),
            Inner::Jsonl(reader) => reader.next_example(),
        };

        match next {
            None => {
                self.finished = true;
                None
            }
            Some(Err(e)) => {
                self.finished = true;
                Some(Err(e))
            }
            Some(Ok((line, example))) => {
                if let Err(e) = self.check_provenance(line, &example) {
                    self.finished = true;
                    return Some(Err(e));
                }
                self.stats.examples += 1;
                Some(Ok(example))
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Parsing
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct RawExample {
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    messages: Option<Vec<Message>>,
    #[serde(default)]
    tools: Option<serde_json::Value>,
    #[serde(default)]
    reasoning: Option<String>,
    /// The model's own identity, in the v2 `nick!roles@project` form.
    #[serde(default)]
    agent: Option<Identity>,
    /// The speaker of the user turns, in the v2 `nick!roles@project` form.
    #[serde(default)]
    principal: Option<Identity>,
    #[serde(default)]
    source: Option<String>,
    #[serde(default, alias = "license")]
    licence: Option<String>,
    #[serde(default)]
    redacted: Option<bool>,
}

impl RawExample {
    fn into_example(self, line: u64) -> Result<TrainingExample, DatasetError> {
        let provenance = (self.source, self.licence, self.redacted);

        match (self.text, self.messages) {
            (Some(text), None) => {
                if self.tools.is_some()
                    || self.reasoning.is_some()
                    || self.agent.is_some()
                    || self.principal.is_some()
                {
                    return Err(DatasetError::InvalidExample {
                        line,
                        message: "`tools`, `reasoning`, `agent` and `principal` are only valid \
                                  together with `messages`"
                            .to_string(),
                    });
                }
                Ok(TrainingExample::Text {
                    text,
                    source: provenance.0,
                    licence: provenance.1,
                    redacted: provenance.2,
                })
            }
            (None, Some(messages)) => {
                if messages.is_empty() {
                    return Err(DatasetError::InvalidExample {
                        line,
                        message: "`messages` must not be empty".to_string(),
                    });
                }
                for (i, message) in messages.iter().enumerate() {
                    if message.role.trim().is_empty() {
                        return Err(DatasetError::InvalidExample {
                            line,
                            message: format!("messages[{}].role must not be empty", i),
                        });
                    }
                }
                Ok(TrainingExample::Chat {
                    messages,
                    tools: self.tools,
                    reasoning: self.reasoning,
                    agent: self.agent,
                    principal: self.principal,
                    source: provenance.0,
                    licence: provenance.1,
                    redacted: provenance.2,
                })
            }
            (Some(_), Some(_)) => Err(DatasetError::InvalidExample {
                line,
                message: "example has both `text` and `messages`; use exactly one".to_string(),
            }),
            (None, None) => Err(DatasetError::InvalidExample {
                line,
                message: "example has neither `text` nor `messages`".to_string(),
            }),
        }
    }
}

fn parse_jsonl_line(line_no: u64, line: &str) -> Result<TrainingExample, DatasetError> {
    let raw: RawExample =
        serde_json::from_str(line).map_err(|source| DatasetError::InvalidJson {
            line: line_no,
            source,
        })?;
    raw.into_example(line_no)
}

/// Parse one JSONL line using the same rules as `load_dataset`.
///
/// Exposed so validation tools can report every rejected line instead of
/// stopping at the first error like the streaming loader does.
pub fn parse_example_line(line_no: u64, line: &str) -> Result<TrainingExample, DatasetError> {
    parse_jsonl_line(line_no, line)
}

/// Accept a JSON string, `null`, or a missing field; reject arrays/objects with
/// a message that names the unsupported multimodal case.
fn string_or_null<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: Deserializer<'de>,
{
    use serde::de::Error;

    let value = Option::<serde_json::Value>::deserialize(deserializer)?;
    match value {
        None | Some(serde_json::Value::Null) => Ok(String::new()),
        Some(serde_json::Value::String(s)) => Ok(s),
        Some(serde_json::Value::Array(_)) | Some(serde_json::Value::Object(_)) => Err(
            D::Error::custom(
                "message `content` must be a string or null; multimodal content arrays are not supported",
            ),
        ),
        Some(other) => Ok(other.to_string()),
    }
}

// ---------------------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------------------

fn render_chat(
    template: ChatTemplate,
    messages: &[Message],
    tools: Option<&serde_json::Value>,
    reasoning: Option<&str>,
    agent: Option<&Identity>,
    principal: Option<&Identity>,
) -> String {
    match template {
        ChatTemplate::Gemma => render_gemma(messages, tools, reasoning),
        ChatTemplate::Qwen => render_chatml(None, messages, tools, reasoning, ToolsStyle::Qwen),
        ChatTemplate::Lfm => render_chatml(
            Some("<|startoftext|>"),
            messages,
            tools,
            reasoning,
            ToolsStyle::Lfm,
        ),
        ChatTemplate::Agentic => render_agentic(messages, tools, reasoning, agent, principal),
        ChatTemplate::Plain => render_plain(messages, tools, reasoning),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ToolsStyle {
    Qwen,
    Lfm,
}

/// ChatML renderer shared by Qwen and LFM. LFM differs only by its BOS token,
/// tool-list syntax and tool-call tokens.
fn render_chatml(
    bos: Option<&str>,
    messages: &[Message],
    tools: Option<&serde_json::Value>,
    reasoning: Option<&str>,
    style: ToolsStyle,
) -> String {
    let mut out = String::new();
    if let Some(bos) = bos {
        out.push_str(bos);
    }

    let last_assistant = messages.iter().rposition(|m| m.role == "assistant");
    let first_system = messages.iter().position(|m| m.role == "system");

    // Tool definitions: fold into the first system turn, or synthesise one.
    let tools_block = tools.map(|tools| match style {
        ToolsStyle::Qwen => format!(
            "\n\n# Tools\n\n\
             You may call one or more functions to assist with the user query.\n\n\
             You are provided with function signatures within <tools></tools> XML tags:\n\
             <tools>\n{}\n</tools>\n\n\
             For each function call, return a JSON object with the function name and \
             arguments within <tool_call></tool_call> XML tags.",
            pretty_json(tools)
        ),
        ToolsStyle::Lfm => format!("\n\n{}", lfm_tool_list(tools)),
    });

    if first_system.is_none() {
        if let Some(block) = tools_block.as_ref() {
            out.push_str("<|im_start|>system\n");
            out.push_str("You are a helpful assistant.");
            out.push_str(block);
            out.push_str("<|im_end|>\n");
        }
    }

    for (i, message) in messages.iter().enumerate() {
        out.push_str("<|im_start|>");
        out.push_str(&message.role);
        out.push('\n');

        if message.role == "system" {
            out.push_str(&message.content);
            if first_system == Some(i) {
                if let Some(block) = tools_block.as_ref() {
                    out.push_str(block);
                }
            }
        } else if message.role == "assistant" {
            if last_assistant == Some(i) {
                if let Some(reasoning) = reasoning {
                    out.push_str(" thinking\n");
                    out.push_str(reasoning);
                    out.push_str("\n</think>\n\n");
                }
            }
            out.push_str(&message.content);
            if let Some(tool_calls) = message.tool_calls.as_ref() {
                render_tool_calls_chatml(&mut out, tool_calls, style);
            }
        } else {
            out.push_str(&message.content);
        }

        out.push_str("<|im_end|>\n");
    }

    out
}

fn render_tool_calls_chatml(out: &mut String, tool_calls: &serde_json::Value, style: ToolsStyle) {
    let calls = normalize_tool_calls(tool_calls);
    match style {
        ToolsStyle::Qwen => {
            for call in calls {
                out.push_str("\n<tool_call>\n");
                out.push_str(&compact_json(&call));
                out.push_str("\n</tool_call>");
            }
        }
        ToolsStyle::Lfm => {
            out.push_str("\n<|tool_call_start|>[");
            for (i, call) in calls.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&compact_json(call));
            }
            out.push_str("]<|tool_call_end|>");
        }
    }
}

/// Gemma 2/3 `<start_of_turn>` renderer.
fn render_gemma(
    messages: &[Message],
    tools: Option<&serde_json::Value>,
    _reasoning: Option<&str>,
) -> String {
    let mut out = String::new();

    // Gemma has no system role: fold a leading system message and the tool
    // definitions into the first user turn.
    let mut preamble: Option<String> = None;
    let rest = if messages
        .first()
        .map(|m| m.role == "system")
        .unwrap_or(false)
    {
        preamble = Some(messages[0].content.clone());
        &messages[1..]
    } else {
        messages
    };

    if let Some(tools) = tools {
        let block = format!(
            "Available tools (JSON):\n<tools>\n{}\n</tools>",
            pretty_json(tools)
        );
        preamble = Some(match preamble {
            Some(system) => format!("{}\n\n{}", system, block),
            None => block,
        });
    }

    let has_user = rest.iter().any(|m| m.role == "user");
    if !has_user {
        if let Some(preamble) = preamble.take() {
            out.push_str("<start_of_turn>user\n");
            out.push_str(&preamble);
            out.push_str("<end_of_turn>\n");
        }
    }

    for message in rest.iter() {
        let role = match message.role.as_str() {
            "assistant" => "model",
            "tool" | "system" => "user",
            other => other,
        };

        out.push_str("<start_of_turn>");
        out.push_str(role);
        out.push('\n');

        if message.role == "user" {
            if let Some(preamble) = preamble.take() {
                out.push_str(&preamble);
                out.push_str("\n\n");
            }
        }
        if message.role == "tool" {
            out.push_str("Tool response:\n");
        }
        out.push_str(&message.content);

        if message.role == "assistant" {
            // Gemma 2/3 has no reasoning channel, so `reasoning` is dropped.
            if let Some(tool_calls) = message.tool_calls.as_ref() {
                for call in normalize_tool_calls(tool_calls) {
                    out.push_str("\n<tool_call>\n");
                    out.push_str(&compact_json(&call));
                    out.push_str("\n</tool_call>");
                }
            }
        }

        out.push_str("<end_of_turn>\n");
    }

    out
}

/// Render a chat example using the **FerrisRes agentic-loop** template, v2.
///
/// This template uses only the frozen tokenizer specials, never LFM `<|...|>`
/// markers: `<system>`, `<user>`, `<plan>`, `<step>`, `<reasoning>`, `<done>`,
/// `<tool_call>`, `<tool_result>`, `<concept>` and `<quarantine>`.
///
/// v2 separates identity from goals and speaks each identity as one line:
///
/// - the first `system` message renders as `<system>`; with an agent identity
///   the line is `nick!roles@project> persona`, otherwise the persona alone;
/// - every later `system` message also renders as `<system>`, without an
///   identity line;
/// - a `user` message renders as `<user>`; with a principal identity the line
///   is `nick!roles@project> request`, otherwise the request alone;
/// - `<plan>` is reserved for plans and is never synthesised from a persona.
///
/// Each closing tag sits on its own line. The `>` and the single space are the
/// utterance delimiter (IRC semantics): the identity and what it says are one
/// line. [`Identity::render`] does not include the delimiter.
///
/// Assistant turns are unchanged (`<step>`, `<tool_call>`, `<reasoning>`) and
/// never carry an identity line: the model does not prefix its own output.
/// Optional tool definitions are one vocab-native `<tool>...</tool>` block per
/// definition, placed after the first system span. A missing identity still
/// renders `<system>`/`<user>`, but that is a v2 corpus defect, not a valid
/// training shape.
fn render_agentic(
    messages: &[Message],
    tools: Option<&serde_json::Value>,
    reasoning: Option<&str>,
    agent: Option<&Identity>,
    principal: Option<&Identity>,
) -> String {
    let mut out = String::new();

    let first_system = messages.iter().position(|m| m.role == "system");
    let last_assistant = messages.iter().rposition(|m| m.role == "assistant");

    // The first system span opens the prompt so a reader (or the model) sees
    // the agent identity and persona before any tool definitions. The agent
    // speaks its persona on one line: `identity> content`.
    if let Some(i) = first_system {
        out.push_str("<system>\n");
        match agent {
            Some(agent) => out.push_str(&speaker_line(agent, &messages[i].content)),
            None => out.push_str(&messages[i].content),
        }
        out.push('\n');
        out.push_str("</system>\n");
    } else if let Some(agent) = agent {
        // No persona was supplied but the run still has an identity: emit a
        // speaker line rather than dropping the identity silently.
        out.push_str("<system>\n");
        out.push_str(&speaker_line(agent, ""));
        out.push('\n');
        out.push_str("</system>\n");
    }

    // Tool definitions: one vocab-native `<tool>...</tool>` block per definition.
    if let Some(tools) = tools {
        out.push_str(&agentic_tool_list(tools));
        out.push('\n');
    }

    for (i, message) in messages.iter().enumerate() {
        if Some(i) == first_system {
            continue;
        }
        match message.role.as_str() {
            "system" => {
                out.push_str("<system>\n");
                out.push_str(&message.content);
                out.push('\n');
                out.push_str("</system>\n");
            }
            "user" => {
                out.push_str("<user>\n");
                match principal {
                    Some(principal) => out.push_str(&speaker_line(principal, &message.content)),
                    None => out.push_str(&message.content),
                }
                out.push('\n');
                out.push_str("</user>\n");
            }
            "assistant" => {
                out.push_str("<step>\n");
                if last_assistant == Some(i) {
                    if let Some(reasoning) = reasoning {
                        out.push_str("<reasoning>\n");
                        out.push_str(reasoning);
                        out.push_str("</reasoning>\n");
                    }
                }
                if let Some(tool_calls) = message.tool_calls.as_ref() {
                    render_tool_calls_chatml(&mut out, tool_calls, ToolsStyle::Qwen);
                    out.push('\n');
                }
                out.push_str(&message.content);
                out.push_str("</step>\n");
            }
            "tool" => {
                out.push_str("<tool_result>\n");
                out.push_str(&message.content);
                out.push_str("</tool_result>\n");
            }
            other => {
                out.push_str(other);
                out.push_str(": ");
                out.push_str(&message.content);
                out.push('\n');
            }
        }
    }

    out.push_str("<done>\n");
    out
}

fn render_plain(
    messages: &[Message],
    tools: Option<&serde_json::Value>,
    reasoning: Option<&str>,
) -> String {
    let mut out = String::new();
    if let Some(tools) = tools {
        out.push_str("tools: ");
        out.push_str(&compact_json(tools));
        out.push('\n');
    }

    let last_assistant = messages.iter().rposition(|m| m.role == "assistant");
    for (i, message) in messages.iter().enumerate() {
        if last_assistant == Some(i) {
            if let Some(reasoning) = reasoning {
                out.push_str("reasoning: ");
                out.push_str(reasoning);
                out.push('\n');
            }
        }
        out.push_str(&message.role);
        out.push_str(": ");
        out.push_str(&message.content);
        out.push('\n');
        if let Some(tool_calls) = message.tool_calls.as_ref() {
            out.push_str("tool_calls: ");
            out.push_str(&compact_json(tool_calls));
            out.push('\n');
        }
    }
    out
}

/// Flatten a tool-call value into `[{"name", "arguments"}]` objects.
///
/// Accepts a single object or an array, and unwraps the OpenAI
/// `{"type": "function", "function": {"name", "arguments"}}` envelope.
/// `arguments` strings that contain JSON are parsed so the rendered text is
/// stable regardless of which shape the dataset used.
fn normalize_tool_calls(tool_calls: &serde_json::Value) -> Vec<serde_json::Value> {
    let items: Vec<&serde_json::Value> = match tool_calls {
        serde_json::Value::Array(items) => items.iter().collect(),
        other => vec![other],
    };

    items
        .into_iter()
        .map(|item| {
            let function = item.get("function");
            let Some(function) = function else {
                return item.clone();
            };

            let mut call = serde_json::Map::new();
            if let Some(name) = function.get("name") {
                call.insert("name".to_string(), name.clone());
            }
            if let Some(arguments) = function.get("arguments") {
                let arguments = match arguments {
                    serde_json::Value::String(s) => serde_json::from_str::<serde_json::Value>(s)
                        .unwrap_or_else(|_| arguments.clone()),
                    other => other.clone(),
                };
                call.insert("arguments".to_string(), arguments);
            }
            if let Some(id) = item.get("id") {
                call.insert("id".to_string(), id.clone());
            }
            serde_json::Value::Object(call)
        })
        .collect()
}

fn lfm_tool_list(tools: &serde_json::Value) -> String {
    match tools {
        serde_json::Value::Array(items) => {
            let rendered: Vec<String> = items.iter().map(compact_json).collect();
            format!("List of tools: [{}]", rendered.join(", "))
        }
        other => format!("List of tools: [{}]", compact_json(other)),
    }
}

/// Render tool definitions for the agentic template using the vocab-native
/// `<tool>...</tool>` specials (never LFM `<|...|>` markers).
fn agentic_tool_list(tools: &serde_json::Value) -> String {
    let items: Vec<&serde_json::Value> = match tools {
        serde_json::Value::Array(items) => items.iter().collect(),
        other => vec![other],
    };
    items
        .into_iter()
        .map(|tool| format!("<tool>{}</tool>", compact_json(tool)))
        .collect::<Vec<_>>()
        .join("\n")
}

fn compact_json(value: &serde_json::Value) -> String {
    serde_json::to_string(value).unwrap_or_else(|_| value.to_string())
}

fn pretty_json(value: &serde_json::Value) -> String {
    serde_json::to_string_pretty(value).unwrap_or_else(|_| value.to_string())
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::tokenizer::HfTokenizer;
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_ID: AtomicU64 = AtomicU64::new(0);

    /// Unique scratch directory; tests clean up after themselves.
    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "ferrisres_dataset_{}_{}_{}",
                tag,
                std::process::id(),
                id
            ));
            std::fs::create_dir_all(&dir).unwrap();
            TempDir(dir)
        }

        fn file(&self, name: &str, contents: &str) -> PathBuf {
            let path = self.0.join(name);
            std::fs::write(&path, contents).unwrap();
            path
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// Minimal but valid HuggingFace tokenizer used for the equality test.
    fn tiny_tokenizer(dir: &TempDir) -> HfTokenizer {
        let json = serde_json::json!({
            "model": {
                "type": "WordLevel",
                "vocab": {
                    "[UNK]": 0,
                    "<bos>": 1,
                    "<eos>": 2,
                    "hello": 3,
                    "world": 4,
                    "second": 5,
                    "line": 6
                },
                "unk_token": "[UNK]"
            },
            "pre_tokenizer": { "type": "Whitespace" },
            "added_tokens": [
                { "id": 0, "content": "[UNK]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
                { "id": 1, "content": "<bos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
                { "id": 2, "content": "<eos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true }
            ]
        });
        let path = dir.file(
            "tokenizer.json",
            &serde_json::to_string_pretty(&json).unwrap(),
        );
        HfTokenizer::from_tokenizer_json(&path).expect("tiny tokenizer loads")
    }

    fn collect(iter: &mut DatasetIter) -> Vec<TrainingExample> {
        iter.by_ref().map(|r| r.expect("example loads")).collect()
    }

    #[test]
    fn text_file_loads_as_one_example_and_tokenises_like_the_old_path() {
        let dir = TempDir::new("text_equality");
        let text = "hello world\nsecond line\n";
        let path = dir.file("corpus.txt", text);
        let tokenizer = tiny_tokenizer(&dir);

        // The path this change replaces.
        let old_ids = tokenizer.encode_raw(&std::fs::read_to_string(&path).unwrap());

        let mut iter = load_dataset(&path, DataFormat::Auto).unwrap();
        let example = iter.next().unwrap().unwrap();
        assert!(
            iter.next().is_none(),
            "a .txt file must yield exactly one example"
        );
        assert!(matches!(example, TrainingExample::Text { .. }));
        assert_eq!(iter.stats().examples, 1);

        for template in [
            ChatTemplate::Gemma,
            ChatTemplate::Qwen,
            ChatTemplate::Lfm,
            ChatTemplate::Agentic,
            ChatTemplate::Plain,
        ] {
            let rendered = example.render(template);
            assert_eq!(rendered, text, "text must be identity under {:?}", template);
            assert_eq!(
                tokenizer.encode_raw(&rendered),
                old_ids,
                "token ids must match the old whole-file path under {:?}",
                template
            );
        }
    }

    #[test]
    fn jsonl_text_lines_load_one_example_per_line() {
        let dir = TempDir::new("jsonl_text");
        let path = dir.file(
            "corpus.jsonl",
            "{\"text\":\"hello\"}\n{\"text\":\"world\"}\n\n{\"text\":\"second\"}\n",
        );

        let mut iter = load_dataset(&path, DataFormat::Auto).unwrap();
        let examples = collect(&mut iter);
        assert_eq!(examples.len(), 3);
        assert_eq!(examples[0], TrainingExample::text("hello"));
        assert_eq!(examples[1], TrainingExample::text("world"));
        assert_eq!(examples[2], TrainingExample::text("second"));
        assert_eq!(iter.stats().examples, 3);
    }

    fn chat_example() -> TrainingExample {
        let mut assistant = Message::new("assistant", "The answer is 4.");
        assistant.tool_calls = Some(serde_json::json!([
            { "id": "call_1", "type": "function",
              "function": { "name": "add", "arguments": "{\"a\":2,\"b\":2}" } }
        ]));

        TrainingExample::Chat {
            messages: vec![
                Message::new("system", "Be terse."),
                Message::new("user", "What is 2 + 2?"),
                assistant,
                Message::new("tool", "4"),
            ],
            tools: Some(serde_json::json!([
                { "type": "function",
                  "function": { "name": "add", "parameters": { "type": "object" } } }
            ])),
            reasoning: Some("I should add the two numbers.".to_string()),
            agent: None,
            principal: None,
            source: Some("unit-test".to_string()),
            licence: Some("cc0-1.0".to_string()),
            redacted: Some(false),
        }
    }

    #[test]
    fn chat_renders_with_each_template_and_its_special_tokens() {
        let example = chat_example();

        let gemma = example.render(ChatTemplate::Gemma);
        assert!(gemma.contains("<start_of_turn>user"), "gemma: {gemma}");
        assert!(gemma.contains("<start_of_turn>model"), "gemma: {gemma}");
        assert!(gemma.contains("<end_of_turn>"), "gemma: {gemma}");
        assert!(
            gemma.contains("Be terse."),
            "system must be folded into the user turn"
        );
        assert!(
            gemma.contains("<tools>"),
            "tool definitions must be rendered"
        );
        assert!(gemma.contains("<tool_call>"), "tool calls must be rendered");
        assert!(
            gemma.contains("Tool response:"),
            "tool results must be rendered"
        );
        assert!(
            !gemma.contains("I should add the two numbers."),
            "gemma has no reasoning channel, so reasoning is dropped"
        );

        let qwen = example.render(ChatTemplate::Qwen);
        assert!(qwen.contains("<|im_start|>system"), "qwen: {qwen}");
        assert!(qwen.contains("<|im_start|>user"), "qwen: {qwen}");
        assert!(qwen.contains("<|im_start|>assistant"), "qwen: {qwen}");
        assert!(qwen.contains("<|im_end|>"), "qwen: {qwen}");
        assert!(qwen.contains("<tools>"), "qwen: {qwen}");
        assert!(qwen.contains("<tool_call>"), "qwen: {qwen}");
        assert!(qwen.contains(" thinking"), "qwen carries reasoning: {qwen}");
        assert!(
            qwen.contains("I should add the two numbers."),
            "qwen: {qwen}"
        );

        let lfm = example.render(ChatTemplate::Lfm);
        assert!(lfm.starts_with("<|startoftext|>"), "lfm: {lfm}");
        assert!(lfm.contains("<|im_start|>user"), "lfm: {lfm}");
        assert!(lfm.contains("<|im_end|>"), "lfm: {lfm}");
        assert!(lfm.contains("List of tools: ["), "lfm: {lfm}");
        assert!(lfm.contains("<|tool_call_start|>["), "lfm: {lfm}");
        assert!(lfm.contains("<|tool_call_end|>"), "lfm: {lfm}");
        assert!(lfm.contains("I should add the two numbers."), "lfm: {lfm}");

        let plain = example.render(ChatTemplate::Plain);
        assert!(plain.contains("system: Be terse."), "plain: {plain}");
        assert!(plain.contains("user: What is 2 + 2?"), "plain: {plain}");
        assert!(
            plain.contains("assistant: The answer is 4."),
            "plain: {plain}"
        );
        assert!(plain.contains("tool_calls: "), "plain: {plain}");
        assert!(plain.contains("reasoning: "), "plain: {plain}");
    }

    #[test]
    fn agentic_renders_system_step_done_and_reasoning() {
        let example = chat_example();
        let agentic = example.render(ChatTemplate::Agentic);

        assert!(
            agentic.starts_with("<system>"),
            "system is the first span in v2: {agentic}"
        );
        assert!(
            agentic.contains("Be terse."),
            "system content is inside <system>: {agentic}"
        );
        assert!(
            !agentic.contains("<plan>"),
            "a persona must never be labelled a plan in v2: {agentic}"
        );
        assert!(
            agentic.contains("<step>"),
            "assistant turn wrapped: {agentic}"
        );
        assert!(agentic.contains("</step>"), "agentic: {agentic}");
        assert!(agentic.contains("<done>"), "agentic: {agentic}");
        assert!(
            agentic.contains("<reasoning>"),
            "reasoning channel rendered: {agentic}"
        );

        // Reasoning belongs to the last assistant step, before its content,
        // not to the preceding user turn.
        let user_end = agentic.find("</user>").unwrap();
        let step = agentic.find("<step>").unwrap();
        let reasoning = agentic.find("<reasoning>").unwrap();
        let answer = agentic.find("The answer is 4.").unwrap();
        assert!(user_end < step, "step follows the user turn: {agentic}");
        assert!(
            step < reasoning && reasoning < answer,
            "reasoning is inside the last <step> before content: {agentic}"
        );
        assert!(
            agentic.contains("I should add the two numbers."),
            "agentic: {agentic}"
        );
        assert!(
            agentic.contains("<tool>"),
            "tool definitions wrapped in <tool>: {agentic}"
        );
        assert!(
            agentic.contains("<tool_call>"),
            "tool calls use vocab-native marker: {agentic}"
        );
        assert!(
            !agentic.contains("<|tool_call_start|>"),
            "agentic path must not emit LFM markers: {agentic}"
        );
        assert!(
            agentic.contains("<tool_result>"),
            "tool results wrapped: {agentic}"
        );
    }

    #[test]
    fn identity_parses_each_role_and_canonicalises_plus_joining() {
        for role in Role::ALL {
            let identity = Identity::parse(&format!("alice!{role}@ferrisres")).unwrap();
            assert_eq!(identity.roles(), &[role]);
            assert_eq!(identity.render(), format!("alice!{role}@ferrisres"));
        }

        // Any input order is accepted; the rendering is the fixed display
        // order member, approver, admin, service.
        let identity = Identity::parse("alice!service+member+admin+approver@ferrisres").unwrap();
        assert_eq!(
            identity.render(),
            "alice!member+approver+admin+service@ferrisres"
        );
        assert_eq!(
            identity.roles(),
            &[Role::Member, Role::Approver, Role::Admin, Role::Service]
        );
        assert!(identity.has_role(Role::Approver));
        assert!(identity.has_role(Role::Member));
    }

    #[test]
    fn identity_rejects_invalid_nicks_and_projects() {
        for input in [
            "Upper!member@ferrisres",
            "bad!nick",
            "!member@ferrisres",
            ">!member@ferrisres",
            ">",
            "alice!member@",
            "alice!member@Upper",
            "alice member@ferrisres",
        ] {
            let error = Identity::parse(input)
                .err()
                .unwrap_or_else(|| panic!("`{input}` must be refused"));
            assert!(
                !error.reason.is_empty(),
                "`{input}` must explain the refusal: {error}"
            );
        }
        assert!(Identity::parse("Upper!member@ferrisres")
            .unwrap_err()
            .reason
            .contains("nick"));
        assert!(Identity::parse("alice!member@Upper")
            .unwrap_err()
            .reason
            .contains("project"));
    }

    #[test]
    fn identity_rejects_an_unknown_role_by_name() {
        let error = Identity::parse("alice!wizard@ferrisres").unwrap_err();
        assert!(
            error.reason.contains("wizard"),
            "the error must name the unknown role: {error}"
        );
        assert!(error.reason.contains("unknown role"), "{error}");
        assert!(
            Identity::parse("alice!admin+admin@ferrisres")
                .unwrap_err()
                .reason
                .contains("duplicate role"),
            "a repeated role is a corpus defect"
        );
        assert!(Identity::parse("alice!@ferrisres").is_err());
    }

    #[test]
    fn identity_round_trips_through_render_and_parse() {
        let identity = Identity::new("alice", [Role::Admin, Role::Approver], "ferrisres").unwrap();
        let rendered = identity.render();
        assert_eq!(rendered, "alice!approver+admin@ferrisres");
        assert_eq!(Identity::parse(&rendered).unwrap(), identity);
        assert_eq!(Identity::parse(&rendered).unwrap().render(), rendered);
    }

    #[test]
    fn speaker_line_joins_identity_and_content_with_the_utterance_delimiter() {
        let identity = Identity::parse("alice!admin+approver@ferrisres").unwrap();
        assert_eq!(identity.render(), "alice!approver+admin@ferrisres");
        assert!(!identity.render().contains('>'));
        assert_eq!(
            speaker_line(&identity, "What is 2+3*4?"),
            "alice!approver+admin@ferrisres> What is 2+3*4?"
        );
        assert_eq!(
            speaker_line(&identity, ""),
            "alice!approver+admin@ferrisres>"
        );
    }

    #[test]
    fn default_agent_identity_is_ferrisres_service_in_the_project() {
        let agent = Identity::default_agent("ferrisres").unwrap();
        assert_eq!(agent.render(), "ferrisres!service@ferrisres");
        assert_eq!(agent.nick(), "ferrisres");
        assert_eq!(agent.project(), "ferrisres");
        assert!(agent.has_role(Role::Service));
        assert!(Identity::default_agent("Bad Project").is_err());
    }

    fn principal_example() -> TrainingExample {
        let agent = Identity::parse("ferrisres!service@ferrisres").unwrap();
        let principal = Identity::parse("alice!admin+approver@ferrisres").unwrap();
        let mut assistant = Message::new("assistant", "");
        assistant.tool_calls = Some(serde_json::json!([
            { "name": "math_eval", "arguments": { "expression": "2+3*4" } }
        ]));
        TrainingExample::Chat {
            messages: vec![
                Message::new("system", "You are FerrisRes. Reply in British English."),
                Message::new("user", "What is 2+3*4?"),
                assistant,
                Message::new("tool", "14"),
            ],
            tools: Some(serde_json::json!([
                { "type": "function", "function": { "name": "math_eval", "parameters": { "type": "object" } } }
            ])),
            reasoning: None,
            agent: Some(agent),
            principal: Some(principal),
            source: Some("unit-test".to_string()),
            licence: Some("cc0-1.0".to_string()),
            redacted: Some(false),
        }
    }

    #[test]
    fn agentic_v2_puts_identity_on_system_and_user_but_not_assistant() {
        let rendered = principal_example().render(ChatTemplate::Agentic);

        assert!(
            rendered.starts_with("<system>\nferrisres!service@ferrisres> "),
            "{rendered}"
        );
        assert!(
            rendered.contains("<user>\nalice!approver+admin@ferrisres> "),
            "{rendered}"
        );
        assert!(!rendered.contains("<plan>"), "{rendered}");

        let step = rendered.find("<step>").unwrap();
        let step_end = rendered.find("</step>").unwrap();
        let step_body = &rendered[step..step_end];
        assert!(
            !step_body.contains("ferrisres!") && !step_body.contains("alice!"),
            "the model must not prefix its own output: {step_body}"
        );
        assert_eq!(
            rendered.matches("ferrisres!service@ferrisres").count(),
            1,
            "the agent identity belongs to the system turn only: {rendered}"
        );
        assert_eq!(
            rendered.matches("alice!approver+admin@ferrisres").count(),
            1,
            "the principal identity belongs to the user turn only: {rendered}"
        );
        assert!(rendered.ends_with("<done>\n"), "{rendered}");
    }

    #[test]
    fn agentic_v2_renders_every_later_system_message_as_system() {
        let example = TrainingExample::Chat {
            messages: vec![
                Message::new("system", "Persona."),
                Message::new("user", "Hi."),
                Message::new("system", "Policy reminder."),
                Message::new("assistant", "Hello."),
            ],
            tools: None,
            reasoning: None,
            agent: Some(Identity::parse("ferrisres!service@ferrisres").unwrap()),
            principal: None,
            source: None,
            licence: None,
            redacted: None,
        };
        let rendered = example.render(ChatTemplate::Agentic);
        assert_eq!(rendered.matches("<system>").count(), 2, "{rendered}");
        assert!(
            rendered.contains("<system>\nPolicy reminder.\n</system>"),
            "{rendered}"
        );
        assert!(!rendered.contains("<plan>"), "{rendered}");
    }

    #[test]
    fn agentic_v2_without_identity_keeps_the_spans_but_drops_the_identity_line() {
        let example = TrainingExample::chat(vec![
            Message::new("system", "Persona."),
            Message::new("user", "Hi."),
            Message::new("assistant", "Hello."),
        ]);
        let rendered = example.render(ChatTemplate::Agentic);
        assert_eq!(
            rendered,
            "<system>\nPersona.\n</system>\n<user>\nHi.\n</user>\n<step>\nHello.</step>\n<done>\n"
        );
    }

    #[test]
    fn agentic_v2_emits_a_system_span_for_an_identity_without_a_persona() {
        let example = TrainingExample::Chat {
            messages: vec![Message::new("user", "Hi.")],
            tools: None,
            reasoning: None,
            agent: Some(Identity::parse("ferrisres!service@ferrisres").unwrap()),
            principal: None,
            source: None,
            licence: None,
            redacted: None,
        };
        let rendered = example.render(ChatTemplate::Agentic);
        assert!(
            rendered.starts_with("<system>\nferrisres!service@ferrisres>\n</system>\n"),
            "{rendered}"
        );
    }

    #[test]
    fn golden_principal_fixture_is_the_contract() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/agentic-principal.golden.txt");
        let expected = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
        let rendered = principal_example().render(ChatTemplate::Agentic);
        assert_eq!(
            rendered,
            expected,
            "the golden file is the train/eval contract; regenerate it only for a \
             deliberate template version bump: {}",
            path.display()
        );
    }

    #[test]
    fn rendered_agentic_tool_call_parses_and_dispatches() {
        use crate::inference::host_tools::{create_math_eval_tool, dispatch_tool};
        use crate::inference::tool_search::{ToolRegistry, ToolSearchConfig};

        let mut assistant = Message::new("assistant", "The result is 14.");
        assistant.tool_calls = Some(serde_json::json!([
            { "name": "math_eval", "arguments": { "expression": "2+3*4" } }
        ]));
        let example = TrainingExample::Chat {
            messages: vec![
                Message::new("system", "Use tools when helpful."),
                Message::new("user", "What is 2+3*4?"),
                assistant,
            ],
            tools: Some(serde_json::json!([
                { "type": "function", "function": { "name": "math_eval" } }
            ])),
            reasoning: None,
            agent: None,
            principal: None,
            source: None,
            licence: None,
            redacted: None,
        };

        let rendered = example.render(ChatTemplate::Agentic);
        assert!(
            rendered.contains("<tool_call>"),
            "vocab-native marker: {rendered}"
        );
        assert!(
            rendered.contains(r#""name":"math_eval""#)
                && rendered.contains(r#""expression":"2+3*4""#),
            "tool call carries name and arguments: {rendered}"
        );
        assert!(
            rendered.contains("</tool_call>"),
            "vocab-native close marker: {rendered}"
        );
        assert!(
            !rendered.contains("[tool_call]") && !rendered.contains("TOOL_CALL:"),
            "no legacy markers in agentic output: {rendered}"
        );

        let mut registry = ToolRegistry::new(ToolSearchConfig::default());
        registry.register(create_math_eval_tool());
        let call = registry
            .parse_tool_call(&rendered)
            .expect("rendered agentic tool call must parse");
        assert_eq!(call.tool_name, "math_eval");

        let result = dispatch_tool(&call);
        assert!(result.success, "dispatch failed: {}", result.output);
        assert!(result.output.contains("14"), "got: {}", result.output);
    }

    #[test]
    fn chat_jsonl_renders_with_each_template() {
        let dir = TempDir::new("jsonl_chat");
        let path = dir.file(
            "chat.jsonl",
            concat!(
                "{\"messages\":[{\"role\":\"system\",\"content\":\"Be terse.\"},",
                "{\"role\":\"user\",\"content\":\"Hi\"},",
                "{\"role\":\"assistant\",\"content\":\"Hello.\"}],",
                "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"now\"}}],",
                "\"reasoning\":\"Greet back.\",",
                "\"source\":\"synthetic\",\"licence\":\"cc-by-4.0\",\"redacted\":true}\n"
            ),
        );

        let mut iter = load_dataset(&path, DataFormat::Auto).unwrap();
        let examples = collect(&mut iter);
        assert_eq!(examples.len(), 1);
        assert!(matches!(examples[0], TrainingExample::Chat { .. }));

        assert!(examples[0]
            .render(ChatTemplate::Gemma)
            .contains("<start_of_turn>user"));
        assert!(examples[0]
            .render(ChatTemplate::Qwen)
            .contains("<|im_start|>assistant"));
        assert!(examples[0]
            .render(ChatTemplate::Lfm)
            .contains("<|startoftext|>"));
        assert!(examples[0].render(ChatTemplate::Plain).contains("user: Hi"));
        assert!(examples[0]
            .render(ChatTemplate::Agentic)
            .contains("<system>"));
    }

    #[test]
    fn jsonl_agent_and_principal_are_optional_and_parsed_when_present() {
        let dir = TempDir::new("jsonl_identity");
        let path = dir.file(
            "identity.jsonl",
            concat!(
                "{\"messages\":[{\"role\":\"system\",\"content\":\"Be terse.\"},",
                "{\"role\":\"user\",\"content\":\"Hi\"},",
                "{\"role\":\"assistant\",\"content\":\"Hello.\"}],",
                "\"agent\":\"ferrisres!service@ferrisres\",",
                "\"principal\":\"alice!approver+admin@ferrisres\"}\n",
                // A line without identities still loads, and is a v2 defect
                // the corpus gate reports rather than a parse failure.
                "{\"messages\":[{\"role\":\"system\",\"content\":\"Persona.\"},",
                "{\"role\":\"user\",\"content\":\"Legacy.\"}]}\n"
            ),
        );

        let mut iter = load_dataset(&path, DataFormat::Auto).unwrap();
        let examples = collect(&mut iter);
        assert_eq!(examples.len(), 2);
        assert_eq!(
            examples[0].render(ChatTemplate::Agentic),
            concat!(
                "<system>\nferrisres!service@ferrisres> Be terse.\n</system>\n",
                "<user>\nalice!approver+admin@ferrisres> Hi\n</user>\n",
                "<step>\nHello.</step>\n<done>\n"
            )
        );
        assert_eq!(
            examples[1].render(ChatTemplate::Agentic),
            "<system>\nPersona.\n</system>\n<user>\nLegacy.\n</user>\n<done>\n"
        );
    }

    #[test]
    fn jsonl_bad_identity_is_refused_with_its_line_number() {
        let dir = TempDir::new("bad_identity");
        let path = dir.file(
            "bad.jsonl",
            concat!(
                "{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}\n",
                "{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],",
                "\"principal\":\"Alice!admin@ferrisres\"}\n"
            ),
        );
        let mut iter = load_dataset(&path, DataFormat::Auto).unwrap();
        let first = iter.next().unwrap();
        assert!(first.is_ok());
        let error = iter.next().unwrap().unwrap_err();
        match error {
            DatasetError::InvalidJson { line, source } => {
                assert_eq!(line, 2);
                assert!(source.to_string().contains("invalid identity"), "{source}");
            }
            other => panic!("expected InvalidJson, got {other:?}"),
        }
    }

    #[test]
    fn malformed_line_is_refused_with_its_line_number() {
        let dir = TempDir::new("malformed");
        let path = dir.file(
            "bad.jsonl",
            "{\"text\":\"ok\"}\n{\"text\":\n{\"text\":\"never reached\"}\n",
        );

        let mut iter = load_dataset(&path, DataFormat::Auto).unwrap();
        assert!(iter.next().unwrap().is_ok());
        let err = iter.next().unwrap().unwrap_err();
        let message = err.to_string();
        assert!(message.contains("line 2"), "got: {message}");
        assert!(message.contains("invalid JSON"), "got: {message}");
        assert!(
            iter.next().is_none(),
            "the iterator stops at the first error"
        );
    }

    #[test]
    fn example_with_both_text_and_messages_is_refused() {
        let dir = TempDir::new("both");
        let path = dir.file(
            "both.jsonl",
            "{\"text\":\"a\",\"messages\":[{\"role\":\"user\",\"content\":\"b\"}]}\n",
        );

        let err = load_dataset(&path, DataFormat::Auto)
            .unwrap()
            .next()
            .unwrap()
            .unwrap_err()
            .to_string();
        assert!(err.contains("line 1"), "got: {err}");
        assert!(err.contains("both `text` and `messages`"), "got: {err}");
    }

    #[test]
    fn multimodal_content_is_refused_with_a_clear_message() {
        let dir = TempDir::new("multimodal");
        let path = dir.file(
            "mm.jsonl",
            "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"hi\"}]}]}\n",
        );

        let err = load_dataset(&path, DataFormat::Auto)
            .unwrap()
            .next()
            .unwrap()
            .unwrap_err()
            .to_string();
        assert!(err.contains("line 1"), "got: {err}");
        assert!(
            err.contains("multimodal content arrays are not supported"),
            "got: {err}"
        );
    }

    #[test]
    fn zst_path_is_refused_naming_zstd_dc() {
        let dir = TempDir::new("zst");
        let path = dir.file("corpus.jsonl.zst", "not really zstd");
        let err = DataFormat::Auto.resolve(&path).unwrap_err().to_string();
        assert!(err.contains("zstd -dc"), "got: {err}");
        assert!(err.contains("corpus.jsonl.zst"), "got: {err}");

        // The loader refuses it too, even when the format is explicit.
        let err = load_dataset(&path, DataFormat::Jsonl)
            .unwrap_err()
            .to_string();
        assert!(err.contains("zstd -dc"), "got: {err}");
    }

    #[test]
    fn zstd_magic_bytes_are_refused_even_with_a_txt_extension() {
        let dir = TempDir::new("zstd_magic");
        let path = dir.0.join("disguised.txt");
        let mut file = std::fs::File::create(&path).unwrap();
        file.write_all(&ZSTD_MAGIC).unwrap();
        file.write_all(b"rest of a zstd frame").unwrap();
        drop(file);

        let err = load_dataset(&path, DataFormat::Text)
            .unwrap_err()
            .to_string();
        assert!(err.contains("zstd -dc"), "got: {err}");
    }

    #[test]
    fn require_provenance_refuses_missing_licence_and_names_field_and_line() {
        let dir = TempDir::new("provenance_strict");
        let path = dir.file(
            "prov.jsonl",
            concat!(
                "{\"text\":\"ok\",\"source\":\"s\",\"licence\":\"mit\",\"redacted\":false}\n",
                "{\"text\":\"bad\",\"source\":\"s\",\"redacted\":true}\n"
            ),
        );

        let options = DatasetOptions {
            require_provenance: true,
        };
        let mut iter = load_dataset_with(&path, DataFormat::Auto, &options).unwrap();
        assert!(iter.next().unwrap().is_ok());

        let err = iter.next().unwrap().unwrap_err();
        match &err {
            DatasetError::MissingProvenance { line, field } => {
                assert_eq!(*line, 2);
                assert_eq!(*field, "licence");
            }
            other => panic!("expected MissingProvenance, got {:?}", other),
        }
        let message = err.to_string();
        assert!(message.contains("line 2"), "got: {message}");
        assert!(message.contains("licence"), "got: {message}");
        assert!(
            iter.next().is_none(),
            "the loader refuses at the first bad example"
        );
    }

    #[test]
    fn require_provenance_refuses_a_txt_file_at_line_one() {
        let dir = TempDir::new("provenance_text");
        let path = dir.file("corpus.txt", "hello\n");
        let options = DatasetOptions {
            require_provenance: true,
        };

        let err = load_dataset_with(&path, DataFormat::Auto, &options)
            .unwrap()
            .next()
            .unwrap()
            .unwrap_err()
            .to_string();
        assert!(err.contains("line 1"), "got: {err}");
        assert!(err.contains("source"), "got: {err}");
    }

    #[test]
    fn missing_provenance_is_counted_without_the_flag() {
        let dir = TempDir::new("provenance_count");
        let path = dir.file(
            "prov.jsonl",
            concat!(
                "{\"text\":\"a\",\"source\":\"s\",\"licence\":\"mit\",\"redacted\":false}\n",
                "{\"text\":\"b\",\"source\":\"s\",\"redacted\":true}\n",
                "{\"text\":\"c\",\"licence\":\"mit\",\"redacted\":false}\n"
            ),
        );

        let mut iter = load_dataset(&path, DataFormat::Auto).unwrap();
        assert_eq!(collect(&mut iter).len(), 3);
        let stats = iter.stats();
        assert_eq!(stats.examples, 3);
        assert_eq!(stats.missing_licence, 1);
        assert_eq!(stats.missing_source, 1);
        assert_eq!(stats.missing_redacted, 0);
        assert_eq!(stats.missing_total(), 2);

        let summary = stats.provenance_summary().unwrap();
        assert!(summary.contains("source=1"), "got: {summary}");
        assert!(summary.contains("licence=1"), "got: {summary}");
    }

    #[test]
    fn ten_thousand_line_file_is_streamed() {
        let dir = TempDir::new("streaming");
        let path = dir.0.join("big.jsonl");
        {
            let file = std::fs::File::create(&path).unwrap();
            let mut writer = std::io::BufWriter::new(file);
            for i in 0..10_000 {
                writeln!(writer, "{{\"text\":\"line {:05} {}\"}}", i, "x".repeat(80)).unwrap();
            }
            writer.flush().unwrap();
        }
        let file_len = std::fs::metadata(&path).unwrap().len();
        assert!(
            file_len > 500_000,
            "fixture should be large: {} bytes",
            file_len
        );

        let mut iter = load_dataset(&path, DataFormat::Auto).unwrap();

        // Proof of streaming: the first example is produced after reading only
        // the first line (plus BufReader's internal 8 KiB buffer), not the file.
        let first = iter.next().unwrap().unwrap();
        assert!(matches!(first, TrainingExample::Text { .. }));
        assert_eq!(iter.stats().examples, 1);
        assert!(
            iter.bytes_consumed() <= 64 * 1024,
            "first example consumed {} of {} bytes; the loader must not read the whole file",
            iter.bytes_consumed(),
            file_len
        );
        assert!(
            iter.bytes_consumed() < file_len / 4,
            "first example consumed {} of {} bytes",
            iter.bytes_consumed(),
            file_len
        );

        // The rest still streams to completion.
        let remaining = iter.map(|r| r.unwrap()).count();
        assert_eq!(remaining + 1, 10_000);
    }

    #[test]
    fn auto_format_uses_extensions() {
        assert_eq!(
            DataFormat::Auto.resolve(Path::new("a.txt")).unwrap(),
            DataFormat::Text
        );
        assert_eq!(
            DataFormat::Auto.resolve(Path::new("a.jsonl")).unwrap(),
            DataFormat::Jsonl
        );
        assert_eq!(
            DataFormat::Auto.resolve(Path::new("a.json")).unwrap(),
            DataFormat::Jsonl
        );
        assert_eq!(
            DataFormat::Auto.resolve(Path::new("no_extension")).unwrap(),
            DataFormat::Text
        );
    }

    #[test]
    fn from_str_rejects_unknown_values() {
        assert_eq!("auto".parse::<DataFormat>().unwrap(), DataFormat::Auto);
        assert_eq!("jsonl".parse::<DataFormat>().unwrap(), DataFormat::Jsonl);
        assert!("parquet".parse::<DataFormat>().is_err());

        assert_eq!(
            "gemma".parse::<ChatTemplate>().unwrap(),
            ChatTemplate::Gemma
        );
        assert_eq!("lfm".parse::<ChatTemplate>().unwrap(), ChatTemplate::Lfm);
        assert!("llama".parse::<ChatTemplate>().is_err());
    }

    #[test]
    fn tool_calls_are_normalised_and_stable() {
        let raw = serde_json::json!([
            { "function": { "name": "add", "arguments": "{\"b\":2,\"a\":1}" } },
            { "name": "now", "arguments": {} }
        ]);
        let normalized = normalize_tool_calls(&raw);
        assert_eq!(normalized.len(), 2);
        // serde_json sorts object keys, so the rendered JSON is stable.
        assert_eq!(
            compact_json(&normalized[0]),
            "{\"arguments\":{\"a\":1,\"b\":2},\"name\":\"add\"}"
        );
        assert_eq!(
            compact_json(&normalized[1]),
            "{\"arguments\":{},\"name\":\"now\"}"
        );
    }

    #[test]
    fn plain_renders_text_unchanged() {
        let example = TrainingExample::text("hello world");
        assert_eq!(example.render(ChatTemplate::Plain), "hello world");
        assert_eq!(example.render(ChatTemplate::Gemma), "hello world");
    }
}
