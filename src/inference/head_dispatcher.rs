//! Composable heads: nested, tool-like head calls inside the LM head.
//!
//! A [`HeadDispatcher`] owns a stack of active heads. The head on top owns the
//! logits for every decode step: [`HeadDispatcher::route_logits`] applies its
//! mask. When that head is done it is popped, and its encoded output is handed
//! back to the caller to append to the token stream, after which the parent
//! head owns the logits again. An empty stack means the LM head itself owns the
//! logits, so popping the last nested head restores unconstrained LM decoding.
//!
//! This module is the prototype described in
//! `docs/design/composable-heads.md`: the dispatcher, a JSON-ish AST grammar
//! head, and their tests. It is intentionally not wired into the generator yet.

// ---------------------------------------------------------------------------
// Head protocol
// ---------------------------------------------------------------------------

/// A head that can be entered from, and return to, another head.
///
/// A head is entered when the parent samples its [`open_token`] and left when
/// the head samples its [`close_token`]. While it is on top of the
/// [`HeadDispatcher`] stack it owns the logits: [`mask_logits`] is applied to
/// every decode step. Tokens emitted while the head is active are recorded by
/// [`HeadDispatcher::accept`] and converted by [`encode_output`] when the head
/// is popped.
///
/// [`open_token`]: ComposableHead::open_token
/// [`close_token`]: ComposableHead::close_token
/// [`mask_logits`]: ComposableHead::mask_logits
/// [`encode_output`]: ComposableHead::encode_output
pub trait ComposableHead {
    /// Token that enters this head when sampled by the parent.
    fn open_token(&self) -> &str;
    /// Token that leaves this head when sampled while it is active.
    fn close_token(&self) -> &str;
    /// Restrict `logits` to the continuations this head allows.
    ///
    /// Disallowed entries are set to `f32::NEG_INFINITY`; allowed entries are
    /// left untouched so the LM's distribution survives inside the mask.
    fn mask_logits(&self, logits: &mut [f32], state: &HeadState);
    /// Encode the tokens emitted while this head was active into the tokens
    /// that represent the head's output in the stream.
    ///
    /// Token-based heads are the identity. The encoding must be lossless with
    /// respect to the tokens already fed through the model: returning to the
    /// parent never re-prefills, so the KV cache keeps exactly the tokens that
    /// were generated.
    fn encode_output(&self, tokens: &[u32]) -> Vec<u32>;
}

// ---------------------------------------------------------------------------
// Grammar state
// ---------------------------------------------------------------------------

/// Per-frame state handed to the active head.
///
/// `depth` mirrors the dispatcher nesting depth (0 = LM head, 1 = first nested
/// head, ...). `counters` is the active head's own bookkeeping stack; for the
/// JSON-ish grammar head it holds one frame per open container, starting with
/// the root frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HeadState {
    /// Dispatcher nesting depth of the head that owns this state.
    pub depth: usize,
    /// Grammar frame stack (opaque to the dispatcher).
    pub counters: Vec<usize>,
}

impl HeadState {
    /// Fresh state with an empty grammar (root frame only).
    pub fn new() -> Self {
        Self {
            depth: 0,
            counters: vec![ROOT_VALUE],
        }
    }

    /// Fresh state opened at dispatcher depth `depth`.
    pub fn with_depth(depth: usize) -> Self {
        Self {
            depth,
            ..Self::new()
        }
    }

    /// Top grammar frame, if any.
    pub fn top(&self) -> Option<usize> {
        self.counters.last().copied()
    }
}

impl Default for HeadState {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// JSON-ish AST grammar
// ---------------------------------------------------------------------------

/// Token ids of the prototype AST grammar vocabulary.
///
/// The grammar is character-level on purpose: it is the smallest vocabulary
/// that can express nesting, keys, strings and numbers, so the mask logic is
/// visible in the tests. A real AST head maps typed node ids instead (see
/// `AstHead` in `src/inference/formal.rs`).
pub mod ast_tokens {
    pub const LBRACE: u32 = 0;
    pub const RBRACE: u32 = 1;
    pub const LBRACKET: u32 = 2;
    pub const RBRACKET: u32 = 3;
    pub const COLON: u32 = 4;
    pub const COMMA: u32 = 5;
    pub const QUOTE: u32 = 6;
    pub const NUMBER: u32 = 7;
    /// String content (any printable character).
    pub const CHAR: u32 = 8;
    pub const EOS: u32 = 9;
    /// Number of tokens the grammar knows; longer logits are fully masked.
    pub const VOCAB_SIZE: usize = 10;
}

// Grammar frames. The stack starts at ROOT_VALUE and each entry is one open
// frame. Container frames encode both the container kind and what may come
// next, so `{` immediately followed by `}` is distinguishable from `{` `,`
// followed by `}` (a trailing comma, which is invalid).
const ROOT_VALUE: usize = 0;
const ROOT_DONE: usize = 1;
const ROOT_FINISHED: usize = 2;
const OBJ_KEY_OR_CLOSE: usize = 3;
const OBJ_KEY: usize = 4;
const OBJ_COLON: usize = 5;
const OBJ_VALUE: usize = 6;
const OBJ_COMMA_OR_CLOSE: usize = 7;
const ARR_VALUE_OR_CLOSE: usize = 8;
const ARR_VALUE: usize = 9;
const ARR_COMMA_OR_CLOSE: usize = 10;
const STRING: usize = 11;
const IN_NUMBER: usize = 12;

/// State the enclosing frame moves to once a value starts.
fn after_value(state: usize) -> Option<usize> {
    match state {
        ROOT_VALUE => Some(ROOT_DONE),
        OBJ_VALUE => Some(OBJ_COMMA_OR_CLOSE),
        ARR_VALUE | ARR_VALUE_OR_CLOSE => Some(ARR_COMMA_OR_CLOSE),
        _ => None,
    }
}

/// Pure grammar transition: the frame stack after `token`, or `None` if the
/// token is not a valid continuation.
fn transition(counters: &[usize], token: u32) -> Option<Vec<usize>> {
    use ast_tokens::*;

    let mut stack: Vec<usize> = counters.to_vec();

    // A number is a scalar frame: a non-digit token first completes it, then
    // applies to the frame below.
    if stack.last().copied() == Some(IN_NUMBER) && token != NUMBER {
        stack.pop();
    }

    let state = stack.last().copied()?;

    if state == IN_NUMBER {
        // Only reached when the token is another digit.
        return Some(stack);
    }

    if state == STRING {
        return match token {
            QUOTE => {
                stack.pop();
                Some(stack)
            }
            CHAR => Some(stack),
            _ => None,
        };
    }

    if token == EOS {
        if stack.len() == 1 && state == ROOT_DONE {
            stack[0] = ROOT_FINISHED;
            Some(stack)
        } else {
            None
        }
    } else if token == LBRACE {
        let parent = after_value(state)?;
        *stack.last_mut()? = parent;
        stack.push(OBJ_KEY_OR_CLOSE);
        Some(stack)
    } else if token == LBRACKET {
        let parent = after_value(state)?;
        *stack.last_mut()? = parent;
        stack.push(ARR_VALUE_OR_CLOSE);
        Some(stack)
    } else if token == RBRACE {
        if state == OBJ_KEY_OR_CLOSE || state == OBJ_COMMA_OR_CLOSE {
            stack.pop();
            Some(stack)
        } else {
            None
        }
    } else if token == RBRACKET {
        if state == ARR_VALUE_OR_CLOSE || state == ARR_COMMA_OR_CLOSE {
            stack.pop();
            Some(stack)
        } else {
            None
        }
    } else if token == COLON {
        if state == OBJ_COLON {
            *stack.last_mut()? = OBJ_VALUE;
            Some(stack)
        } else {
            None
        }
    } else if token == COMMA {
        match state {
            OBJ_COMMA_OR_CLOSE => {
                *stack.last_mut()? = OBJ_KEY;
                Some(stack)
            }
            ARR_COMMA_OR_CLOSE => {
                *stack.last_mut()? = ARR_VALUE;
                Some(stack)
            }
            _ => None,
        }
    } else if token == QUOTE {
        if state == OBJ_KEY_OR_CLOSE || state == OBJ_KEY {
            // A key: the frame below expects the colon once the string closes.
            *stack.last_mut()? = OBJ_COLON;
            stack.push(STRING);
            Some(stack)
        } else if let Some(parent) = after_value(state) {
            *stack.last_mut()? = parent;
            stack.push(STRING);
            Some(stack)
        } else {
            None
        }
    } else if token == NUMBER {
        let parent = after_value(state)?;
        *stack.last_mut()? = parent;
        stack.push(IN_NUMBER);
        Some(stack)
    } else {
        None
    }
}

/// Grammar-masked head over a tiny JSON-ish node grammar.
///
/// The mask is derived from [`HeadState::counters`] alone, so it is
/// deterministic and side-effect free: [`AstGrammarHead::advance`] is the only
/// way the state moves, and it accepts exactly the tokens
/// [`AstGrammarHead::allows`] reports as valid.
#[derive(Debug, Clone)]
pub struct AstGrammarHead {
    open_token: String,
    close_token: String,
}

impl AstGrammarHead {
    /// Head bounded by `<ast>` ... `</ast>`.
    pub fn new() -> Self {
        Self {
            open_token: "<ast>".to_string(),
            close_token: "</ast>".to_string(),
        }
    }

    /// Head with explicit boundary tokens.
    pub fn with_markers(open: impl Into<String>, close: impl Into<String>) -> Self {
        Self {
            open_token: open.into(),
            close_token: close.into(),
        }
    }

    /// Whether `token` is a grammar-valid continuation of `state`.
    pub fn allows(&self, state: &HeadState, token: u32) -> bool {
        transition(&state.counters, token).is_some()
    }

    /// Advance the grammar by one accepted token.
    ///
    /// Returns `false` (and leaves the state untouched) when the token is not
    /// valid, mirroring the mask.
    pub fn advance(&self, state: &mut HeadState, token: u32) -> bool {
        match transition(&state.counters, token) {
            Some(next) => {
                state.counters = next;
                true
            }
            None => false,
        }
    }

    /// Whether the grammar has accepted a complete value and its EOS.
    pub fn is_finished(&self, state: &HeadState) -> bool {
        state.counters == [ROOT_FINISHED]
    }
}

impl Default for AstGrammarHead {
    fn default() -> Self {
        Self::new()
    }
}

impl ComposableHead for AstGrammarHead {
    fn open_token(&self) -> &str {
        &self.open_token
    }

    fn close_token(&self) -> &str {
        &self.close_token
    }

    fn mask_logits(&self, logits: &mut [f32], state: &HeadState) {
        for (token, logit) in logits.iter_mut().enumerate() {
            if !self.allows(state, token as u32) {
                *logit = f32::NEG_INFINITY;
            }
        }
    }

    fn encode_output(&self, tokens: &[u32]) -> Vec<u32> {
        // Token-based head: the grammar tokens are already the stream.
        tokens.to_vec()
    }
}

// ---------------------------------------------------------------------------
// Dispatcher
// ---------------------------------------------------------------------------

/// One active head on the [`HeadDispatcher`] stack.
pub struct HeadFrame {
    head: Box<dyn ComposableHead>,
    state: HeadState,
    emitted: Vec<u32>,
}

impl HeadFrame {
    /// The head owning this frame.
    pub fn head(&self) -> &dyn ComposableHead {
        self.head.as_ref()
    }

    /// Grammar state of this frame.
    pub fn state(&self) -> &HeadState {
        &self.state
    }

    /// Mutable grammar state, for the generator to advance after a token.
    pub fn state_mut(&mut self) -> &mut HeadState {
        &mut self.state
    }

    /// Tokens emitted while this head was active, not yet encoded.
    pub fn emitted(&self) -> &[u32] {
        &self.emitted
    }
}

/// Stack of active heads; the top head owns the logits.
///
/// The stack starts empty, which is the LM head: [`route_logits`] is a no-op
/// and the LM samples unconstrained. Pushing a head transfers logit ownership
/// to it; popping restores the parent.
///
/// [`route_logits`]: HeadDispatcher::route_logits
#[derive(Default)]
pub struct HeadDispatcher {
    stack: Vec<HeadFrame>,
}

impl HeadDispatcher {
    /// Empty dispatcher: the LM head owns the logits.
    pub fn new() -> Self {
        Self { stack: Vec::new() }
    }

    /// Enter `head`; it owns the logits from the next step on.
    pub fn push(&mut self, head: Box<dyn ComposableHead>) {
        let depth = self.stack.len() + 1;
        self.stack.push(HeadFrame {
            head,
            state: HeadState::with_depth(depth),
            emitted: Vec::new(),
        });
    }

    /// Leave the top head, returning its encoded output.
    ///
    /// The caller appends the returned tokens to the stream. Nothing is
    /// re-prefilled: the head's tokens already occupy KV positions, so the
    /// parent simply continues from the current cache length.
    pub fn pop(&mut self) -> Option<Vec<u32>> {
        let frame = self.stack.pop()?;
        Some(frame.head.encode_output(&frame.emitted))
    }

    /// The head currently owning the logits, if any.
    pub fn active(&self) -> Option<&dyn ComposableHead> {
        self.stack.last().map(|frame| frame.head.as_ref())
    }

    /// Grammar state of the head currently owning the logits.
    pub fn active_state(&self) -> Option<&HeadState> {
        self.stack.last().map(HeadFrame::state)
    }

    /// Mutable grammar state of the active head.
    pub fn active_state_mut(&mut self) -> Option<&mut HeadState> {
        self.stack.last_mut().map(HeadFrame::state_mut)
    }

    /// Number of nested heads; 0 means the LM head owns the logits.
    pub fn depth(&self) -> usize {
        self.stack.len()
    }

    /// Apply the top head's mask to `logits`.
    ///
    /// With an empty stack this is a no-op: the LM head is unconstrained.
    /// Takes `&mut self` because a submitted close token will pop the head
    /// here once the dispatcher is wired into the generator.
    pub fn route_logits(&mut self, logits: &mut [f32]) {
        if let Some(frame) = self.stack.last() {
            frame.head.mask_logits(logits, &frame.state);
        }
    }

    /// Record a token emitted while the top head owns the logits.
    ///
    /// No-op with an empty stack (LM tokens go straight to the stream).
    pub fn accept(&mut self, token: u32) {
        if let Some(frame) = self.stack.last_mut() {
            frame.emitted.push(token);
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::ast_tokens::*;
    use super::*;

    /// Test head that allows exactly one token id.
    struct SingleTokenHead {
        allowed: u32,
        open: String,
        close: String,
    }

    impl SingleTokenHead {
        fn new(allowed: u32) -> Self {
            Self {
                allowed,
                open: format!("<head_{}>", allowed),
                close: format!("</head_{}>", allowed),
            }
        }
    }

    impl ComposableHead for SingleTokenHead {
        fn open_token(&self) -> &str {
            &self.open
        }

        fn close_token(&self) -> &str {
            &self.close
        }

        fn mask_logits(&self, logits: &mut [f32], _state: &HeadState) {
            for (token, logit) in logits.iter_mut().enumerate() {
                if token != self.allowed as usize {
                    *logit = f32::NEG_INFINITY;
                }
            }
        }

        fn encode_output(&self, tokens: &[u32]) -> Vec<u32> {
            tokens.to_vec()
        }
    }

    /// Test head that wraps its output in marker ids on encode.
    struct BracketHead;

    impl ComposableHead for BracketHead {
        fn open_token(&self) -> &str {
            "<bracket>"
        }

        fn close_token(&self) -> &str {
            "</bracket>"
        }

        fn mask_logits(&self, _logits: &mut [f32], _state: &HeadState) {}

        fn encode_output(&self, tokens: &[u32]) -> Vec<u32> {
            let mut out = Vec::with_capacity(tokens.len() + 2);
            out.push(100);
            out.extend_from_slice(tokens);
            out.push(101);
            out
        }
    }

    fn mask_of(state: &HeadState) -> Vec<f32> {
        let head = AstGrammarHead::new();
        let mut logits = vec![0.0f32; VOCAB_SIZE];
        head.mask_logits(&mut logits, state);
        logits
    }

    fn allowed(state: &HeadState, token: u32) -> bool {
        mask_of(state)[token as usize].is_finite()
    }

    fn feed(head: &AstGrammarHead, state: &mut HeadState, tokens: &[u32]) {
        for &token in tokens {
            assert!(
                head.advance(state, token),
                "token {token} rejected from state {:?}",
                state.counters
            );
        }
    }

    #[test]
    fn push_pop_nesting_restores_lm_head() {
        let mut dispatcher = HeadDispatcher::new();
        assert_eq!(dispatcher.depth(), 0);
        assert!(dispatcher.active().is_none());

        // Empty stack = LM head: logits pass through untouched.
        let mut logits = vec![1.0f32; 8];
        dispatcher.route_logits(&mut logits);
        assert_eq!(logits, vec![1.0f32; 8]);

        dispatcher.push(Box::new(SingleTokenHead::new(3)));
        assert_eq!(dispatcher.depth(), 1);
        assert_eq!(
            dispatcher.active().map(|h| h.open_token()),
            Some("<head_3>")
        );
        assert_eq!(dispatcher.active_state().map(|s| s.depth), Some(1));

        let mut logits = vec![1.0f32; 8];
        dispatcher.route_logits(&mut logits);
        assert!(logits[3].is_finite());
        assert!(logits
            .iter()
            .enumerate()
            .all(|(i, l)| i == 3 || !l.is_finite()));

        // Nest a second head: it owns the logits.
        dispatcher.push(Box::new(SingleTokenHead::new(7)));
        assert_eq!(dispatcher.depth(), 2);
        assert_eq!(dispatcher.active_state().map(|s| s.depth), Some(2));
        let mut logits = vec![1.0f32; 8];
        dispatcher.route_logits(&mut logits);
        assert!(logits[7].is_finite());
        assert_eq!(logits[3], f32::NEG_INFINITY);

        // Popping restores the parent head.
        assert_eq!(dispatcher.pop(), Some(Vec::new()));
        assert_eq!(dispatcher.depth(), 1);
        let mut logits = vec![1.0f32; 8];
        dispatcher.route_logits(&mut logits);
        assert!(logits[3].is_finite());
        assert_eq!(logits[7], f32::NEG_INFINITY);

        // Popping the last head restores the LM head.
        assert_eq!(dispatcher.pop(), Some(Vec::new()));
        assert_eq!(dispatcher.depth(), 0);
        let mut logits = vec![1.0f32; 8];
        dispatcher.route_logits(&mut logits);
        assert_eq!(logits, vec![1.0f32; 8]);
        assert_eq!(dispatcher.pop(), None);
    }

    #[test]
    fn ast_mask_allows_valid_and_blocks_invalid_continuations() {
        let head = AstGrammarHead::new();
        let mut state = HeadState::new();

        // A value must come first: `{` is valid, `]` is not.
        assert!(allowed(&state, LBRACE));
        assert!(!allowed(&state, RBRACKET));
        assert!(!allowed(&state, RBRACE));
        assert!(!allowed(&state, EOS));

        // `{` then `}` is a valid empty object...
        assert!(head.advance(&mut state, LBRACE));
        assert!(allowed(&state, RBRACE));
        // ...while `{` then `]` is not.
        assert!(!allowed(&state, RBRACKET));

        // `}` closes it; then EOS is the only way out.
        assert!(head.advance(&mut state, RBRACE));
        assert!(allowed(&state, EOS));
        assert!(!allowed(&state, LBRACE));
        assert!(!allowed(&state, COMMA));

        assert!(head.advance(&mut state, EOS));
        assert!(head.is_finished(&state));
        for token in 0..VOCAB_SIZE as u32 {
            assert!(!allowed(&state, token), "token {token} allowed after EOS");
        }
    }

    #[test]
    fn ast_mask_tracks_keys_strings_and_arrays() {
        let head = AstGrammarHead::new();
        let mut state = HeadState::new();

        // `{` `"` starts a key; only string content or the closing quote.
        feed(&head, &mut state, &[LBRACE, QUOTE]);
        assert!(allowed(&state, CHAR));
        assert!(allowed(&state, QUOTE));
        assert!(!allowed(&state, COLON));
        assert!(!allowed(&state, LBRACE));

        // Closing the key demands a colon, then a value.
        feed(&head, &mut state, &[QUOTE]);
        assert!(allowed(&state, COLON));
        assert!(!allowed(&state, COMMA));
        feed(&head, &mut state, &[COLON]);
        assert!(allowed(&state, LBRACKET));
        assert!(allowed(&state, LBRACE));
        assert!(allowed(&state, QUOTE));
        assert!(allowed(&state, NUMBER));
        assert!(!allowed(&state, RBRACE));

        // `[` accepts values and `]`, never `}`.
        feed(&head, &mut state, &[LBRACKET]);
        assert!(allowed(&state, RBRACKET));
        assert!(!allowed(&state, RBRACE));

        // A number completes on a non-digit: `,` is then valid, `]` too.
        feed(&head, &mut state, &[NUMBER, NUMBER]);
        assert!(allowed(&state, NUMBER));
        assert!(allowed(&state, COMMA));
        assert!(allowed(&state, RBRACKET));
        assert!(!allowed(&state, COLON));

        // No trailing comma: after `,` only a value, not `]`.
        feed(&head, &mut state, &[COMMA]);
        assert!(!allowed(&state, RBRACKET));
        assert!(allowed(&state, NUMBER));

        // Finish the array/object and end the document.
        feed(&head, &mut state, &[NUMBER, RBRACKET, RBRACE, EOS]);
        assert!(head.is_finished(&state));
    }

    #[test]
    fn ast_encoding_is_identity_for_token_based_heads() {
        let head = AstGrammarHead::new();
        assert_eq!(head.encode_output(&[]), Vec::<u32>::new());
        assert_eq!(head.encode_output(&[1, 2, 3]), vec![1, 2, 3]);
        assert_eq!(
            head.encode_output(&[LBRACE, QUOTE, CHAR, QUOTE, RBRACE]),
            vec![LBRACE, QUOTE, CHAR, QUOTE, RBRACE]
        );
    }

    #[test]
    fn nested_output_is_encoded_on_pop() {
        let mut dispatcher = HeadDispatcher::new();
        dispatcher.push(Box::new(BracketHead));
        dispatcher.accept(4);
        dispatcher.accept(5);
        assert_eq!(dispatcher.pop(), Some(vec![100, 4, 5, 101]));
    }

    #[test]
    fn dispatcher_and_grammar_are_deterministic() {
        let head = AstGrammarHead::new();
        let tokens = [
            LBRACE, QUOTE, CHAR, QUOTE, COLON, LBRACKET, NUMBER, COMMA, NUMBER, RBRACKET, RBRACE,
            EOS,
        ];

        let run = || {
            let mut state = HeadState::new();
            let mut masks = Vec::new();
            for &token in &tokens {
                masks.push(mask_of(&state));
                assert!(head.advance(&mut state, token));
            }
            (state, masks)
        };

        let (state_a, masks_a) = run();
        let (state_b, masks_b) = run();
        assert_eq!(state_a, state_b);
        assert_eq!(masks_a, masks_b);

        // Route twice from the same dispatcher: the second mask is identical.
        let mut dispatcher = HeadDispatcher::new();
        dispatcher.push(Box::new(AstGrammarHead::new()));
        let mut first = vec![0.0f32; VOCAB_SIZE];
        let mut second = vec![0.0f32; VOCAB_SIZE];
        dispatcher.route_logits(&mut first);
        dispatcher.route_logits(&mut second);
        assert_eq!(first, second);
    }
}
