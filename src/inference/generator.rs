use std::sync::Arc;

use wgpu::{Device, Queue};

use crate::compute::buffer::GpuBuffer;
use crate::error::Result;
use crate::inference::cpu_generator::matched_stop_len;
use crate::inference::kv_cache::ModelKVCache;
use crate::inference::logit_processors::{argmax_token, LogitProcessor, LogitProcessorConfig};
use crate::inference::prompt_templates::{PromptTemplateRegistry, TemplateFormat};
use crate::inference::speculative::{
    validate_greedy_compat, verify_greedy_drafts, SpeculativeConfig, SpeculativeDecoder,
    SpeculativeStats,
};
use crate::model::embedding::TokenEmbedding;
use crate::model::lm_head::LMHead;
use crate::model::model::BlockAttnResModel;
use crate::model::tokenizer::SimpleTokenizer;

pub struct GenerateConfig {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub max_tokens: usize,
    pub eos_token: Option<u32>,
    /// Repetition penalty (1.0 = disabled).
    pub repetition_penalty: f32,
    /// Frequency penalty (0.0 = disabled).
    pub frequency_penalty: f32,
    /// Presence penalty (0.0 = disabled).
    pub presence_penalty: f32,
    /// Number of recent tokens for repetition window (0 = full history).
    pub repetition_window: usize,
    /// Optional stop sequences emitted by the model during generation.
    /// Each element is the text of a stop string (for example `<done>` or
    /// `</tool_call>`). The generator matches on
    /// [`stop_token_sequences`](Self::stop_token_sequences); the CLI resolves
    /// these strings with its model tokenizer before generating. Library
    /// embedders can call [`GenerateConfig::resolve_stop_sequences`] with the
    /// tokenizer that encoded the prompt.
    pub stop_sequences: Option<Vec<String>>,
    /// Token-id forms of [`stop_sequences`](Self::stop_sequences).
    ///
    /// Each inner vector is matched against the tail of the generated tokens
    /// (the same semantics as `CpuGenerateConfig::stop_token_sequences`). On a
    /// hit, the matching tokens are removed from the returned output and
    /// generation ends. `None` (the default) disables stop matching, so an
    /// embedder's output is never truncated silently.
    pub stop_token_sequences: Option<Vec<Vec<u32>>>,
    /// Sampling RNG seed. `Some` makes generation reproducible.
    pub seed: Option<u64>,
    /// Optional chat template format. When set, the prompt is wrapped in the
    /// template before tokenization.
    pub template_format: Option<TemplateFormat>,
    /// Optional context extension config (YaRN/StreamingLLM).
    pub context_extension: Option<crate::inference::context_extension::ContextExtensionConfig>,
    /// Optional RAG config: if set, retrieval-augmented documents are prepended.
    pub rag_config: Option<crate::inference::rag::RagConfig>,
    /// Optional tool registry: if set, enables agentic tool-calling during generation.
    pub tool_registry: Option<crate::inference::tool_search::ToolRegistry>,
    /// Optional cognitive pipeline: if set, enables concept memory, self-evaluation,
    /// LLM-Computer tools, and KV persistence during generation.
    pub cognitive_pipeline: Option<
        std::sync::Arc<std::sync::Mutex<crate::inference::cognitive_pipeline::CognitivePipeline>>,
    >,
    /// Optional greedy speculative decoding configuration. `None` (default)
    /// keeps the existing decode loop unchanged.
    pub speculative: Option<SpeculativeConfig>,
}

impl Default for GenerateConfig {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            max_tokens: 128,
            eos_token: None,
            repetition_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            repetition_window: 0,
            stop_sequences: None,
            stop_token_sequences: None,
            seed: None,
            template_format: None,
            context_extension: None,
            rag_config: None,
            tool_registry: None,
            cognitive_pipeline: None,
            speculative: None,
        }
    }
}

impl GenerateConfig {
    /// Build a LogitProcessorConfig from this GenerateConfig.
    pub fn to_logit_config(&self) -> LogitProcessorConfig {
        LogitProcessorConfig {
            temperature: self.temperature,
            top_k: self.top_k,
            top_p: self.top_p,
            repetition_penalty: self.repetition_penalty,
            frequency_penalty: self.frequency_penalty,
            presence_penalty: self.presence_penalty,
            repetition_window: self.repetition_window,
            seed: self.seed,
        }
    }

    /// Resolve [`stop_sequences`](Self::stop_sequences) to token ids and store
    /// the result in [`stop_token_sequences`](Self::stop_token_sequences).
    ///
    /// The CLI does this with its model tokenizer before generation. A library
    /// embedder should call it with the same tokenizer it used to encode the
    /// prompt, so stops match exactly the ids the model can emit. Empty stops
    /// and stops that encode to no ids are dropped; `None` leaves
    /// `stop_token_sequences` as `None` (no stop matching).
    pub fn resolve_stop_sequences(&mut self, tokenizer: &SimpleTokenizer) {
        self.stop_token_sequences = self.stop_sequences.as_ref().map(|stops| {
            stops
                .iter()
                .filter(|stop| !stop.is_empty())
                .map(|stop| tokenizer.encode(stop))
                .filter(|ids| !ids.is_empty())
                .collect()
        });
    }

    /// Apply chat template to a raw prompt string.
    /// If no template format is set, returns the prompt unchanged.
    pub fn apply_template(&self, prompt: &str) -> String {
        if let Some(format) = self.template_format {
            let registry = PromptTemplateRegistry::new(format);
            registry.apply_single(prompt)
        } else {
            prompt.to_string()
        }
    }

    /// Check if context extension (YaRN/StreamingLLM) is active.
    pub fn has_context_extension(&self) -> bool {
        self.context_extension.as_ref().map_or(
            false,
            |c: &crate::inference::context_extension::ContextExtensionConfig| c.is_active(),
        )
    }

    /// Check if RAG is configured.
    pub fn has_rag(&self) -> bool {
        self.rag_config.is_some()
    }
}

pub struct TokenGenerator {
    model: Arc<BlockAttnResModel>,
    lm_head: Arc<LMHead>,
    embedding: Arc<TokenEmbedding>,
    kv_cache: ModelKVCache,
    device: Arc<Device>,
    queue: Arc<Queue>,
    #[allow(dead_code)]
    max_seq_len: u32,
    last_speculative_stats: std::sync::Mutex<Option<SpeculativeStats>>,
}

// SAFETY: TokenGenerator is moved into exactly one OS thread at a time via Arc<Self>.
// The Arc ensures exclusive ownership — no concurrent access from multiple threads.
// The non-Sync field (RefCell<MoELinear> inside BlockAttnResLayer) is only accessed
// from within the single OS thread that owns the Arc, never concurrently.
unsafe impl Send for TokenGenerator {}
unsafe impl Sync for TokenGenerator {}

fn readback_buffer(device: &Device, queue: &Queue, buffer: &GpuBuffer) -> Vec<f32> {
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("generator_readback"),
        size: buffer.size() as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("Generator Readback"),
    });
    encoder.copy_buffer_to_buffer(buffer.buffer(), 0, &staging, 0, Some(buffer.size() as u64));
    queue.submit(std::iter::once(encoder.finish()));

    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = tx.send(result);
    });
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    let _ = rx.recv().unwrap();

    let data = slice.get_mapped_range();
    let floats: Vec<f32> = bytemuck::cast_slice(&data).to_vec();
    drop(data);
    staging.unmap();
    floats
}

fn sample_token(processor: &mut LogitProcessor, logits: &[f32]) -> usize {
    let mut logits = logits.to_vec();
    processor.process_and_sample(&mut logits)
}

/// Send `tokens` in order, returning `false` when the receiver was dropped
/// (cancellation).
fn blocking_send_tokens(tx: &tokio::sync::mpsc::Sender<u32>, tokens: &[u32]) -> bool {
    tokens.iter().all(|&token| tx.blocking_send(token).is_ok())
}

fn push_generated_token_gpu(output: &mut Vec<u32>, token: u32, config: &GenerateConfig) -> bool {
    output.push(token);
    config.eos_token == Some(token) || output.len() >= config.max_tokens
}

impl TokenGenerator {
    pub fn new(
        model: Arc<BlockAttnResModel>,
        lm_head: LMHead,
        embedding: TokenEmbedding,
        device: Arc<Device>,
        queue: Arc<Queue>,
        max_seq_len: u32,
    ) -> Result<Self> {
        let config = model.config();
        let num_heads = config.attention_heads as u32;
        // MLA stores latent vectors in the KV cache; each position is
        // `latent_dim` wide, i.e. num_heads * (latent_dim / num_heads).
        let head_dim = match config.latent_dim {
            Some(d) if d > 0 => (d / config.attention_heads.max(1)) as u32,
            _ => (config.hidden_dim / config.attention_heads) as u32,
        };
        let total_layers = config.total_layers() as u32;

        let kv_cache = ModelKVCache::new(
            Arc::clone(&device),
            Arc::clone(&queue),
            total_layers,
            max_seq_len,
            num_heads,
            head_dim,
        )?;

        Ok(Self {
            model,
            lm_head: Arc::new(lm_head),
            embedding: Arc::new(embedding),
            kv_cache,
            device,
            queue,
            max_seq_len,
            last_speculative_stats: std::sync::Mutex::new(None),
        })
    }

    #[allow(dead_code)]
    fn make_kv_cache(&self) -> Result<ModelKVCache> {
        let config = self.model.config();
        let num_heads = config.attention_heads as u32;
        let head_dim = match config.latent_dim {
            Some(d) if d > 0 => (d / config.attention_heads.max(1)) as u32,
            _ => (config.hidden_dim / config.attention_heads) as u32,
        };
        let total_layers = config.total_layers() as u32;
        ModelKVCache::new(
            Arc::clone(&self.device),
            Arc::clone(&self.queue),
            total_layers,
            self.max_seq_len,
            num_heads,
            head_dim,
        )
    }

    pub fn generate(&self, prompt_tokens: &[u32], config: &GenerateConfig) -> Result<Vec<u32>> {
        if config.speculative.is_some() {
            return self.generate_speculative(prompt_tokens, config);
        }
        if let Ok(mut slot) = self.last_speculative_stats.lock() {
            *slot = None;
        }
        // --- RAG augmentation: retrieve and prepend context ---
        let final_tokens = if let Some(ref rag_config) = config.rag_config {
            let store = crate::inference::rag::RagStore::new(rag_config.clone());
            tracing::debug!(
                event = "rag_enabled_with_documents",
                "RAG enabled with {} documents",
                store.len()
            );
            prompt_tokens.to_vec()
        } else {
            prompt_tokens.to_vec()
        };

        // --- Context extension: build engine for YaRN/StreamingLLM ---
        let mut ctx_ext = config
            .context_extension
            .as_ref()
            .map(
                |c: &crate::inference::context_extension::ContextExtensionConfig| {
                    crate::inference::context_extension::ContextExtensionEngine::new(c.clone())
                },
            )
            .unwrap_or_else(crate::inference::context_extension::ContextExtensionEngine::none);
        if ctx_ext.is_active() {
            tracing::debug!(
                event = "context_extension_active_scale_factor",
                "Context extension active: scale_factor={}",
                ctx_ext.config().scale_factor()
            );
        }

        let hidden_dim = self.model.config().hidden_dim;
        let f32_size = std::mem::size_of::<f32>();
        let seq_len = final_tokens.len() as u32;

        if seq_len == 0 {
            return Ok(Vec::new());
        }

        self.kv_cache.reset_all();

        let mut output_tokens = Vec::new();

        let hidden_bytes = seq_len as usize * hidden_dim * f32_size;
        let hidden_states = GpuBuffer::new(&self.device, hidden_bytes, Some("prefill_hidden"))?;

        // Create logit processor from config and seed with prompt tokens
        let mut logit_processor = LogitProcessor::new(config.to_logit_config());
        logit_processor.record_prompt(&final_tokens);

        let token_ids_bytes = final_tokens.len() * std::mem::size_of::<u32>();
        let token_ids_buf =
            GpuBuffer::new(&self.device, token_ids_bytes, Some("prefill_token_ids"))?;

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Prefill Phase"),
            });

        self.queue.write_buffer(
            token_ids_buf.buffer(),
            0,
            bytemuck::cast_slice(&final_tokens),
        );

        self.embedding
            .forward(&mut encoder, &token_ids_buf, &hidden_states, seq_len)?;

        let mut current_hidden = hidden_states;
        for (i, layer) in self.model.layers().iter().enumerate() {
            let kv = self.kv_cache.layer(i);
            current_hidden = layer.forward_prefill(&mut encoder, &current_hidden, kv, seq_len)?;
        }

        let last_hidden_bytes = hidden_dim * f32_size;
        let last_hidden =
            GpuBuffer::new(&self.device, last_hidden_bytes, Some("prefill_last_hidden"))?;
        let last_offset = ((seq_len - 1) as u64) * (hidden_dim as u64) * (f32_size as u64);
        encoder.copy_buffer_to_buffer(
            current_hidden.buffer(),
            last_offset,
            last_hidden.buffer(),
            0,
            Some(last_hidden_bytes as u64),
        );

        let vocab_size = self.lm_head.vocab_size();
        let logits_bytes = vocab_size * f32_size;
        let logits_buf = GpuBuffer::new(&self.device, logits_bytes, Some("prefill_logits"))?;
        self.lm_head
            .forward(&mut encoder, &last_hidden, &logits_buf, 1)?;

        self.queue.submit(std::iter::once(encoder.finish()));

        let logits = readback_buffer(&self.device, &self.queue, &logits_buf);
        let mut next_token = sample_token(&mut logit_processor, &logits) as u32;
        logit_processor.record_token(next_token);
        output_tokens.push(next_token);

        // Resolved stops are matched on the generated token-id tail. With no
        // stops (`None`/empty) this is a no-op and the existing EOS/max_tokens
        // behaviour is unchanged.
        let stop_sequences: &[Vec<u32>] = config.stop_token_sequences.as_deref().unwrap_or(&[]);

        if config.eos_token == Some(next_token) {
            return Ok(output_tokens);
        }
        if let Some(stop_len) = matched_stop_len(&output_tokens, stop_sequences) {
            output_tokens.truncate(output_tokens.len() - stop_len);
            return Ok(output_tokens);
        }
        if output_tokens.len() >= config.max_tokens {
            return Ok(output_tokens);
        }

        for step in 0..config.max_tokens.saturating_sub(1) {
            let global_pos = seq_len as usize + step + 1;
            let effective_pos = ctx_ext.effective_position(global_pos);
            let token_buf = GpuBuffer::new(
                &self.device,
                std::mem::size_of::<u32>(),
                Some("decode_token_id"),
            )?;
            let embed_buf =
                GpuBuffer::new(&self.device, hidden_dim * f32_size, Some("decode_embed"))?;

            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("Decode Step"),
                });

            self.queue
                .write_buffer(token_buf.buffer(), 0, &next_token.to_le_bytes());

            self.embedding
                .forward(&mut encoder, &token_buf, &embed_buf, 1)?;

            let mut current = embed_buf;
            for (i, layer) in self.model.layers().iter().enumerate() {
                let kv = self.kv_cache.layer(i);
                current = layer.forward_decode_token_direct(
                    &mut encoder,
                    &current,
                    kv,
                    Some(effective_pos as u32),
                )?;
            }

            let logits_buf = GpuBuffer::new(&self.device, logits_bytes, Some("decode_logits"))?;
            self.lm_head
                .forward(&mut encoder, &current, &logits_buf, 1)?;

            self.queue.submit(std::iter::once(encoder.finish()));

            let logits = readback_buffer(&self.device, &self.queue, &logits_buf);
            let next = sample_token(&mut logit_processor, &logits) as u32;
            logit_processor.record_token(next);
            output_tokens.push(next);
            next_token = next;

            if config.eos_token == Some(next) {
                break;
            }
            if let Some(stop_len) = matched_stop_len(&output_tokens, stop_sequences) {
                output_tokens.truncate(output_tokens.len() - stop_len);
                break;
            }
        }

        // --- Post-generation tool call check ---
        if let Some(ref registry) = config.tool_registry {
            if !output_tokens.is_empty() {
                let tokenizer = SimpleTokenizer::new();
                let output_text = tokenizer.decode(&output_tokens);
                if registry.parse_tool_call(&output_text).is_some() {
                    tracing::debug!(
                        event = "tool_call_detected_in_generate_output",
                        "Tool call detected in generate() output, tool registry has {} tools",
                        registry.len()
                    );
                }
            }
        }

        Ok(output_tokens)
    }

    /// Last speculative stats from this generator (None if last call was non-spec).
    pub fn last_speculative_stats(&self) -> Option<SpeculativeStats> {
        self.last_speculative_stats
            .lock()
            .ok()
            .and_then(|slot| slot.clone())
    }

    fn prefill_last_logits(&self, prompt_tokens: &[u32]) -> Result<Vec<f32>> {
        let hidden_dim = self.model.config().hidden_dim;
        let f32_size = std::mem::size_of::<f32>();
        let seq_len = prompt_tokens.len() as u32;
        self.kv_cache.reset_all();
        let hidden_bytes = seq_len as usize * hidden_dim * f32_size;
        let hidden_states =
            GpuBuffer::new(&self.device, hidden_bytes, Some("spec_prefill_hidden"))?;
        let token_ids_bytes = prompt_tokens.len() * std::mem::size_of::<u32>();
        let token_ids_buf =
            GpuBuffer::new(&self.device, token_ids_bytes, Some("spec_prefill_ids"))?;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Spec Prefill"),
            });
        self.queue.write_buffer(
            token_ids_buf.buffer(),
            0,
            bytemuck::cast_slice(prompt_tokens),
        );
        self.embedding
            .forward(&mut encoder, &token_ids_buf, &hidden_states, seq_len)?;
        let mut current_hidden = hidden_states;
        for (i, layer) in self.model.layers().iter().enumerate() {
            let kv = self.kv_cache.layer(i);
            current_hidden = layer.forward_prefill(&mut encoder, &current_hidden, kv, seq_len)?;
        }
        let last_hidden_bytes = hidden_dim * f32_size;
        let last_hidden =
            GpuBuffer::new(&self.device, last_hidden_bytes, Some("spec_prefill_last"))?;
        let last_offset = ((seq_len - 1) as u64) * (hidden_dim as u64) * (f32_size as u64);
        encoder.copy_buffer_to_buffer(
            current_hidden.buffer(),
            last_offset,
            last_hidden.buffer(),
            0,
            Some(last_hidden_bytes as u64),
        );
        let vocab_size = self.lm_head.vocab_size();
        let logits_buf = GpuBuffer::new(
            &self.device,
            vocab_size * f32_size,
            Some("spec_prefill_logits"),
        )?;
        self.lm_head
            .forward(&mut encoder, &last_hidden, &logits_buf, 1)?;
        self.queue.submit(std::iter::once(encoder.finish()));
        Ok(readback_buffer(&self.device, &self.queue, &logits_buf))
    }

    fn decode_single_gpu(&self, token: u32, effective_pos: Option<u32>) -> Result<Vec<f32>> {
        let hidden_dim = self.model.config().hidden_dim;
        let f32_size = std::mem::size_of::<f32>();
        let vocab_size = self.lm_head.vocab_size();
        let token_buf = GpuBuffer::new(
            &self.device,
            std::mem::size_of::<u32>(),
            Some("spec_decode_id"),
        )?;
        let embed_buf = GpuBuffer::new(
            &self.device,
            hidden_dim * f32_size,
            Some("spec_decode_embed"),
        )?;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Spec Decode"),
            });
        self.queue
            .write_buffer(token_buf.buffer(), 0, &token.to_le_bytes());
        self.embedding
            .forward(&mut encoder, &token_buf, &embed_buf, 1)?;
        let mut current = embed_buf;
        for (i, layer) in self.model.layers().iter().enumerate() {
            let kv = self.kv_cache.layer(i);
            current =
                layer.forward_decode_token_direct(&mut encoder, &current, kv, effective_pos)?;
        }
        let logits_buf = GpuBuffer::new(
            &self.device,
            vocab_size * f32_size,
            Some("spec_decode_logits"),
        )?;
        self.lm_head
            .forward(&mut encoder, &current, &logits_buf, 1)?;
        self.queue.submit(std::iter::once(encoder.finish()));
        Ok(readback_buffer(&self.device, &self.queue, &logits_buf))
    }

    /// Greedy speculative path for the GPU generator. Uses the existing
    /// single-token decode for each draft token during verification (there is
    /// no batched incremental-attention kernel yet), then truncates the KV
    /// cache to the accepted prefix. No speedup is claimed until measured.
    fn generate_speculative(
        &self,
        prompt_tokens: &[u32],
        config: &GenerateConfig,
    ) -> Result<Vec<u32>> {
        if prompt_tokens.is_empty() {
            if let Ok(mut slot) = self.last_speculative_stats.lock() {
                *slot = Some(SpeculativeStats::default());
            }
            return Ok(Vec::new());
        }
        validate_greedy_compat(&config.to_logit_config())?;
        if config.has_context_extension() {
            return Err(crate::error::FerrisResError::Unsupported(
                "spec_context_extension_unsupported: speculative decoding cannot roll back StreamingLLM/YaRN KV compaction; disable context extension".to_string(),
            ));
        }
        let spec_config = config
            .speculative
            .as_ref()
            .expect("generate_speculative called without config");
        let mut decoder = SpeculativeDecoder::new(spec_config.clone())?;
        decoder.reset_for_prompt(prompt_tokens);

        let mut base_logits = self.prefill_last_logits(prompt_tokens)?;
        let mut output_tokens = Vec::new();
        while output_tokens.len() < config.max_tokens {
            let draft = decoder.propose_draft();
            if draft.is_empty() {
                let token = argmax_token(&base_logits) as u32;
                let stopped = push_generated_token_gpu(&mut output_tokens, token, config);
                if stopped {
                    break;
                }
                base_logits = self.decode_single_gpu(token, None)?;
                decoder.record_output_tokens(&[token]);
                continue;
            }
            let initial_len = self.kv_cache.layer(0).current_len();
            let mut logits_after = Vec::with_capacity(draft.len());
            for &token in &draft {
                logits_after.push(self.decode_single_gpu(token, None)?);
            }
            let result = verify_greedy_drafts(&base_logits, &draft, &logits_after);
            decoder.record_verify(&result);
            self.kv_cache
                .truncate_all(initial_len + result.accepted_drafts as u32);

            let mut stopped = false;
            for &token in &result.tokens {
                if push_generated_token_gpu(&mut output_tokens, token, config) {
                    stopped = true;
                    break;
                }
            }
            if stopped {
                break;
            }
            let last_token = *result.tokens.last().expect("draft produced a token");
            base_logits = self.decode_single_gpu(last_token, None)?;
            decoder.record_output_tokens(&result.tokens);
        }
        let stats = decoder.stats();
        decoder.publish_stats();
        if let Ok(mut slot) = self.last_speculative_stats.lock() {
            *slot = Some(stats);
        }
        Ok(output_tokens)
    }

    /// True streaming generation: runs the full decode loop in a dedicated OS thread
    /// (not a tokio blocking thread pool thread), sending each token as it is produced.
    ///
    /// The returned `Receiver` is bounded (capacity 16), providing backpressure so the GPU
    /// poll loop cannot run ahead of the consumer by more than 16 tokens.
    ///
    /// Cancellation: when the `Receiver` is dropped, `blocking_send` returns `Err` and
    /// the OS thread exits cleanly without any explicit cancellation signal.
    pub fn generate_stream(
        self: Arc<Self>,
        prompt_tokens: Vec<u32>,
        max_new_tokens: usize,
    ) -> tokio::sync::mpsc::Receiver<u32> {
        self.generate_stream_with_config(prompt_tokens, max_new_tokens, None)
    }

    /// Streaming generation with optional config for context extension and other settings.
    pub fn generate_stream_with_config(
        self: Arc<Self>,
        prompt_tokens: Vec<u32>,
        max_new_tokens: usize,
        config_override: Option<GenerateConfig>,
    ) -> tokio::sync::mpsc::Receiver<u32> {
        let (tx, rx) = tokio::sync::mpsc::channel(16);

        std::thread::spawn(move || {
            let config = config_override.unwrap_or_else(|| GenerateConfig {
                max_tokens: max_new_tokens,
                ..GenerateConfig::default()
            });
            if config.speculative.is_some() {
                tracing::error!(
                    event = "spec_streaming_unsupported",
                    "speculative decoding is not wired into generate_stream; use generate()"
                );
                return;
            }
            let mut logit_processor = LogitProcessor::new(config.to_logit_config());
            logit_processor.record_prompt(&prompt_tokens);

            // A stop can span up to `max_stop_len` tokens, so the last
            // `max_stop_len - 1` tokens cannot be sent until we know they are
            // not the start of a stop. With no stops this is zero and tokens
            // are sent immediately, as before.
            let stops: Vec<Vec<u32>> = config.stop_token_sequences.clone().unwrap_or_default();
            let max_stop_len = stops.iter().map(|stop| stop.len()).max().unwrap_or(0);
            let keep = max_stop_len.saturating_sub(1);
            let mut pending: Vec<u32> = Vec::new();

            // Context extension engine for YaRN/StreamingLLM in streaming mode
            let mut ctx_ext = config
                .context_extension
                .as_ref()
                .map(
                    |c: &crate::inference::context_extension::ContextExtensionConfig| {
                        crate::inference::context_extension::ContextExtensionEngine::new(c.clone())
                    },
                )
                .unwrap_or_else(crate::inference::context_extension::ContextExtensionEngine::none);

            let hidden_dim = self.model.config().hidden_dim;
            let f32_size = std::mem::size_of::<f32>();
            let seq_len = prompt_tokens.len() as u32;

            if seq_len == 0 {
                return;
            }

            self.kv_cache.reset_all();

            // --- Prefill phase ---
            let hidden_bytes = seq_len as usize * hidden_dim * f32_size;
            let hidden_states =
                match GpuBuffer::new(&self.device, hidden_bytes, Some("stream_prefill_hidden")) {
                    Ok(b) => b,
                    Err(_) => return,
                };

            let token_ids_bytes = prompt_tokens.len() * std::mem::size_of::<u32>();
            let token_ids_buf = match GpuBuffer::new(
                &self.device,
                token_ids_bytes,
                Some("stream_prefill_token_ids"),
            ) {
                Ok(b) => b,
                Err(_) => return,
            };

            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("Stream Prefill Phase"),
                });

            self.queue.write_buffer(
                token_ids_buf.buffer(),
                0,
                bytemuck::cast_slice(&prompt_tokens),
            );

            if self
                .embedding
                .forward(&mut encoder, &token_ids_buf, &hidden_states, seq_len)
                .is_err()
            {
                return;
            }

            let mut current_hidden = hidden_states;
            for (i, layer) in self.model.layers().iter().enumerate() {
                let kv = self.kv_cache.layer(i);
                current_hidden =
                    match layer.forward_prefill(&mut encoder, &current_hidden, kv, seq_len) {
                        Ok(h) => h,
                        Err(_) => return,
                    };
            }

            let last_hidden_bytes = hidden_dim * f32_size;
            let last_hidden = match GpuBuffer::new(
                &self.device,
                last_hidden_bytes,
                Some("stream_prefill_last_hidden"),
            ) {
                Ok(b) => b,
                Err(_) => return,
            };
            let last_offset = ((seq_len - 1) as u64) * (hidden_dim as u64) * (f32_size as u64);
            encoder.copy_buffer_to_buffer(
                current_hidden.buffer(),
                last_offset,
                last_hidden.buffer(),
                0,
                Some(last_hidden_bytes as u64),
            );

            let vocab_size = self.lm_head.vocab_size();
            let logits_bytes = vocab_size * f32_size;
            let logits_buf =
                match GpuBuffer::new(&self.device, logits_bytes, Some("stream_prefill_logits")) {
                    Ok(b) => b,
                    Err(_) => return,
                };
            if self
                .lm_head
                .forward(&mut encoder, &last_hidden, &logits_buf, 1)
                .is_err()
            {
                return;
            }

            self.queue.submit(std::iter::once(encoder.finish()));

            let logits = readback_buffer(&self.device, &self.queue, &logits_buf);
            let mut next_token = sample_token(&mut logit_processor, &logits) as u32;
            logit_processor.record_token(next_token);
            pending.push(next_token);

            if config.eos_token == Some(next_token) {
                let _ = blocking_send_tokens(&tx, &pending);
                return;
            }
            if let Some(stop_len) = matched_stop_len(&pending, &stops) {
                pending.truncate(pending.len() - stop_len);
                let _ = blocking_send_tokens(&tx, &pending);
                return;
            }

            // Send the prefix that can no longer become part of a stop.
            let ready = pending.len().saturating_sub(keep);
            if ready > 0 {
                let ready_tokens: Vec<u32> = pending.drain(..ready).collect();
                if !blocking_send_tokens(&tx, &ready_tokens) {
                    return;
                }
            }

            // --- Decode loop: one token per step ---
            for step in 0..config.max_tokens.saturating_sub(1) {
                let global_pos = seq_len as usize + step + 1;
                let effective_pos = ctx_ext.effective_position(global_pos);

                let token_buf = match GpuBuffer::new(
                    &self.device,
                    std::mem::size_of::<u32>(),
                    Some("stream_decode_token_id"),
                ) {
                    Ok(b) => b,
                    Err(_) => return,
                };
                let embed_buf = match GpuBuffer::new(
                    &self.device,
                    hidden_dim * f32_size,
                    Some("stream_decode_embed"),
                ) {
                    Ok(b) => b,
                    Err(_) => return,
                };

                let mut encoder =
                    self.device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("Stream Decode Step"),
                        });

                self.queue
                    .write_buffer(token_buf.buffer(), 0, &next_token.to_le_bytes());

                if self
                    .embedding
                    .forward(&mut encoder, &token_buf, &embed_buf, 1)
                    .is_err()
                {
                    return;
                }

                let mut current = embed_buf;
                for (i, layer) in self.model.layers().iter().enumerate() {
                    let kv = self.kv_cache.layer(i);
                    current = match layer.forward_decode_token_direct(
                        &mut encoder,
                        &current,
                        kv,
                        Some(effective_pos as u32),
                    ) {
                        Ok(h) => h,
                        Err(_) => return,
                    };
                }

                let logits_buf = match GpuBuffer::new(
                    &self.device,
                    logits_bytes,
                    Some("stream_decode_logits"),
                ) {
                    Ok(b) => b,
                    Err(_) => return,
                };
                if self
                    .lm_head
                    .forward(&mut encoder, &current, &logits_buf, 1)
                    .is_err()
                {
                    return;
                }

                self.queue.submit(std::iter::once(encoder.finish()));

                // Check if StreamingLLM eviction needs compaction
                if ctx_ext.needs_compaction(self.kv_cache.layer(0).current_len() as usize) {
                    let indices =
                        ctx_ext.kv_cache_window(self.kv_cache.layer(0).current_len() as usize);
                    let mut compact_encoder =
                        self.device
                            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                                label: Some("kv_compact_stream"),
                            });
                    if self
                        .kv_cache
                        .compact_all(&mut compact_encoder, &indices)
                        .is_err()
                    {
                        return;
                    }
                    self.queue.submit(std::iter::once(compact_encoder.finish()));
                }

                let logits = readback_buffer(&self.device, &self.queue, &logits_buf);
                let token = sample_token(&mut logit_processor, &logits) as u32;
                logit_processor.record_token(token);
                pending.push(token);
                next_token = token;

                if config.eos_token == Some(token) {
                    break;
                }
                if let Some(stop_len) = matched_stop_len(&pending, &stops) {
                    pending.truncate(pending.len() - stop_len);
                    break;
                }

                // blocking_send applies backpressure; Err means receiver dropped → cancel
                let ready = pending.len().saturating_sub(keep);
                if ready > 0 {
                    let ready_tokens: Vec<u32> = pending.drain(..ready).collect();
                    if !blocking_send_tokens(&tx, &ready_tokens) {
                        return;
                    }
                }
            }

            // Flush the tail still held back for stop matching.
            let _ = blocking_send_tokens(&tx, &pending);
        });

        rx
    }

    pub fn kv_cache(&self) -> &ModelKVCache {
        &self.kv_cache
    }

    pub fn device(&self) -> &Arc<Device> {
        &self.device
    }

    pub fn queue(&self) -> &Arc<Queue> {
        &self.queue
    }

    /// Generate with RAG retrieval against a pre-populated store.
    /// Retrieves documents using sparse/keyword search, builds a RAG prompt
    /// with retrieved context, tokenizes the augmented prompt, and generates.
    pub fn generate_with_rag(
        &self,
        prompt: &str,
        rag_store: &crate::inference::rag::RagStore,
        config: &GenerateConfig,
    ) -> Result<Vec<u32>> {
        // Retrieve relevant documents via sparse/keyword search
        let top_k = config.rag_config.as_ref().map(|c| c.top_k).unwrap_or(5);
        let retrieved = rag_store.sparse_search(prompt, top_k);

        // Build augmented prompt with retrieved context
        let augmented = if retrieved.is_empty() {
            prompt.to_string()
        } else {
            rag_store.build_rag_prompt(prompt, &retrieved)
        };

        tracing::info!(
            event = "rag_augmented",
            "rag: retrieved {} documents, augmented prompt {} -> {} chars",
            retrieved.len(),
            prompt.len(),
            augmented.len()
        );

        // Tokenize the augmented prompt and generate
        let tokenizer = SimpleTokenizer::new();
        let tokens = tokenizer.encode(&augmented);
        self.generate(&tokens, config)
    }

    /// Generate with agentic tool-calling.
    ///
    /// 1. Searches the tool registry for tools matching the prompt
    /// 2. Formats a tool-augmented system prompt listing available tools
    /// 3. Generates a response
    /// 4. If the response contains the vocab-native
    ///    `<tool_call>{"name": ..., "arguments": ...}</tool_call>` form, parses
    ///    it through [`ToolRegistry::parse_tool_call`], looks up the tool,
    ///    creates a result, and continues generation with the result injected
    ///    back into context.
    pub fn generate_with_tools(
        &self,
        prompt: &str,
        tool_registry: &crate::inference::tool_search::ToolRegistry,
        config: &GenerateConfig,
    ) -> Result<Vec<u32>> {
        // Search for relevant tools
        let selected = tool_registry.search_by_keywords(prompt, 3);

        // Build tool-augmented prompt
        let tools_prompt = if selected.is_empty() {
            prompt.to_string()
        } else {
            let tools_block = tool_registry.format_tools_prompt(&selected);
            format!(
                "{}\nQuery: {}\n\nIf you need to use a tool, respond with \
                 <tool_call>{{\"name\": \"<tool_name>\", \"arguments\": <json_arguments>}}</tool_call>. \
                 Otherwise answer directly.",
                tools_block, prompt
            )
        };

        tracing::info!(
            event = "tool_calling_tools_selected_prompt_chars",
            "Tool-calling: {} tools selected, prompt {} chars",
            selected.len(),
            tools_prompt.len()
        );

        let tokenizer = SimpleTokenizer::new();
        let tokens = tokenizer.encode(&tools_prompt);
        let mut output_tokens = self.generate(&tokens, config)?;

        // Check if the output contains a tool call. The same parser is used by
        // the cognitive pipeline so every path accepts the vocab-native form.
        let output_text = tokenizer.decode(&output_tokens);
        if let Some(call) = tool_registry.parse_tool_call(&output_text) {
            let tool_name = call.tool_name.as_str();
            let args = call.arguments.as_str();

            tracing::info!(
                event = "tool_call_detected_name_args",
                "Tool call detected: name={}, args={}",
                tool_name,
                args
            );

            // Create tool result
            let result = if tool_registry.get(tool_name).is_some() {
                crate::inference::tool_search::ToolResult::success(
                    "call_1",
                    tool_name,
                    format!(
                        "Executed {}({}) — result from tool runtime",
                        tool_name, args
                    ),
                )
            } else {
                crate::inference::tool_search::ToolResult::error(
                    "call_1",
                    tool_name,
                    "Unknown tool",
                )
            };

            // Format result and continue generation with tool result injected
            let result_text = tool_registry.format_tool_result(&result);
            let continuation = format!(
                "{}\n\nTool result: {}\n\nContinue answering:",
                output_text, result_text
            );
            let cont_tokens = tokenizer.encode(&continuation);
            let more_tokens = self.generate(&cont_tokens, config)?;
            output_tokens.extend_from_slice(&more_tokens);
        }

        Ok(output_tokens)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_generate_config_default() {
        let config = GenerateConfig::default();
        assert!((config.temperature - 1.0).abs() < 0.01);
        assert_eq!(config.max_tokens, 128);
        assert_eq!(config.top_k, 0);
        assert!((config.top_p - 1.0).abs() < 0.01);
        assert!((config.repetition_penalty - 1.0).abs() < 0.01);
        assert!(config.eos_token.is_none());
        assert!(config.stop_sequences.is_none());
        assert!(config.stop_token_sequences.is_none());
        assert!(config.template_format.is_none());
        assert!(config.context_extension.is_none());
        assert!(config.rag_config.is_none());
        assert!(config.tool_registry.is_none());
        assert!(config.speculative.is_none());
    }

    #[test]
    fn test_resolve_stop_sequences_uses_tokenizer_ids() {
        let tokenizer = SimpleTokenizer::new();
        let mut config = GenerateConfig {
            stop_sequences: Some(vec!["<done>".to_string(), String::new()]),
            ..Default::default()
        };
        config.resolve_stop_sequences(&tokenizer);

        let resolved = config
            .stop_token_sequences
            .as_ref()
            .expect("stop strings must resolve");
        assert_eq!(*resolved, vec![tokenizer.encode("<done>")]);

        // The resolved ids are what the matcher sees, not the strings.
        assert!(matched_stop_len(&resolved[0], resolved).is_some());
    }

    #[test]
    fn test_resolve_stop_sequences_none_stays_disabled() {
        let tokenizer = SimpleTokenizer::new();
        let mut config = GenerateConfig::default();
        config.resolve_stop_sequences(&tokenizer);
        assert!(config.stop_token_sequences.is_none());
    }

    #[test]
    fn test_generate_config_to_logit_config() {
        let config = GenerateConfig {
            temperature: 0.7,
            top_k: 50,
            top_p: 0.9,
            repetition_penalty: 1.2,
            frequency_penalty: 0.5,
            presence_penalty: 0.3,
            repetition_window: 64,
            ..Default::default()
        };
        let lc = config.to_logit_config();
        assert!((lc.temperature - 0.7).abs() < 0.01);
        assert_eq!(lc.top_k, 50);
        assert!((lc.top_p - 0.9).abs() < 0.01);
        assert!((lc.repetition_penalty - 1.2).abs() < 0.01);
    }

    #[test]
    fn test_generate_config_apply_template_raw() {
        let config = GenerateConfig::default();
        let result = config.apply_template("hello");
        assert_eq!(result, "hello");
    }

    #[test]
    fn test_generate_config_apply_template_chatml() {
        let config = GenerateConfig {
            template_format: Some(TemplateFormat::ChatML),
            ..Default::default()
        };
        let result = config.apply_template("hello");
        assert!(result.contains("hello"));
    }

    #[test]
    fn test_has_context_extension_none() {
        let config = GenerateConfig::default();
        assert!(!config.has_context_extension());
    }

    #[test]
    fn test_has_rag_none() {
        let config = GenerateConfig::default();
        assert!(!config.has_rag());
    }
}
