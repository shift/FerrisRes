use clap::{Parser, Subcommand, ValueEnum};
use ferrisres::compute::{ElementWiseOp, GpuBuffer, MatMulOp, RmsNormOp, SoftmaxOp};
use ferrisres::model::gemma_mapper::{
    self, load_gemma4_model_gguf, load_gemma4_model_mmap, DistillationCheckpoint, Gemma4Config,
    Gemma4Teacher,
};
use ferrisres::model::tokenizer::HfTokenizer;
use ferrisres::training::dataset::{load_dataset_with, ChatTemplate, DataFormat, DatasetOptions};
use ferrisres::{
    BlockAttnResConfig, BlockAttnResModel, DeviceProfile, SimpleTokenizer, WgpuCompute,
};
use std::sync::Arc;
use std::time::Instant;
use tracing::{info, warn};

#[derive(Parser)]
#[command(
    name = "ferrisres",
    version,
    about = "Block AttnRes runtime for SLM/LLM training and inference"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

/// CLI spelling of the loop KV mode persisted in a checkpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum KvSharingArg {
    #[value(name = "per_visit")]
    PerVisit,
    #[value(name = "first_visit_shared")]
    FirstVisitShared,
}

impl From<KvSharingArg> for ferrisres::model::cpu_block_attn_res::KvSharing {
    fn from(value: KvSharingArg) -> Self {
        match value {
            KvSharingArg::PerVisit => Self::PerVisit,
            KvSharingArg::FirstVisitShared => Self::FirstVisitShared,
        }
    }
}

/// CLI spelling of the speculative draft type. Default is off; only the
/// fixed-pool ngram-mod drafter is implemented.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum SpecTypeArg {
    #[value(name = "ngram-mod")]
    NgramMod,
}

#[derive(Subcommand)]
enum Commands {
    Info,

    /// List every GPU adapter the backend enumerates.
    ///
    /// The index is the value `WGPU_ADAPTER_INDEX` takes, after sorting by name
    /// and filtering software adapters (unless `FERRISRES_ALLOW_SOFTWARE=1`).
    Devices {
        /// Emit JSON instead of a table.
        #[arg(long)]
        json: bool,
    },

    /// Build and inspect the 32k source tokenizer.
    ///
    /// `train` writes `tokenizer.json`, `special_tokens.json`,
    /// `sample-manifest.jsonl` and `SHA256SUMS`. Training is deterministic:
    /// the corpus is sorted by path and hashed before the BPE is trained.
    Tokenizer {
        #[command(subcommand)]
        command: TokenizerCommand,
    },

    /// Launch one worker process per GPU adapter.
    ///
    /// Refuses when fewer usable adapters exist than `--world-size`. Each child
    /// gets `WGPU_ADAPTER_INDEX=i` and `--rank i --world-size N` appended.
    Workers {
        #[arg(long, default_value_t = 1)]
        world_size: usize,
        /// Include software (CPU) adapters; off by default.
        #[arg(long)]
        allow_software: bool,
        /// Directory for per-rank evidence JSON. Defaults to a temp directory.
        #[arg(long)]
        evidence_dir: Option<String>,
        /// Child command and arguments, after `--`.
        #[arg(last = true, required = true)]
        command: Vec<String>,
    },

    /// Train the f32 reference model on a text or JSONL corpus.
    ///
    /// One step is next-token prediction over a `--seq-len` window. Because the
    /// reference forward has no batch axis, `--batch-size` windows are averaged
    /// into one Adam step. Checkpoints are written to `--output`.
    Train {
        #[arg(long, default_value_t = 512)]
        hidden_dim: usize,
        /// Number of transformer layers is `num_blocks * block_size`.
        #[arg(long, default_value_t = 8)]
        num_blocks: usize,
        /// Number of transformer layers is `num_blocks * block_size`.
        #[arg(long, default_value_t = 8)]
        block_size: usize,
        /// Attention heads. Defaults to `hidden_dim / head_dim`.
        #[arg(long)]
        heads: Option<usize>,
        /// Key/value heads (MQA uses 1). Defaults to `--heads`.
        #[arg(long)]
        kv_heads: Option<usize>,
        /// Width of one attention head. 64 unless set.
        #[arg(long, default_value_t = 64)]
        head_dim: usize,
        /// FFN width per expert. Defaults to `4 * hidden_dim`.
        #[arg(long)]
        intermediate: Option<usize>,
        /// Applications of the stored layer stack (looped depth).
        /// `1` is a plain transformer; the weights are shared, never copied.
        #[arg(long, default_value_t = 1)]
        visits: usize,
        /// How loop visits share the KV cache: `per_visit` (the original
        /// behaviour) or `first_visit_shared`. Shared KV is learned behaviour,
        /// but the f32 trainer still runs per-visit attention, so
        /// `first_visit_shared` is refused with a named error rather than
        /// training a mode the weights were not trained for.
        #[arg(long, value_enum, default_value = "per_visit")]
        kv_sharing: KvSharingArg,
        /// Positions each later visit keeps in its own ring in shared-KV
        /// decode. Only `infer` uses it; `train` refuses a non-zero value.
        #[arg(long, default_value_t = 0)]
        local_window: usize,
        /// Experts per FFN block, top-1 routed. `1` is dense.
        #[arg(long, default_value_t = 1)]
        experts: usize,
        /// Tie the LM head to the embedding table (one parameter tensor).
        #[arg(long)]
        tie_embeddings: bool,
        /// Refuse to train when the exact parameter count differs from this
        /// target by more than `--target-tolerance` (fraction, default 5%).
        #[arg(long)]
        target_params: Option<usize>,
        #[arg(long, default_value_t = 0.05)]
        target_tolerance: f64,
        /// Epochs to run from the resume point. One epoch is one pass over
        /// the corpus (`ceil(windows / batch_size)` steps). Prefer --tokens for
        /// unattended runs; an epoch-based schedule larger than the safety cap
        /// is refused.
        #[arg(long, default_value_t = 0)]
        epochs: u32,
        /// Target tokens for this run, over the resume point. Takes precedence
        /// over --epochs: steps = ceil(tokens / (batch_size * seq_len)). This
        /// is the knob that keeps a 5M-token job 1,221 steps instead of four
        /// epochs of a 205M-token shard.
        #[arg(long)]
        tokens: Option<u64>,
        /// Windows averaged into one optimizer step.
        #[arg(long, default_value_t = 32)]
        batch_size: u32,
        #[arg(long, default_value_t = 0.001)]
        learning_rate: f64,
        /// Text or JSONL corpus. Required: there is no built-in corpus.
        #[arg(long)]
        data: Option<String>,
        /// Training-data format: `auto`, `text`, `jsonl` or `tokens`.
        /// `tokens` reads a packed `shards/*.bin` stream of little-endian
        /// `u16` ids from `corpus build`, with `--vocab` as the vocabulary.
        #[arg(long, default_value = "auto")]
        data_format: DataFormat,
        /// Chat template for structured examples (see `distill`).
        #[arg(long, default_value = "gemma")]
        chat_template: ChatTemplate,
        /// Window length in tokens.
        #[arg(long, default_value_t = 128)]
        seq_len: usize,
        /// Vocabulary size; the byte tokenizer produces ids in `0..259`.
        #[arg(long, default_value_t = 259)]
        vocab: usize,
        /// Initialisation seed. Deterministic for a fixed seed and corpus.
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Save a checkpoint every N steps. Zero disables periodic saves.
        #[arg(long, default_value_t = 100)]
        checkpoint_every: u64,
        /// Checkpoint path, written periodically and at the end.
        #[arg(long, default_value = "train_checkpoint.bin")]
        output: String,
        /// Restore model and Adam state, then train `--epochs` more epochs.
        #[arg(long)]
        resume: Option<String>,
        /// Log one loss line every N steps. Zero logs only first and last.
        #[arg(long, default_value_t = 1)]
        log_every: u64,
        /// Not supported by the f32 reference trainer; rejected when set.
        #[arg(long)]
        lora_rank: Option<usize>,
        /// Training device: `cpu` (the f32 reference) or `gpu` (wgpu graph).
        /// `WGPU_ADAPTER_INDEX` selects the adapter for `gpu`.
        #[arg(long, default_value = "cpu")]
        device: String,
        /// Training precision: `f32` (default), `bf16` or `ternary`.
        /// `bf16` and `ternary` keep an f32 master and train through a
        /// straight-through estimator; quantised post-hoc conversion is not
        /// used.
        #[arg(long, default_value = "f32")]
        precision: String,
        /// Weights sharing one ternary scale: `64` (default) or `128`.
        /// Unused unless `--precision ternary`.
        #[arg(long, default_value_t = 64)]
        ternary_group_size: usize,
        /// Refresh the ternary/bf16 forward copy every N optimizer steps.
        /// `1` reproduces the historical per-step refresh; the default lets the
        /// quantised copy lag while the f32 master still receives every
        /// gradient. The final step always refreshes.
        #[arg(long, default_value_t = 10)]
        ternary_refresh_every: u64,
        /// Where to rebuild the ternary forward copy: `device` (a WGSL pass,
        /// default, no PCIe readback) or `host` (read the master back and
        /// quantise on the CPU; the fallback path).
        #[arg(long, default_value = "device")]
        ternary_quantise: String,
        /// A HuggingFace `tokenizer.json`. Without it the built-in byte
        /// tokenizer (259 ids) is used. The model vocabulary follows this file.
        #[arg(long)]
        tokenizer: Option<String>,
    },

    /// Export an FRTRAIN1 training checkpoint to an inference-ready model.
    ///
    /// With `--format safetensors` (default) writes `<output>.safetensors` and
    /// `<output>.json` in the convention `model::checkpoint::load_model` reads.
    /// With `--format gguf` writes a single GGUF v3 file `<output>.gguf`.
    Export {
        /// FRTRAIN1 checkpoint written by `train`.
        #[arg(long)]
        checkpoint: String,
        /// Output prefix. Writes `<output>.safetensors` + `<output>.json`, or
        /// `<output>.gguf` for `--format gguf`.
        #[arg(long)]
        output: String,
        /// Output format: `safetensors` (default) or `gguf`.
        #[arg(long, default_value = "safetensors")]
        format: String,
        /// Tensor storage: `f32` (default), `f16` or `q8_0`. GGUF only;
        /// `q4_k_m` and ternary are not implemented and are refused by name.
        #[arg(long, default_value = "f32")]
        quant: String,
        /// Optional `tokenizer.json` (or its artefact directory) to record
        /// tokenizer name/version/sha256 metadata in a GGUF export.
        #[arg(long)]
        tokenizer: Option<String>,
    },

    /// Run inference on a prompt using a Block AttnRes model.
    ///
    /// Use --model-path to load a real model, or omit for a blank skeleton model.
    Infer {
        /// Path to a distilled/GGUF model file to load. Omit to use a blank skeleton model.
        #[arg(long)]
        model_path: Option<String>,
        /// Model config preset: e2b, e4b, 12b, 27b, 27b-mm, 26b-a4b, llama3-8b, llama3-70b, mistral-7b, mixtral-8x7b, phi3-mini, qwen2-7b.
        /// Required when using --model-path. Ignored for skeleton models.
        #[arg(long, default_value = "e2b")]
        config: String,
        /// Path to model config.json (HuggingFace format). When provided, overrides --config preset
        /// with the actual model config, including per-layer parameters.
        #[arg(long)]
        config_path: Option<String>,
        /// Model file format: safetensors or gguf. Only used with --model-path.
        #[arg(long, default_value = "safetensors")]
        model_format: String,
        /// Path to tokenizer.json (HuggingFace format). Recommended when using --model-path.
        #[arg(long)]
        tokenizer: Option<String>,
        #[arg(long, default_value_t = 512)]
        hidden_dim: usize,
        #[arg(long, default_value_t = 8)]
        num_blocks: usize,
        #[arg(long, default_value_t = 8)]
        block_size: usize,
        #[arg(long)]
        prompt: String,
        #[arg(long, default_value_t = 64)]
        max_tokens: usize,
        #[arg(long, default_value_t = 0.7)]
        temperature: f64,
        #[arg(long)]
        template: Option<String>,
        #[arg(long)]
        yarn_scale: Option<f32>,
        #[arg(long)]
        image: Option<String>,
        /// Enable FerrisRes Armor (security filtering).
        #[arg(long)]
        armor: bool,
        /// Enable cognitive pipeline (concept memory + self-evaluation + LLM-Computer).
        #[arg(long)]
        cognitive: bool,
        /// Path to persist concept memory.
        #[arg(long)]
        concepts_path: Option<String>,
        /// Enable Hull-KV cache persistence.
        #[arg(long)]
        persist_kv: bool,
        /// Path to persist KV cache.
        #[arg(long)]
        kv_path: Option<String>,
        /// Reuse the attention K/V of an unchanged prompt prefix, persisted in this directory.
        /// Opt-in: off unless this flag is passed. Entries are keyed by the model artefact
        /// fingerprint and runtime config, the tokenizer hash/version and the principal
        /// ($FERRISRES_PRINCIPAL, else $USER), so no prefix is shared across principals.
        #[arg(long)]
        prefix_cache: Option<String>,
        /// In-memory budget for the prefix KV cache, in bytes. Entries beyond it are evicted LRU.
        #[arg(long, default_value_t = 64 * 1024 * 1024)]
        cache_budget_bytes: usize,
        /// Load as FerrisRes student model (Block AttnRes + MoE with ternary weights).
        /// Converts Gemma 4 weights to student architecture on load.
        #[arg(long)]
        student: bool,
        /// Number of MoE experts per layer when using --student (default: 2 for RAM efficiency).
        #[arg(long, default_value_t = 2)]
        moe_experts: usize,
        /// Path to LoRA adapters (.lora.bin) to merge into student model before inference.
        /// Dequantize → merge LoRA → re-quantize, then run at full decode speed.
        #[arg(long)]
        lora_path: Option<String>,
        /// Looped depth: how many times the stored layer stack is applied per
        /// token. Defaults to the loaded checkpoint's trained `visits`. A
        /// mismatch is logged and the flag wins.
        #[arg(long)]
        visits: Option<usize>,
        /// How loop visits share the KV cache: `per_visit` (the original
        /// behaviour and the default) or `first_visit_shared`. A checkpoint
        /// saved with a different mode is refused by
        /// `load_model_with_kv_sharing`, naming both settings.
        #[arg(long, value_enum, default_value = "per_visit")]
        kv_sharing: KvSharingArg,
        /// In `first_visit_shared` mode, positions each later visit keeps in
        /// its own ring. Must match the checkpoint. Supports at most two
        /// visits: the ring is per layer, not per visit.
        #[arg(long, default_value_t = 0)]
        local_window: usize,
        /// Speculative draft type (default off). Currently only `ngram-mod`.
        /// Greedy-only: requires --temperature 0 and no sampling/penalty knobs.
        #[arg(long, value_enum)]
        spec_type: Option<SpecTypeArg>,
        /// ngram-mod context length (tokens hashed together).
        #[arg(long, default_value_t = 4)]
        spec_ngram_mod_n_match: usize,
        /// ngram-mod minimum draft length (shorter chains are discarded).
        #[arg(long, default_value_t = 1)]
        spec_ngram_mod_n_min: usize,
        /// ngram-mod maximum draft length.
        #[arg(long, default_value_t = 8)]
        spec_ngram_mod_n_max: usize,
        /// log2 of the fixed ngram-mod hash-pool size (22 = 16 MiB).
        #[arg(long, default_value_t = 22)]
        spec_ngram_mod_table_bits: u32,
        /// Share one ngram-mod hash pool across requests (serve path).
        #[arg(long)]
        spec_ngram_mod_shared_pool: bool,
    },

    /// GPU microbenchmark: matmul, RMSNorm, softmax and elementwise kernels.
    ///
    /// GPU-only. This subcommand never runs the CPU ternary model, so the
    /// shape flags below are accepted for compatibility but unused. For the
    /// CPU model — ternary kernels, decode/prefill and per-layer attention and
    /// FFN timings — run `cargo bench --bench ternary_kernels`.
    Benchmark {
        /// Accepted for compatibility; unused by this GPU benchmark.
        #[arg(long, default_value_t = 512)]
        hidden_dim: usize,
        /// Accepted for compatibility; unused by this GPU benchmark.
        #[arg(long, default_value_t = 8)]
        num_blocks: usize,
        /// Accepted for compatibility; unused by this GPU benchmark.
        #[arg(long, default_value_t = 8)]
        block_size: usize,
        #[arg(long, default_value_t = 100)]
        iterations: u32,
    },

    /// Distill a Gemma 4 model into Block AttnRes format.
    Distill {
        /// Path to Gemma 4 safetensors file.
        #[arg(long)]
        model_path: String,
        /// Model config: e2b, e4b, 12b, 27b, 27b-mm, 26b-a4b, llama3-8b, llama3-70b, mistral-7b, mixtral-8x7b, phi3-mini, qwen2-7b.
        #[arg(long, default_value = "e2b")]
        config: String,
        /// Sequence length for training.
        #[arg(long, default_value_t = 512)]
        seq_len: usize,
        /// Number of distillation steps.
        #[arg(long, default_value_t = 1000)]
        steps: usize,
        /// Learning rate for Block Summary trainable weights.
        #[arg(long, default_value_t = 0.0001)]
        learning_rate: f64,
        /// KL divergence temperature.
        #[arg(long, default_value_t = 2.0)]
        temperature: f64,
        /// Path to training data (text file, one doc per line).
        #[arg(long)]
        data: Option<String>,
        /// Training-data format: `auto` (choose by file extension), `text`
        /// (the whole file is one example) or `jsonl` (one JSON object per
        /// line, either `{"text": ...}` or `{"messages": [...]}`).
        /// zstd input is refused; decompress it with `zstd -dc` first.
        #[arg(long, default_value = "auto")]
        data_format: DataFormat,
        /// Chat template used to render structured examples: `gemma`
        /// (`<start_of_turn>` turns), `qwen` (`<|im_start|>` ChatML), `lfm`
        /// (`<|startoftext|>` plus ChatML) or `plain` (`role: content` lines).
        /// `text` examples are never re-rendered, so a `.txt` corpus is
        /// unaffected by this flag.
        #[arg(long, default_value = "gemma")]
        chat_template: ChatTemplate,
        /// Refuse to run when any example is missing `source`, `licence` or
        /// `redacted`; the error names the line number and the missing field.
        /// Without this flag missing fields are counted and reported once at
        /// the end.
        #[arg(long)]
        require_provenance: bool,
        /// Output path for distilled model.
        #[arg(long, default_value = "distilled_model.bin")]
        output: String,
        /// Log loss every N steps.
        #[arg(long, default_value_t = 1)]
        log_every: usize,
        /// Resume from checkpoint.
        #[arg(long)]
        resume: Option<String>,
        /// Enable FerrisRes Armor (security filtering).
        #[arg(long)]
        armor: bool,
        /// Armor config file path (default: armor.toml).
        #[arg(long)]
        armor_config: Option<String>,
        /// Model file format: safetensors or gguf.
        #[arg(long, default_value = "safetensors")]
        model_format: String,
        /// Path to tokenizer.json (HuggingFace format).
        #[arg(long)]
        tokenizer: Option<String>,
        /// Save checkpoint every N steps.
        #[arg(long, default_value_t = 100)]
        checkpoint_every: usize,
        /// Auto-stop when loss doesn't improve by this fraction for N steps.
        /// E.g. --converge 0.001 means stop if loss doesn't drop by 0.1% for
        /// --converge-patience steps. Set to 0 to disable (default).
        #[arg(long, default_value_t = 0.0)]
        converge: f64,
        /// Number of steps with no improvement before stopping (requires --converge > 0).
        #[arg(long, default_value_t = 50)]
        converge_patience: usize,
    },

    /// Evaluate teacher/student perplexity or a held-out native checkpoint.
    ///
    /// Held-out mode: `--checkpoint <prefix> --tokenizer <tokenizer.json>
    /// --data <file.txt|file.jsonl>`. It validates the tokenizer against the
    /// checkpoint config, scores deterministic windows with the CPU forward (or
    /// GPU when no opt-in MoE flag is active), and reports tokens scored,
    /// mean NLL, perplexity, tokens/s and the active ablation flags.
    ///
    /// The legacy Gemma path (`--model-path ... --config e2b --text ...`)
    /// remains available when no `--data`/`--tokenizer`/`--checkpoint` is given.
    Evaluate {
        /// Path to Gemma 4 safetensors file (legacy inline path).
        #[arg(long)]
        model_path: Option<String>,
        /// Legacy Gemma config preset: e2b, e4b, 12b, 27b, 27b-mm, 26b-a4b.
        #[arg(long, default_value = "e2b")]
        config: String,
        /// Text to evaluate on (legacy inline Gemma path).
        #[arg(long)]
        text: Option<String>,
        /// Native Block-Moe-Res checkpoint prefix or .safetensors path.
        #[arg(long, alias = "model")]
        checkpoint: Option<String>,
        /// Path to tokenizer.json (or its artefact directory).
        #[arg(long)]
        tokenizer: Option<String>,
        /// Held-out text, JSONL or packed token-shard file.
        #[arg(long)]
        data: Option<String>,
        /// Data format: `auto`, `text`, `jsonl` or `tokens`.
        #[arg(long, default_value = "auto")]
        data_format: DataFormat,
        /// Chat template for structured JSONL examples.
        #[arg(long, default_value = "gemma")]
        chat_template: ChatTemplate,
        /// Input window length in tokens for held-out evaluation.
        #[arg(long, default_value_t = 128)]
        seq_len: usize,
        /// Window stride; defaults to `seq_len - 1`.
        #[arg(long)]
        stride: Option<usize>,
        /// Held-out device: `cpu` (default) or `gpu`.
        #[arg(long, default_value = "cpu")]
        device: String,
        /// Emit the evaluation record as JSON.
        #[arg(long)]
        json: bool,
    },

    /// Run one evaluation suite and write the fixed record shape.
    ///
    /// Currently implements `--suite tokenizer` (round-trip and fertility on
    /// fixtures; no trained model required). Writes the record described in
    /// `docs/eval-runner.md` to `--out`, prints counts, and exits non-zero when
    /// any case fails.
    Eval {
        /// Suite name (`tokenizer`). Unknown and empty suites are refused.
        #[arg(long)]
        suite: String,
        /// Model/config/tokenizer artefact path. For the tokenizer suite this
        /// may be a tokenizer artefact directory or tokenizer.json.
        #[arg(long)]
        model: std::path::PathBuf,
        /// Path to tokenizer.json or its artefact directory.
        #[arg(long)]
        tokenizer: Option<std::path::PathBuf>,
        /// Optional tokenizer fixture suite JSON; defaults to built-in fixtures.
        #[arg(long)]
        fixtures: Option<std::path::PathBuf>,
        /// Repeats of every case; a single run is one data point.
        #[arg(long, default_value_t = 1)]
        repeats: u32,
        /// Seed recorded in the record (tokenizer cases are deterministic).
        #[arg(long, default_value_t = 0)]
        seed: u64,
        /// Device recorded in the record.
        #[arg(long, default_value = "cpu")]
        device: String,
        /// Destination JSON record.
        #[arg(long)]
        out: std::path::PathBuf,
    },

    /// Start the OpenAI-compatible API server.
    Serve {
        /// Path to model file (safetensors or GGUF).
        #[arg(long)]
        model_path: Option<String>,
        /// Model config preset: e2b, e4b, 12b, 27b, 27b-mm, 26b-a4b, llama3-8b, llama3-70b, mistral-7b, mixtral-8x7b, phi3-mini, qwen2-7b.
        #[arg(long, default_value = "e2b")]
        config: String,
        /// Model file format: safetensors or gguf.
        #[arg(long, default_value = "safetensors")]
        model_format: String,
        /// Path to tokenizer.json (HuggingFace format).
        #[arg(long)]
        tokenizer: Option<String>,
        /// Host to bind to.
        #[arg(long, default_value = "0.0.0.0")]
        host: String,
        /// Port to listen on.
        #[arg(long, default_value_t = 8080)]
        port: u16,
        /// Model name for the API.
        #[arg(long, default_value = "ferrisres")]
        model_name: String,
        /// Enable FerrisRes Armor (security filtering).
        #[arg(long)]
        armor: bool,
        /// Enable cognitive pipeline.
        #[arg(long)]
        cognitive: bool,
        /// Path to persist concept memory.
        #[arg(long)]
        concepts_path: Option<String>,
        /// Speculative draft type (default off). Currently only `ngram-mod`.
        /// Serve requests run greedy (temperature 0) when speculative is on.
        #[arg(long, value_enum)]
        spec_type: Option<SpecTypeArg>,
        /// ngram-mod context length (tokens hashed together).
        #[arg(long, default_value_t = 4)]
        spec_ngram_mod_n_match: usize,
        /// ngram-mod minimum draft length (shorter chains are discarded).
        #[arg(long, default_value_t = 1)]
        spec_ngram_mod_n_min: usize,
        /// ngram-mod maximum draft length.
        #[arg(long, default_value_t = 8)]
        spec_ngram_mod_n_max: usize,
        /// log2 of the fixed ngram-mod hash-pool size (22 = 16 MiB).
        #[arg(long, default_value_t = 22)]
        spec_ngram_mod_table_bits: u32,
        /// Share one ngram-mod hash pool across requests.
        #[arg(long)]
        spec_ngram_mod_shared_pool: bool,
    },

    /// Build, verify, inspect, or sample a reproducible token corpus.
    Corpus {
        #[command(subcommand)]
        command: ferrisres::corpus::CorpusCommand,
    },

    /// Generate or validate synthetic SFT/tool-trace text via a hosted endpoint.
    ///
    /// Hosted text generation produces SFT/tool-trace text ONLY; it cannot
    /// produce teacher hidden states or KD logits. Provider base URL/API key/
    /// model come from env vars or a local gitignored config file, never CLI
    /// flags, and are not written into provenance.
    Synthetic {
        #[command(subcommand)]
        command: ferrisres::synthetic::SyntheticCommand,
    },
}

#[derive(Subcommand)]
enum TokenizerCommand {
    /// Train a BPE tokenizer with byte fallback and no normalisation.
    Train {
        /// Corpus directory or single file.
        #[arg(long)]
        corpus: std::path::PathBuf,
        /// Requested vocabulary size, including the 256 bytes and the specials.
        #[arg(long, default_value_t = 32768)]
        vocab: usize,
        /// Output directory for the artefacts.
        #[arg(long)]
        out: std::path::PathBuf,
        /// Licence recorded for every file with no entry in --licence-map.
        #[arg(long, default_value = "unspecified")]
        licence: String,
        /// JSON object mapping a path prefix to a licence, for example
        /// `{"book/": "MIT OR Apache-2.0"}`. Longest prefix wins.
        #[arg(long)]
        licence_map: Option<std::path::PathBuf>,
    },
    /// Print a tokenizer's vocabulary size and the SHA-256 of its bytes.
    Inspect {
        /// Path to tokenizer.json.
        #[arg(long, default_value = "tokenizer.json")]
        tokenizer: std::path::PathBuf,
    },
    /// Print tokens per byte and the token count for a text file.
    Fertility {
        /// Path to tokenizer.json.
        #[arg(long, default_value = "tokenizer.json")]
        tokenizer: std::path::PathBuf,
        /// Text file to measure.
        #[arg(long)]
        text: std::path::PathBuf,
    },
    /// Fail-closed check that a tokenizer matches a model config/checkpoint.
    ///
    /// Checks vocab size, optional `tokenizer_sha256`, the fixed special-token
    /// ids, and encode/decode round trips on deterministic sample text. Any
    /// mismatch exits non-zero with a named error such as
    /// `tokenizer_vocab_mismatch` or `tokenizer_special_id_mismatch`.
    Validate {
        /// Path to tokenizer.json or the tokenizer artefact directory.
        #[arg(long, default_value = "tokenizer.json")]
        tokenizer: std::path::PathBuf,
        /// Native checkpoint prefix, .safetensors or .json config path.
        #[arg(long)]
        checkpoint: Option<std::path::PathBuf>,
        /// Model config JSON path (alternative to --checkpoint).
        #[arg(long)]
        config: Option<std::path::PathBuf>,
        /// Extra UTF-8 sample file to include in the round-trip check.
        #[arg(long)]
        sample: Option<std::path::PathBuf>,
        /// Emit the validation report as JSON.
        #[arg(long)]
        json: bool,
    },
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .init();

    let cli = Cli::parse();

    match cli.command {
        Commands::Info => cmd_info().await,
        Commands::Devices { json } => cmd_devices(json).await,
        Commands::Tokenizer { command } => cmd_tokenizer(command),
        Commands::Workers {
            world_size,
            allow_software,
            evidence_dir,
            command,
        } => ferrisres::multi_gpu::launcher::run_workers(
            world_size,
            allow_software,
            evidence_dir,
            command,
        )
        .await
        .map(|_| ())
        .map_err(anyhow::Error::from),
        Commands::Train {
            hidden_dim,
            num_blocks,
            block_size,
            heads,
            kv_heads,
            head_dim,
            intermediate,
            visits,
            kv_sharing,
            local_window,
            experts,
            tie_embeddings,
            target_params,
            target_tolerance,
            epochs,
            tokens,
            batch_size,
            learning_rate,
            data,
            data_format,
            chat_template,
            seq_len,
            vocab,
            seed,
            checkpoint_every,
            output,
            resume,
            log_every,
            lora_rank,
            device,
            precision,
            ternary_group_size,
            ternary_refresh_every,
            ternary_quantise,
            tokenizer,
        } => {
            cmd_train(
                hidden_dim,
                num_blocks,
                block_size,
                heads,
                kv_heads,
                head_dim,
                intermediate,
                visits,
                kv_sharing,
                local_window,
                experts,
                tie_embeddings,
                target_params,
                target_tolerance,
                epochs,
                tokens,
                batch_size,
                learning_rate,
                data,
                data_format,
                chat_template,
                seq_len,
                vocab,
                seed,
                checkpoint_every,
                output,
                resume,
                log_every,
                lora_rank,
                device,
                precision,
                ternary_group_size,
                ternary_refresh_every,
                ternary_quantise,
                tokenizer,
            )
            .await
        }
        Commands::Export {
            checkpoint,
            output,
            format,
            quant,
            tokenizer,
        } => cmd_export(&checkpoint, &output, &format, &quant, tokenizer.as_deref()).await,
        Commands::Infer {
            model_path,
            config,
            config_path,
            model_format,
            tokenizer,
            hidden_dim,
            num_blocks,
            block_size,
            prompt,
            max_tokens,
            temperature,
            template,
            yarn_scale,
            image,
            armor,
            cognitive,
            concepts_path,
            persist_kv,
            kv_path,
            prefix_cache,
            cache_budget_bytes,
            student,
            moe_experts,
            lora_path,
            visits,
            kv_sharing,
            local_window,
            spec_type,
            spec_ngram_mod_n_match,
            spec_ngram_mod_n_min,
            spec_ngram_mod_n_max,
            spec_ngram_mod_table_bits,
            spec_ngram_mod_shared_pool,
        } => {
            let speculative = build_speculative_config(
                spec_type,
                spec_ngram_mod_n_match,
                spec_ngram_mod_n_min,
                spec_ngram_mod_n_max,
                spec_ngram_mod_table_bits,
                spec_ngram_mod_shared_pool,
            )?;
            cmd_infer(
                model_path,
                config,
                config_path,
                model_format,
                tokenizer,
                hidden_dim,
                num_blocks,
                block_size,
                prompt,
                max_tokens,
                temperature,
                template,
                yarn_scale,
                image,
                armor,
                cognitive,
                concepts_path,
                persist_kv,
                kv_path,
                prefix_cache,
                cache_budget_bytes,
                student,
                moe_experts,
                lora_path,
                visits,
                kv_sharing,
                local_window,
                speculative,
            )
            .await
        }
        Commands::Benchmark {
            hidden_dim,
            num_blocks,
            block_size,
            iterations,
        } => cmd_benchmark(hidden_dim, num_blocks, block_size, iterations).await,
        Commands::Distill {
            model_path,
            config,
            seq_len,
            steps,
            learning_rate,
            temperature,
            data,
            output,
            log_every,
            resume,
            model_format,
            tokenizer,
            checkpoint_every,
            converge,
            converge_patience,
            data_format,
            chat_template,
            require_provenance,
            armor: _,
            armor_config: _,
        } => {
            cmd_distill(
                model_path,
                config,
                seq_len,
                steps,
                learning_rate,
                temperature,
                data,
                output,
                log_every,
                resume,
                model_format,
                tokenizer,
                checkpoint_every,
                converge,
                converge_patience,
                data_format,
                chat_template,
                require_provenance,
            )
            .await
        }
        Commands::Evaluate {
            model_path,
            config,
            text,
            checkpoint,
            tokenizer,
            data,
            data_format,
            chat_template,
            seq_len,
            stride,
            device,
            json,
        } => {
            cmd_evaluate(
                model_path,
                config,
                text,
                checkpoint,
                tokenizer,
                data,
                data_format,
                chat_template,
                seq_len,
                stride,
                device,
                json,
            )
            .await
        }
        Commands::Eval {
            suite,
            model,
            tokenizer,
            fixtures,
            repeats,
            seed,
            device,
            out,
        } => cmd_eval(
            suite, model, tokenizer, fixtures, repeats, seed, device, out,
        ),
        Commands::Serve {
            model_path,
            config,
            model_format,
            tokenizer,
            host,
            port,
            model_name,
            armor,
            cognitive,
            concepts_path,
            spec_type,
            spec_ngram_mod_n_match,
            spec_ngram_mod_n_min,
            spec_ngram_mod_n_max,
            spec_ngram_mod_table_bits,
            spec_ngram_mod_shared_pool,
        } => {
            let speculative = build_speculative_config(
                spec_type,
                spec_ngram_mod_n_match,
                spec_ngram_mod_n_min,
                spec_ngram_mod_n_max,
                spec_ngram_mod_table_bits,
                spec_ngram_mod_shared_pool,
            )?;
            cmd_serve(
                model_path,
                config,
                model_format,
                tokenizer,
                host,
                port,
                model_name,
                armor,
                cognitive,
                concepts_path,
                speculative,
            )
            .await
        }
        Commands::Corpus { command } => ferrisres::corpus::run(command),
        Commands::Synthetic { command } => ferrisres::synthetic::run(command),
    }
}

fn cmd_eval(
    suite: String,
    model: std::path::PathBuf,
    tokenizer: Option<std::path::PathBuf>,
    fixtures: Option<std::path::PathBuf>,
    repeats: u32,
    seed: u64,
    device: String,
    out: std::path::PathBuf,
) -> anyhow::Result<()> {
    let options = ferrisres::eval::EvalRunOptions {
        suite,
        model,
        tokenizer,
        fixtures,
        repeats,
        seed,
        device,
    };
    let record = ferrisres::eval::run_suite_to_file(&options, &out)?;
    println!(
        "suite={} cases={} passed={} failed={}",
        record.suite, record.cases, record.passed, record.failed
    );
    println!("out={}", out.display());
    for failure in &record.failures {
        println!("failure {}: {}", failure.case, failure.reason);
    }
    if record.failed > 0 {
        return Err(anyhow::anyhow!(
            "eval_suite_failed: {} of {} case(s) failed; record written to {}",
            record.failed,
            record.cases,
            out.display()
        ));
    }
    Ok(())
}

fn cmd_tokenizer(command: TokenizerCommand) -> anyhow::Result<()> {
    use ferrisres::tokenizer::train::{train, TrainConfig};
    use ferrisres::tokenizer::validate::validate_tokenizer;
    use ferrisres::tokenizer::{fertility, inspect};

    match command {
        TokenizerCommand::Train {
            corpus,
            vocab,
            out,
            licence,
            licence_map,
        } => {
            let mut config = TrainConfig::new(corpus, vocab, out);
            config.default_licence = licence;
            if let Some(path) = licence_map {
                let text = std::fs::read_to_string(&path)
                    .map_err(|e| anyhow::anyhow!("read licence map {}: {e}", path.display()))?;
                config.licence_map = serde_json::from_str(&text)
                    .map_err(|e| anyhow::anyhow!("parse licence map {}: {e}", path.display()))?;
            }
            let report = train(&config)?;
            println!("tokenizer.json  sha256={}", report.tokenizer_sha256);
            println!("vocab_size      {}", report.vocab_size);
            println!(
                "files           {} ({} non-UTF-8 skipped)",
                report.files, report.skipped_non_utf8
            );
            println!("output          {}", report.out_dir.display());
            Ok(())
        }
        TokenizerCommand::Inspect { tokenizer } => {
            let report = inspect(&tokenizer)?;
            println!("vocab_size  {}", report.vocab_size);
            println!("sha256      {}", report.sha256);
            println!("path        {}", report.path.display());
            Ok(())
        }
        TokenizerCommand::Fertility { tokenizer, text } => {
            let report = fertility(&tokenizer, &text)?;
            println!("tokens       {}", report.tokens);
            println!("bytes        {}", report.bytes);
            println!("tokens/byte  {:.6}", report.tokens_per_byte);
            Ok(())
        }
        TokenizerCommand::Validate {
            tokenizer,
            checkpoint,
            config,
            sample,
            json,
        } => {
            let model_path = match (checkpoint, config) {
                (Some(c), Some(cfg)) => anyhow::bail!(
                    "tokenizer_validate_ambiguous: pass only one of --checkpoint ({}) or --config ({})",
                    c.display(),
                    cfg.display()
                ),
                (Some(c), None) => c,
                (None, Some(cfg)) => cfg,
                (None, None) => anyhow::bail!(
                    "tokenizer_validate_model_required: pass --checkpoint <prefix|.json|.safetensors> or --config <config.json>"
                ),
            };
            let report = validate_tokenizer(&tokenizer, &model_path, sample.as_deref())?;
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!("tokenizer           {}", report.tokenizer.display());
                println!("tokenizer_sha256    {}", report.tokenizer_sha256);
                println!("vocab_size          {}", report.vocab_size);
                println!("model_source        {}", report.model_source);
                println!("model_vocab_size    {}", report.model_vocab_size);
                if let Some(rows) = report.checkpoint_vocab_size {
                    println!("checkpoint_rows     {rows}");
                }
                if let Some(name) = &report.tokenizer_name {
                    println!("tokenizer_name      {name}");
                }
                if let Some(version) = &report.tokenizer_version {
                    println!("tokenizer_version   {version}");
                }
                println!("special_tokens      {}", report.special_tokens_checked);
                println!("roundtrip_samples   {}", report.roundtrip_samples);
                println!("status              ok");
            }
            Ok(())
        }
    }
}

async fn cmd_info() -> anyhow::Result<()> {
    let compute = WgpuCompute::new().await?;
    let capability = compute.detect_capability();
    // Priority 1: env var override; Priority 2: hardware detection; Priority 3: Integrated fallback.
    let profile = DeviceProfile::from_env().unwrap_or_else(|| {
        DeviceProfile::from_vram_and_kind(capability.vram_mb, capability.gpu_kind)
    });

    info!(
        event = "adapter",
        "Adapter: {} ({})", capability.adapter_name, capability.backend
    );
    info!(event = "gpu_kind", "GPU kind: {:?}", capability.gpu_kind);
    info!(
        event = "dedicated_vram_mb",
        "Dedicated VRAM: {} MB", capability.vram_mb
    );
    info!(
        event = "system_ram_mb",
        "System RAM: {} MB", capability.shared_ram_mb
    );
    info!(
        event = "effective_vram_mb",
        "Effective VRAM: {} MB",
        capability.effective_vram_mb()
    );

    info!(event = "device_profile", "Device profile: {:?}", profile);
    info!(
        event = "compute_mode",
        "Compute mode: {:?}",
        profile.compute_mode()
    );
    info!(
        event = "recommended_batch_size",
        "Recommended batch size: {}",
        profile.recommended_batch_size()
    );
    info!(
        event = "cache_size_mb",
        "Cache size: {} MB",
        profile.cache_size() / (1024 * 1024)
    );

    info!(
        event = "max_workgroup_size",
        "Max workgroup size: {}", capability.max_compute_workgroup_size
    );
    info!(
        event = "max_invocations_workgroup",
        "Max invocations/workgroup: {}", capability.max_compute_invocations_per_workgroup
    );
    info!(
        event = "max_storage_buffer_mb",
        "Max storage buffer: {} MB",
        capability.max_storage_buffer_range / (1024 * 1024)
    );
    info!(
        event = "max_storage_buffers_stage",
        "Max storage buffers/stage: {}", capability.max_storage_buffers_per_shader_stage
    );
    info!(
        event = "max_bind_groups",
        "Max bind groups: {}", capability.max_bind_groups
    );

    Ok(())
}

async fn cmd_devices(json: bool) -> anyhow::Result<()> {
    let adapters = ferrisres::compute::pipeline::list_adapters().await?;

    if json {
        println!("{}", serde_json::to_string_pretty(&adapters)?);
        return Ok(());
    }

    let name_width = adapters
        .iter()
        .map(|a| a.name.chars().count())
        .max()
        .unwrap_or(4)
        .max("name".len());

    println!(
        "{:<5}  {:<width$}  {:<10}  {:<7}  {:<11}  {:<13}  {:<16}  {}",
        "index",
        "name",
        "kind",
        "backend",
        "max_buffer",
        "max_immediate",
        "memory",
        "software",
        width = name_width
    );
    for adapter in &adapters {
        let memory = match (adapter.dedicated_vram, adapter.shared_memory) {
            (Some(vram), _) => format!("{} MiB VRAM", vram / (1024 * 1024)),
            (None, Some(shared)) => format!("shared {} MiB", shared / (1024 * 1024)),
            (None, None) => "-".to_string(),
        };
        println!(
            "{:<5}  {:<width$}  {:<10}  {:<7}  {:<11}  {:<13}  {:<16}  {}",
            adapter.index,
            adapter.name,
            adapter.kind,
            adapter.backend,
            format!("{} MiB", adapter.max_buffer / (1024 * 1024)),
            adapter.max_immediate,
            memory,
            if adapter.software { "yes" } else { "no" },
            width = name_width
        );
    }

    Ok(())
}

async fn cmd_train(
    hidden_dim: usize,
    num_blocks: usize,
    block_size: usize,
    heads: Option<usize>,
    kv_heads: Option<usize>,
    head_dim: usize,
    intermediate: Option<usize>,
    visits: usize,
    kv_sharing: KvSharingArg,
    local_window: usize,
    experts: usize,
    tie_embeddings: bool,
    target_params: Option<usize>,
    target_tolerance: f64,
    epochs: u32,
    token_target: Option<u64>,
    batch_size: u32,
    learning_rate: f64,
    data: Option<String>,
    data_format: DataFormat,
    chat_template: ChatTemplate,
    seq_len: usize,
    vocab: usize,
    seed: u64,
    checkpoint_every: u64,
    output: String,
    resume: Option<String>,
    log_every: u64,
    lora_rank: Option<usize>,
    device: String,
    precision: String,
    ternary_group_size: usize,
    ternary_refresh_every: u64,
    ternary_quantise: String,
    tokenizer_path: Option<String>,
) -> anyhow::Result<()> {
    use ferrisres::training::f32_trainer::F32Config;
    use ferrisres::training::ternary::{Precision, TernaryConfig};
    use ferrisres::training::train_loop::TrainOptions;

    if let Some(rank) = lora_rank {
        anyhow::bail!(
            "--lora-rank {} is not supported by the f32 reference trainer; plain f32 \
             training has no adapter path (the block+LoRA path has a separate gradient defect)",
            rank
        );
    }
    if kv_sharing != KvSharingArg::PerVisit {
        anyhow::bail!(
            "--kv-sharing first_visit_shared is not a training mode yet: the f32 trainer \
             runs per-visit attention and export writes a per-visit checkpoint, so training \
             would not teach the shared-KV architecture (docs/looped-inference-memory.md §5)"
        );
    }
    anyhow::ensure!(
        local_window == 0,
        "--local-window is only meaningful with --kv-sharing first_visit_shared; the trainer \
         has no shared-KV local window"
    );

    let precision: Precision = precision.parse().map_err(|e| anyhow::anyhow!("{}", e))?;
    let ternary_quantise_device = match ternary_quantise.as_str() {
        "device" => true,
        "host" => false,
        other => anyhow::bail!(
            "--ternary-quantise must be `device` or `host`, got {:?}",
            other
        ),
    };
    if precision == Precision::Ternary {
        TernaryConfig::with_group_size(ternary_group_size)
            .validate()
            .map_err(|e| anyhow::anyhow!("{}", e))?;
    }
    info!(
        event = "training_precision",
        precision = precision.as_str(),
        ternary_group_size,
        ternary_refresh_every,
        "Training precision: {} (group size {} for ternary, refresh every {} step(s))",
        precision,
        ternary_group_size,
        ternary_refresh_every
    );

    let data_path = data
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("--data is required: pass a text or JSONL corpus"))?;

    let resolved_format = data_format
        .resolve(std::path::Path::new(data_path))
        .map_err(|e| anyhow::anyhow!(e))?;
    // A packed `shards/*.bin` file is already a token stream from the corpus
    // builder; re-tokenizing it would be wrong. The caller declares the
    // vocabulary the ids were produced with.
    let (tokens, vocab) = if resolved_format == DataFormat::Tokens {
        anyhow::ensure!(
            tokenizer_path.is_none(),
            "--tokenizer is not used with --data-format tokens: the shard is already tokenized"
        );
        anyhow::ensure!(
            vocab > 0 && vocab <= 65536,
            "--vocab must be in 1..=65536 with --data-format tokens"
        );
        let bytes = std::fs::read(data_path)
            .map_err(|e| anyhow::anyhow!("read token shard {}: {e}", data_path))?;
        anyhow::ensure!(
            bytes.len() % 2 == 0,
            "token shard {} has an odd byte length {}; expected u16 LE ids",
            data_path,
            bytes.len()
        );
        let ids: Vec<u32> = bytes
            .chunks_exact(2)
            .map(|chunk| u16::from_le_bytes([chunk[0], chunk[1]]) as u32)
            .collect();
        anyhow::ensure!(
            ids.iter().all(|&id| (id as usize) < vocab),
            "token shard {} holds an id >= --vocab {}",
            data_path,
            vocab
        );
        info!(
            event = "packed_token_shard_used_for_training",
            path = data_path,
            tokens = ids.len(),
            vocab,
            "Training ids come from a packed u16 token shard"
        );
        (ids, vocab)
    } else {
        let mut text = String::new();
        let mut examples = 0usize;
        for example in load_dataset_with(
            std::path::Path::new(data_path),
            resolved_format,
            &DatasetOptions::default(),
        )? {
            let example = example?;
            text.push_str(&example.render(chat_template));
            text.push('\n');
            examples += 1;
        }
        // A 32k BPE corpus cannot be trained with the 259-id byte tokenizer: the
        // ids would be meaningless and the head would be the wrong size. A
        // supplied tokenizer.json defines both the ids and the vocabulary.
        let (tokens, vocab) = match tokenizer_path.as_deref() {
            Some(path) => {
                let hf = ferrisres::model::tokenizer::HfTokenizer::from_tokenizer_json(
                    std::path::Path::new(path),
                )
                .map_err(|e| anyhow::anyhow!(e))?;
                let v = hf.vocab_size();
                anyhow::ensure!(
                    v <= 65536,
                    "tokenizer vocabulary {} exceeds the 65536 ids the model head supports",
                    v
                );
                info!(
                    event = "hf_tokenizer_used_for_training",
                    path = path,
                    vocab_size = v,
                    "Training ids come from the supplied tokenizer.json"
                );
                (hf.encode(&text), v)
            }
            None => (SimpleTokenizer::new().encode(&text), vocab),
        };
        info!(
            event = "tokenized_dataset_examples_tokens",
            "Tokenized {} example(s) into {} token(s)",
            examples,
            tokens.len()
        );
        (tokens, vocab)
    };
    if tokens.len() < seq_len + 1 {
        anyhow::bail!(
            "corpus has {} tokens but one window needs {}: pass a longer --data or a smaller --seq-len",
            tokens.len(),
            seq_len + 1
        );
    }

    // Heads and head_dim default to 64-wide heads (8 heads at hidden 512).
    // `--heads 16 --kv-heads 1 --head-dim 48 --intermediate 2048` is the
    // documented MQA Small shape.
    anyhow::ensure!(
        head_dim > 0 && head_dim % 2 == 0,
        "--head-dim must be even and > 0"
    );
    anyhow::ensure!(
        hidden_dim % head_dim == 0,
        "--hidden-dim must be a multiple of --head-dim"
    );
    let num_heads = heads.unwrap_or(hidden_dim / head_dim).max(1);
    let num_kv_heads = kv_heads.unwrap_or(num_heads).max(1);
    anyhow::ensure!(
        num_heads % num_kv_heads == 0,
        "--heads ({}) must be a multiple of --kv-heads ({})",
        num_heads,
        num_kv_heads
    );
    let intermediate = intermediate.unwrap_or(4 * hidden_dim);
    anyhow::ensure!(visits > 0, "--visits must be > 0");
    anyhow::ensure!(experts > 0, "--experts must be > 0");
    let config = F32Config {
        hidden: hidden_dim,
        num_layers: num_blocks.max(1) * block_size.max(1),
        num_heads,
        num_kv_heads,
        head_dim,
        intermediate,
        vocab,
        max_seq: seq_len,
        rope_theta: 10_000.0,
        eps: 1e-6,
        visits,
        experts,
        tie_embeddings,
    };
    info!(
        event = "f32_model_config",
        "f32 model: hidden={} stored_layers={} visits={} experts={} tied={} heads={} kv_heads={} head_dim={} intermediate={} vocab={} seq_len={}",
        config.hidden,
        config.num_layers,
        config.visits,
        config.experts,
        config.tie_embeddings,
        config.num_heads,
        config.num_kv_heads,
        config.head_dim,
        config.intermediate,
        config.vocab,
        config.max_seq
    );

    // Exact parameter accounting, from the same layout the model allocates.
    let parameter_count = config.param_count();
    let allocated =
        ferrisres::training::f32_trainer::F32Model::new_random(config, seed).param_count();
    anyhow::ensure!(
        parameter_count == allocated,
        "parameter accounting disagrees with the allocated model: formula {} vs tensors {}",
        parameter_count,
        allocated
    );
    println!(
        "parameters: {} (hidden {}, stored {}, visits {}, experts {}, vocab {}, tied {})",
        parameter_count,
        config.hidden,
        config.num_layers,
        config.visits,
        config.experts,
        config.vocab,
        config.tie_embeddings
    );
    info!(
        event = "training_parameter_count",
        parameters = parameter_count,
        hidden = config.hidden,
        stored_layers = config.num_layers,
        visits = config.visits,
        experts = config.experts,
        vocab = config.vocab,
        tie_embeddings = config.tie_embeddings,
        "Exact parameter count: {}",
        parameter_count
    );
    if let Some(target) = target_params {
        anyhow::ensure!(target > 0, "--target-params must be > 0");
        let relative = (parameter_count as f64 - target as f64).abs() / target as f64;
        anyhow::ensure!(
            relative <= target_tolerance,
            "parameter count {} is {:.2}% away from --target-params {} (tolerance {:.2}%); refusing to train a shape that is not the target",
            parameter_count,
            relative * 100.0,
            target,
            target_tolerance * 100.0
        );
        info!(
            event = "training_parameter_target_ok",
            parameters = parameter_count,
            target,
            relative,
            "Parameter count within target"
        );
    }

    let options = TrainOptions {
        config,
        seq_len,
        batch_size: batch_size as usize,
        epochs,
        tokens: token_target,
        learning_rate: learning_rate as f32,
        seed,
        checkpoint_every,
        output: std::path::PathBuf::from(&output),
        resume: resume.map(std::path::PathBuf::from),
        log_every,
        precision,
        ternary_group_size,
        ternary_refresh_every,
        ternary_quantise_device,
    };

    let report = match device.as_str() {
        "cpu" => ferrisres::training::train_loop::run(&options, &tokens)?,
        "gpu" => ferrisres::training::gpu_train_loop::run(&options, &tokens).await?,
        other => anyhow::bail!("--device must be `cpu` or `gpu`, got {:?}", other),
    };

    info!(
        event = "training_summary_steps_lr",
        "Training summary: resumed_from={} steps={} total_step={} parameters={} initial_loss={:.6} final_loss={:.6} params_changed={} checkpoint={}",
        report.resumed_from,
        report.steps_run,
        report.total_step,
        report.parameter_count,
        report.initial_loss,
        report.final_loss,
        report.params_changed,
        report.checkpoint.display()
    );
    Ok(())
}

async fn cmd_export(
    checkpoint: &str,
    output: &str,
    format: &str,
    quant: &str,
    tokenizer: Option<&str>,
) -> anyhow::Result<()> {
    match format {
        "safetensors" => {
            if !quant.eq_ignore_ascii_case("f32") {
                anyhow::bail!(
                    "export: quant_not_supported_for_format: `--format safetensors` only writes f32 tensors, got --quant {}",
                    quant
                );
            }
            if tokenizer.is_some() {
                anyhow::bail!(
                    "export: tokenizer_metadata_unsupported_for_format: tokenizer metadata is only recorded in GGUF export"
                );
            }
            let report = ferrisres::training::export::export_checkpoint(
                std::path::Path::new(checkpoint),
                std::path::Path::new(output),
            )?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(())
        }
        "gguf" => {
            use ferrisres::training::export_gguf::{
                export_checkpoint_gguf, read_tokenizer_metadata, GgufQuant,
            };
            let quant = GgufQuant::parse(quant)?;
            let tokenizer_meta = match tokenizer {
                Some(path) => Some(read_tokenizer_metadata(std::path::Path::new(path))?),
                None => None,
            };
            let report = export_checkpoint_gguf(
                std::path::Path::new(checkpoint),
                std::path::Path::new(output),
                quant,
                tokenizer_meta.as_ref(),
            )?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(())
        }
        other => anyhow::bail!(
            "export: format_not_supported: format `{}` is not supported; use `safetensors` or `gguf`",
            other
        ),
    }
}

/// A FerrisRes-native checkpoint sits next to a JSON config in the
/// `load_model` convention. Detect it from the path alone so
/// `infer --model-path <path>.safetensors` works without `--config-path`.
fn native_checkpoint_prefix(path: &std::path::Path) -> Option<std::path::PathBuf> {
    let text = path.to_str()?;
    let prefix = text.strip_suffix(".safetensors")?;
    let config_path = format!("{}.json", prefix);
    let config = std::fs::read_to_string(config_path).ok()?;
    serde_json::from_str::<ferrisres::model::checkpoint::BlockMoeResConfig>(&config).ok()?;
    Some(std::path::PathBuf::from(prefix))
}

/// Build and validate speculative-decoding config from CLI flags.
/// Default (no --spec-type) returns None, leaving every generation path unchanged.
fn build_speculative_config(
    spec_type: Option<SpecTypeArg>,
    n_match: usize,
    n_min: usize,
    n_max: usize,
    table_bits: u32,
    shared_pool: bool,
) -> anyhow::Result<Option<ferrisres::inference::speculative::SpeculativeConfig>> {
    use ferrisres::inference::speculative::{
        NgramModConfig, NgramModPool, SpeculativeConfig,
    };
    let Some(kind) = spec_type else {
        if shared_pool {
            anyhow::bail!(
                "spec_invalid_params: --spec-ngram-mod-shared-pool requires --spec-type ngram-mod"
            );
        }
        return Ok(None);
    };
    match kind {
        SpecTypeArg::NgramMod => {
            let ngram_mod = NgramModConfig {
                table_bits,
                n_match,
                n_min,
                n_max,
                shared_pool,
            };
            ngram_mod
                .validate()
                .map_err(|e| anyhow::anyhow!("{}", e))?;
            let pool = if shared_pool {
                let pool = NgramModPool::new(table_bits)
                    .map_err(|e| anyhow::anyhow!("{}", e))?;
                Some(std::sync::Arc::new(std::sync::Mutex::new(pool)))
            } else {
                None
            };
            Ok(Some(SpeculativeConfig {
                ngram_mod,
                draft_length: n_max,
                pool,
                ..Default::default()
            }))
        }
    }
}

async fn cmd_infer(
    model_path: Option<String>,
    config_name: String,
    config_path: Option<String>,
    model_format: String,
    tokenizer_path: Option<String>,
    hidden_dim: usize,
    num_blocks: usize,
    block_size: usize,
    prompt: String,
    max_tokens: usize,
    temperature: f64,
    template: Option<String>,
    yarn_scale: Option<f32>,
    image: Option<String>,
    armor: bool,
    cognitive: bool,
    concepts_path: Option<String>,
    persist_kv: bool,
    kv_path: Option<String>,
    prefix_cache: Option<String>,
    cache_budget_bytes: usize,
    student: bool,
    moe_experts: usize,
    lora_path: Option<String>,
    visits: Option<usize>,
    kv_sharing: KvSharingArg,
    local_window: usize,
    speculative: Option<ferrisres::inference::speculative::SpeculativeConfig>,
) -> anyhow::Result<()> {
    info!(
        event = "initializing_inference_pipeline",
        "Initializing inference pipeline"
    );
    if speculative.is_some() && temperature != 0.0 {
        anyhow::bail!(
            "spec_sampling_unsupported: speculative decoding is greedy-only; pass --temperature 0 (got {})",
            temperature
        );
    }

    // Initialize Armor if enabled
    let mut armor_layer = if armor {
        info!(event = "armor_enabled", "FerrisRes Armor security enabled");
        Some(ferrisres::ArmorLayer::new())
    } else {
        None
    };

    // Check prompt with Armor before generation
    if let Some(ref mut layer) = armor_layer {
        match layer.verify_input(&prompt) {
            ferrisres::SecurityVerdict::Block(reason) => {
                anyhow::bail!("Input blocked by Armor: {}", reason);
            }
            ferrisres::SecurityVerdict::Redact(_cleaned) => {
                info!(event = "armor_redacted", "Input sanitized");
            }
            _ => {}
        }
    }

    // ========================================================================
    // CPU inference path: load real model from GGUF/safetensors
    // Skip GPU init entirely when using --model-path for CPU inference.
    // ========================================================================
    if let Some(ref path) = model_path {
        info!(
            event = "cpu_inference_path",
            "Loading model from {} for CPU inference", path
        );

        let model_path = std::path::Path::new(path);

        // Tokenize
        let formatted_prompt = if let Some(ref template_name) = template {
            match ferrisres::TemplateFormat::from_name(template_name) {
                Some(fmt) => {
                    let registry = ferrisres::PromptTemplateRegistry::new(fmt);
                    let result = registry.apply_single(&prompt);
                    info!(
                        event = "applied_template",
                        "Applied {} template: {} chars → {} chars",
                        template_name,
                        prompt.len(),
                        result.len()
                    );
                    result
                }
                None => {
                    info!(
                        event = "unknown_template",
                        "Unknown template '{}', using raw prompt", template_name
                    );
                    prompt.clone()
                }
            }
        } else {
            prompt.clone()
        };

        // Tokenize — save the tokenizer for decoding later
        let (tokens, decoder): (Vec<u32>, Box<dyn Fn(&[u32]) -> String>) =
            if let Some(ref tok_path) = tokenizer_path {
                match ferrisres::model::tokenizer::HfTokenizer::from_tokenizer_json(
                    std::path::Path::new(tok_path),
                ) {
                    Ok(hf_tok) => {
                        info!(
                            event = "tokenizer_loaded",
                            vocab_size = hf_tok.vocab_size(),
                            "Loaded HfTokenizer"
                        );
                        let enc = hf_tok.encode(&formatted_prompt);
                        let dec = Box::new(move |ids: &[u32]| -> String { hf_tok.decode(ids) });
                        (enc, dec)
                    }
                    Err(e) => {
                        warn!(
                            event = "tokenizer_fallback",
                            "Failed to load tokenizer: {}", e
                        );
                        let tok = SimpleTokenizer::new();
                        let enc = tok.encode(&formatted_prompt);
                        let dec: Box<dyn Fn(&[u32]) -> String> =
                            Box::new(|ids: &[u32]| SimpleTokenizer::new().decode(ids));
                        (enc, dec)
                    }
                }
            } else {
                info!(
                    event = "using_simple_tokenizer",
                    "No --tokenizer provided, using SimpleTokenizer"
                );
                let tok = SimpleTokenizer::new();
                let enc = tok.encode(&formatted_prompt);
                let dec: Box<dyn Fn(&[u32]) -> String> =
                    Box::new(|ids: &[u32]| SimpleTokenizer::new().decode(ids));
                (enc, dec)
            };

        // Prefix-cache identity for the tokenizer choice. A tokenizer.json that
        // loads is identified by its bytes; the fallback simple tokenizer by a
        // fixed name.
        let tokenizer_version = match tokenizer_path.as_deref() {
            Some(p) => match std::fs::read(p) {
                Ok(bytes) => ferrisres::tokenizer::sha256_hex(&bytes),
                Err(_) => "simple-tokenizer-v1".to_string(),
            },
            None => "simple-tokenizer-v1".to_string(),
        };

        // Runtime flags that change the forward computation are part of the
        // model fingerprint, so changing one invalidates cached prefixes even
        // when the weight files did not change.
        let runtime_identity = format!(
            "format={};config={};student={};moe_experts={};visits={:?};kv_sharing={:?};local_window={};lora={}",
            model_format,
            config_name,
            student,
            moe_experts,
            visits,
            kv_sharing,
            local_window,
            lora_path.as_deref().unwrap_or(""),
        );

        // Build the opt-in prefix cache for one artefact set. Off unless
        // --prefix-cache was given; when off, the prefill is the full prefill
        // and behaviour is exactly as before.
        let open_prefix_cache = |artifacts: &[&std::path::Path]| -> anyhow::Result<
            ferrisres::inference::prefix_cache_wiring::PrefixSession,
        > {
            use ferrisres::inference::prefix_cache_wiring as wiring;
            let Some(ref dir) = prefix_cache else {
                unreachable!("open_prefix_cache is only called when the flag is set");
            };
            let fingerprint = wiring::fingerprint_with_config(artifacts, &runtime_identity)
                .map_err(|e| anyhow::anyhow!("prefix_cache_fingerprint_failed: {}", e))?;
            let session = wiring::PrefixSession::open(
                std::path::Path::new(dir),
                cache_budget_bytes,
                fingerprint,
                tokenizer_version.clone(),
                wiring::principal_from_env(),
            )
            .map_err(|e| anyhow::anyhow!("prefix_cache_open_failed: {}: {}", dir, e))?;
            info!(
                event = "prefix_cache_opened",
                dir = %dir,
                budget_bytes = cache_budget_bytes,
                scope = session.scope().unwrap_or("<none>"),
                tokenizer = %tokenizer_version,
                "Prefix KV cache enabled"
            );
            Ok(session)
        };

        // FerrisRes-native artefact exported from a training checkpoint.
        // Its sibling JSON is a BlockMoeResConfig, not a HuggingFace config; a
        // native GGUF carries `general.architecture = "ferrisres"`.
        let native_prefix = native_checkpoint_prefix(model_path);
        let native_gguf = model_format == "gguf"
            && ferrisres::training::export_gguf::is_native_gguf(model_path);
        let native_cache_artifacts: Vec<std::path::PathBuf> = match native_prefix.as_ref() {
            Some(prefix) => vec![
                std::path::PathBuf::from(format!("{}.json", prefix.to_string_lossy())),
                std::path::PathBuf::from(format!("{}.safetensors", prefix.to_string_lossy())),
            ],
            None => vec![model_path.to_path_buf()],
        };
        if native_prefix.is_some() || native_gguf {
            info!(
                event = "native_checkpoint_inference_path",
                path = %model_path.display(),
                format = if native_gguf { "gguf" } else { "safetensors" },
                "Loading FerrisRes-native checkpoint"
            );
            let model = if let Some(prefix) = native_prefix {
                let prefix = prefix.to_string_lossy();
                let expected_kv_sharing: ferrisres::model::cpu_block_attn_res::KvSharing =
                    kv_sharing.into();
                ferrisres::model::checkpoint::load_model_with_kv_sharing(
                    &prefix,
                    expected_kv_sharing,
                    local_window,
                )
                .map_err(|e| anyhow::anyhow!("native checkpoint load failed: {}", e))?
            } else {
                ferrisres::training::export_gguf::load_gguf_model(model_path)
                    .map_err(|e| anyhow::anyhow!("native GGUF load failed: {}", e))?
            };
            let checkpoint_visits = model.visits.max(1);
            let effective_visits = resolve_visits(visits, checkpoint_visits)?;
            let mut prefix_session = if prefix_cache.is_some() {
                let refs: Vec<&std::path::Path> = native_cache_artifacts
                    .iter()
                    .map(|p| p.as_path())
                    .collect();
                Some(open_prefix_cache(&refs)?)
            } else {
                None
            };
            if model.kv_sharing == ferrisres::model::cpu_block_attn_res::KvSharing::FirstVisitShared
            {
                anyhow::ensure!(
                    effective_visits == checkpoint_visits,
                    "--visits cannot override a shared-KV checkpoint: the model's forward uses \
                     the saved visits ({})",
                    checkpoint_visits
                );
                anyhow::ensure!(
                    !(local_window > 0 && effective_visits > 2),
                    "--local-window with --kv-sharing first_visit_shared supports at most 2 \
                     visits: the ring is per layer, not per visit, so a third visit would \
                     overwrite the second visit's rows"
                );
                info!(
                    event = "shared_kv_decode_selected",
                    visits = effective_visits,
                    checkpoint_visits,
                    local_window,
                    layers = model.layers.len(),
                    "Decoding the shared-KV checkpoint on the CpuBlockAttnResModel path"
                );
                let gen_tokens = if speculative.is_some() {
                    generate_speculative_full_forward(
                        &tokens,
                        max_tokens,
                        None,
                        model.vocab_size,
                        speculative.as_ref(),
                        |ids| model.forward(ids),
                    )?
                } else {
                    generate_student(
                        &model,
                        &tokens,
                        max_tokens,
                        temperature as f32,
                        None,
                        None,
                        None,
                        prefix_session.as_mut(),
                    )
                };
                let output_text = decoder(&gen_tokens);
                let display_output = if let Some(ref mut layer) = armor_layer {
                    match layer.sanitize_output(&output_text) {
                        ferrisres::SecurityVerdict::Redact(sanitized) => sanitized,
                        _ => output_text.clone(),
                    }
                } else {
                    output_text.clone()
                };
                info!(
                    event = "native_checkpoint_inference_complete",
                    prompt_tokens = tokens.len(),
                    generated_tokens = gen_tokens.len(),
                    "Native checkpoint inference complete"
                );
                println!("{}", display_output);
                return Ok(());
            }
            info!(
                event = "cpu_generator_selected",
                visits = effective_visits,
                checkpoint_visits,
                layers = model.layers.len(),
                "Decoding the trained checkpoint with CpuTokenGenerator"
            );
            let gen_tokens = generate_cpu_generator(
                model,
                &tokens,
                max_tokens,
                temperature as f32,
                effective_visits,
                speculative.clone(),
                prefix_session.as_mut(),
            )?;
            let output_text = decoder(&gen_tokens);
            let display_output = if let Some(ref mut layer) = armor_layer {
                match layer.sanitize_output(&output_text) {
                    ferrisres::SecurityVerdict::Redact(sanitized) => sanitized,
                    _ => output_text.clone(),
                }
            } else {
                output_text.clone()
            };
            info!(
                event = "native_checkpoint_inference_complete",
                prompt_tokens = tokens.len(),
                generated_tokens = gen_tokens.len(),
                "Native checkpoint inference complete"
            );
            println!("{}", display_output);
            return Ok(());
        }

        let gemma_config = if let Some(ref cp) = config_path {
            info!(event = "loading_config", "Loading config from {}", cp);
            gemma_mapper::Gemma4Config::from_config_file(std::path::Path::new(cp))
                .map_err(|e| anyhow::anyhow!("Config load failed: {}", e))?
        } else {
            resolve_model_config(&config_name)?
        };

        let loaded_model = match model_format.as_str() {
            "gguf" => {
                info!(event = "loading_gguf", path = %model_path.display(), "Loading GGUF model");
                gemma_mapper::load_gemma4_model_gguf(model_path, gemma_config)
                    .map_err(|e| anyhow::anyhow!("GGUF load failed: {}", e))?
            }
            "safetensors" => {
                info!(event = "loading_safetensors", path = %model_path.display(), "Loading safetensors model");
                let mmaped = ferrisres::model::safetensors::MmapedSafetensors::open(model_path)
                    .map_err(|e| anyhow::anyhow!("mmap failed: {:?}", e))?;
                gemma_mapper::MappedGemma4Model::from_mmap(gemma_config, &mmaped)
                    .map_err(|e| anyhow::anyhow!("safetensors load failed: {}", e))?
            }
            other => anyhow::bail!(
                "Unknown model format: '{}'. Use 'gguf' or 'safetensors'.",
                other
            ),
        };

        info!(
            event = "model_loaded",
            "Model loaded: {} layers, {} vocab",
            loaded_model.layers.len(),
            loaded_model.config.vocab_size
        );

        // ========================================================================
        // Student (ternary Block AttnRes + MoE) inference path
        // ========================================================================
        if student {
            info!(
                event = "student_inference_path",
                "Converting to FerrisRes student model (ternary Block AttnRes)"
            );

            let mut student_model =
                ferrisres::model::cpu_block_attn_res::gemma4_to_block_attnres(&loaded_model);
            info!(
                event = "student_created",
                layers = student_model.layers.len(),
                "Student model created from teacher weights"
            );

            // Optional MoE conversion
            if moe_experts > 1 {
                ferrisres::model::cpu_block_attn_res::dense_ffn_to_moe(
                    &mut student_model,
                    moe_experts,
                    2,
                    0.01,
                );
                let moe_layers = student_model
                    .layers
                    .iter()
                    .filter(|l| l.moe.is_some())
                    .count();
                info!(
                    event = "student_moe",
                    moe_layers,
                    experts = moe_experts,
                    "MoE conversion complete"
                );
            }

            // Estimate memory usage
            let total_ternary_kb: usize = student_model
                .layers
                .iter()
                .map(|l| {
                    l.q_proj.memory_bytes()
                        + l.k_proj.memory_bytes()
                        + l.v_proj.memory_bytes()
                        + l.out_proj.memory_bytes()
                        + l.moe.as_ref().map_or(0, |m| m.expert_memory_bytes())
                        + l.ffn_gate.as_ref().map_or(0, |g| g.memory_bytes())
                        + l.ffn_up.as_ref().map_or(0, |u| u.memory_bytes())
                        + l.ffn_down.as_ref().map_or(0, |d| d.memory_bytes())
                })
                .sum();
            let embed_kb = student_model.embed_tokens.len() * 1 + student_model.lm_head.len() * 1; // ternary = 1 byte/value
            info!(
                event = "student_memory",
                ternary_kb = total_ternary_kb / 1024,
                embed_kb = embed_kb / 1024,
                "Ternary student memory estimate"
            );

            // Load and merge LoRA adapters if specified
            if let Some(ref lp) = lora_path {
                info!(event = "lora_merging", path = %lp, "Loading LoRA adapters for merge-then-quantize");
                // Attach LoRA with same config as training
                let lora_config = ferrisres::training::lora::LoraConfig::targeting(
                    8,
                    vec!["q_proj", "k_proj", "v_proj", "o_proj", "moe.expert.*"],
                );
                student_model.attach_lora(lora_config);
                // Load trained adapter weights
                match std::fs::read(lp) {
                    Ok(lora_data) => {
                        if let Some(ref mut lora_m) = student_model.lora_manager {
                            match lora_m.deserialize_adapters(&lora_data) {
                                Ok(()) => info!(event = "lora_loaded", bytes = lora_data.len()),
                                Err(e) => {
                                    warn!(event = "lora_deserialize_failed", error = %e);
                                }
                            }
                        }
                    }
                    Err(e) => {
                        warn!(event = "lora_read_failed", error = %e);
                    }
                }
                // Merge LoRA into ternary weights (dequantize → merge → re-quantize)
                student_model.merge_lora();
                info!(
                    event = "lora_merged",
                    "LoRA merged into ternary base weights, adapters removed"
                );
            }

            // Try GPU acceleration
            let gpu_accel: Option<ferrisres::model::gpu_forward::GpuMatmulAccelerator> =
                match ferrisres::model::gpu_forward::GpuMatmulAccelerator::new() {
                    Ok(accel) => {
                        info!(
                            event = "gpu_available",
                            "GPU available for student inference"
                        );
                        Some(accel)
                    }
                    Err(e) => {
                        info!(event = "gpu_unavailable", error = ?e, "No GPU, using CPU-only student inference");
                        None
                    }
                };

            let gpu_dispatch = gpu_accel.as_ref().map(|gpu| {
                let profile = gpu.profile();
                let vram = gpu.estimated_vram_bytes();
                let max_buf = gpu.max_buffer_bytes();
                ferrisres::device::DispatchPlan::new(
                    profile,
                    0,
                    vram,
                    max_buf,
                    student_model.hidden_dim as u64,
                    student_model
                        .layers
                        .first()
                        .map_or(8, |l| l.num_heads as u64),
                    student_model
                        .layers
                        .first()
                        .map_or(256, |l| l.head_dim as u64),
                    student_model
                        .layers
                        .first()
                        .map_or(6144, |l| l.intermediate_dim as u64),
                    student_model.vocab_size as u64,
                    1, // decode: seq=1
                    student_model
                        .layers
                        .first()
                        .map_or(1, |l| l.num_kv_heads as u64),
                )
            });

            if let Some(ref plan) = gpu_dispatch {
                info!(event = "student_dispatch", "\n{}", plan.summary());
            }

            // Autoregressive generation on student model. The CPU generator is
            // the only decode path that applies the looped stack `visits` times
            // per token, so prefer it for a looped or tied model with no GPU.
            let mut prefix_session = if prefix_cache.is_some() {
                let artifacts: Vec<std::path::PathBuf> = std::iter::once(model_path.to_path_buf())
                    .chain(config_path.as_ref().map(std::path::PathBuf::from))
                    .chain(lora_path.as_ref().map(std::path::PathBuf::from))
                    .collect();
                let refs: Vec<&std::path::Path> = artifacts.iter().map(|p| p.as_path()).collect();
                Some(open_prefix_cache(&refs)?)
            } else {
                None
            };
            let cpu_looped = student_model.visits > 1 || student_model.lm_head.is_empty();
            let gen_tokens = if cpu_looped && gpu_accel.is_none() {
                let effective_visits = resolve_visits(visits, student_model.visits.max(1))?;
                info!(
                    event = "cpu_generator_selected",
                    visits = effective_visits,
                    "Looped/tied student model: decoding with CpuTokenGenerator"
                );
                generate_cpu_generator(
                    student_model,
                    &tokens,
                    max_tokens,
                    temperature as f32,
                    effective_visits,
                    speculative.clone(),
                    prefix_session.as_mut(),
                )?
            } else {
                if visits.is_some() {
                    warn!(
                        event = "visits_ignored",
                        "--visits applies to a loaded checkpoint's trained visits; this path has none"
                    );
                }
                if speculative.is_some() {
                    generate_speculative_full_forward(
                        &tokens,
                        max_tokens,
                        None,
                        student_model.vocab_size,
                        speculative.as_ref(),
                        |ids| student_model.forward(ids),
                    )?
                } else {
                    generate_student(
                        &student_model,
                        &tokens,
                        max_tokens,
                        temperature as f32,
                        None,
                        gpu_accel.as_ref(),
                        gpu_dispatch.as_ref(),
                        prefix_session.as_mut(),
                    )
                }
            };

            let output_text = decoder(&gen_tokens);
            let display_output = if let Some(ref mut layer) = armor_layer {
                match layer.sanitize_output(&output_text) {
                    ferrisres::SecurityVerdict::Redact(sanitized) => sanitized,
                    _ => output_text.clone(),
                }
            } else {
                output_text.clone()
            };

            info!(
                event = "student_inference_complete",
                prompt_tokens = tokens.len(),
                generated_tokens = gen_tokens.len(),
                "Student model inference complete"
            );
            println!("{}", display_output);
            return Ok(());
        }

        // ========================================================================
        // Standard teacher inference path
        // ========================================================================
        // Wrap in teacher for forward() access
        let teacher = Gemma4Teacher::new(loaded_model);

        // Diagnostic: show prompt token IDs
        info!(event = "prompt_tokens", ids = ?tokens, "Prompt token IDs (first 20)");

        if prefix_cache.is_some() {
            warn!(
                event = "prefix_cache_unsupported",
                "Prefix cache is not used on this path: the teacher model runs a full forward per step. Use a native checkpoint or --student to get the KV-cached path."
            );
        }

        // Autoregressive generation on CPU
        let gen_tokens = generate_cpu(
            &teacher,
            &tokens,
            max_tokens,
            temperature as f32,
            None,
            speculative.as_ref(),
        )
        .unwrap_or_else(|e| {
            tracing::error!(event = "speculative_generation_refused", error = %e, "{e}");
            Vec::new()
        });

        // Decode generated tokens using the same tokenizer that encoded the prompt
        let output_text = decoder(&gen_tokens);

        // Armor check
        let display_output = if let Some(ref mut layer) = armor_layer {
            match layer.sanitize_output(&output_text) {
                ferrisres::SecurityVerdict::Redact(sanitized) => sanitized,
                _ => output_text.clone(),
            }
        } else {
            output_text.clone()
        };

        info!(
            event = "cpu_inference_complete",
            prompt_tokens = tokens.len(),
            generated_tokens = gen_tokens.len(),
            "CPU inference complete"
        );
        println!("{}", display_output);
        return Ok(());
    }

    // ========================================================================
    // GPU skeleton inference path (original)
    // Only reached when --model-path is NOT provided.
    // ========================================================================
    if prefix_cache.is_some() {
        warn!(
            event = "prefix_cache_unsupported",
            "Prefix cache is not used without --model-path: this path has no KV-cached model."
        );
    }

    let compute = WgpuCompute::new().await?;
    let _capability = compute.detect_capability();

    let device = Arc::new(compute.device().clone());
    let queue = Arc::new(compute.queue().clone());

    // Apply chat template if specified
    let formatted_prompt = if let Some(ref template_name) = template {
        match ferrisres::TemplateFormat::from_name(template_name) {
            Some(fmt) => {
                let registry = ferrisres::PromptTemplateRegistry::new(fmt);
                let result = registry.apply_single(&prompt);
                info!(
                    event = "applied_template",
                    "Applied {} template", template_name
                );
                result
            }
            None => {
                info!(
                    event = "unknown_template",
                    "Unknown template '{}', using raw prompt", template_name
                );
                prompt.clone()
            }
        }
    } else {
        prompt.clone()
    };

    let tok = SimpleTokenizer::new();
    let tokens = tok.encode(&formatted_prompt);
    let vocab_size = tok.vocab_size();

    let model_config = {
        let c = BlockAttnResConfig::new(hidden_dim);
        BlockAttnResConfig {
            num_blocks,
            block_size,
            ..c
        }
    };
    // ========================================================================
    let model = BlockAttnResModel::new(
        Arc::clone(&device),
        Arc::clone(&queue),
        model_config.clone(),
        vocab_size,
    )?;

    info!(
        event = "encoded_tokens",
        "Encoded tokens ({})",
        tokens.len()
    );

    // Keep a tokenizer for encode/decode operations later in the function
    let simple_tokenizer = SimpleTokenizer::new();

    // Wire image preprocessing: upload patches to GPU and run Im2ColOp
    let mut image_patch_count: usize = 0;
    if let Some(ref image_path) = image {
        let preprocessor = ferrisres::ImagePreprocessor::new(224, 224, true);
        match std::fs::read(image_path) {
            Ok(image_data) => {
                match preprocessor.preprocess(&image_data) {
                    Ok(patches) => {
                        let num_patches = patches.len();
                        info!(
                            event = "image_preprocessed_float_values_from",
                            "Image preprocessed: {} float values from {}", num_patches, image_path
                        );

                        // Upload patches to GPU
                        let patch_bytes = bytemuck::cast_slice(&patches);
                        let patch_buf =
                            GpuBuffer::new(&device, patch_bytes.len(), Some("image_patches"))?;
                        queue.write_buffer(patch_buf.buffer(), 0, patch_bytes);

                        // Run Im2ColOp to extract patch embeddings
                        use ferrisres::compute::kernels::im2col::Im2ColOp;
                        let im2col = Im2ColOp::new(&device, &queue);
                        let patch_dim = 768; // 16×16 patches × 3 channels = 768
                        let output_size =
                            (224 / 16) * (224 / 16) * patch_dim * std::mem::size_of::<f32>();
                        let im2col_output =
                            GpuBuffer::new(&device, output_size, Some("im2col_output"))?;

                        let mut encoder =
                            device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                                label: Some("im2col_patches"),
                            });
                        im2col.dispatch_im2col(
                            &mut encoder,
                            &patch_buf,
                            &im2col_output,
                            224,
                            224,
                            3,
                            16,
                        )?;
                        queue.submit(std::iter::once(encoder.finish()));

                        image_patch_count = (224 / 16) * (224 / 16);
                        info!(
                            event = "im2col_patches_of_dim_uploaded_to",
                            "Im2Col: {} patches of dim {} uploaded to GPU",
                            image_patch_count,
                            patch_dim
                        );

                        // In a full multimodal model, the im2col_output would be projected
                        // through a linear layer to match hidden_dim, then concatenated with
                        // text token embeddings. The patch embeddings are now on GPU ready
                        // for that projection step.
                    }
                    Err(e) => warn!(
                        event = "image_preprocess_error",
                        "image preprocessing failed: {}", e
                    ),
                }
            }
            Err(e) => warn!(
                event = "image_read_error",
                "failed to read image {}: {}", image_path, e
            ),
        }
    }

    // Build the full inference pipeline
    use ferrisres::inference::generator::TokenGenerator;
    use ferrisres::{LMHead, TokenEmbedding};

    let embedding = TokenEmbedding::new(
        Arc::clone(&device),
        Arc::clone(&queue),
        model_config.hidden_dim,
        vocab_size,
    )?;
    let lm_head = LMHead::new(
        Arc::clone(&device),
        Arc::clone(&queue),
        model_config.hidden_dim,
        vocab_size,
    )?;
    let generator = TokenGenerator::new(
        Arc::new(model),
        lm_head,
        embedding,
        Arc::clone(&device),
        Arc::clone(&queue),
        2048, // max_seq_len
    )?;

    // Initialize cognitive pipeline if requested
    let cognitive_pipeline = if cognitive {
        use ferrisres::inference::cognitive_pipeline::{
            CognitivePipeline, CognitivePipelineConfig,
        };
        let cp_config = CognitivePipelineConfig {
            concepts_enabled: true,
            concepts_path: concepts_path.clone().map(|p| p.into()),
            concepts_embedding_dim: 64,
            concepts_max: 10000,
            kv_persist_enabled: persist_kv,
            kv_persist_path: kv_path.map(|p| p.into()),
            kv_capacity: 4096,
            llm_computer_enabled: true,
            llm_computer_max_program: 256,
            llm_computer_max_steps: 1024,
            mirror_test_enabled: true,
            mirror_quality_threshold: 0.5,
            mirror_max_retries: 2,
            wasm_sandbox_enabled: false,
            self_correction_enabled: true,
            episodic_memory_enabled: true,
            episodic_memory_path: concepts_path.as_ref().map(|p| {
                let mut path: std::path::PathBuf = p.clone().into();
                path.set_file_name("episodes.json");
                path
            }),
            episodic_config: None,
            tool_creation_enabled: true,
            plan_execution_enabled: true,
            tool_usage_tracking_enabled: true,
            tool_usage_path: concepts_path.as_ref().map(|p| {
                let mut path: std::path::PathBuf = p.clone().into();
                path.set_file_name("tool_usage.json");
                path
            }),
            abstraction_enabled: true,
            intrinsic_motivation_enabled: true,
            proactive_controller_enabled: true,
            emergence_benchmark_enabled: true,
            emergence_benchmark_path: concepts_path.as_ref().map(|p| {
                let mut path: std::path::PathBuf = p.clone().into();
                path.set_file_name("emergence.json");
                path
            }),
            // Phase 8: Integration
            consolidation_enabled: true,
            consolidation_interval_secs: 300,
            uncertainty_feedback_enabled: true,
            practice_enabled: true,
            max_practice_queue_size: 5,
            quality_propagation_enabled: true,
            tool_exploration_enabled: true,
            tool_exploration_epsilon: 0.1,
            learn_tool_enabled: false, // Disabled by default for safety
            learn_max_per_session: 5,
            learn_max_per_hour: 20,
            learn_cooldown_secs: 60,
            learn_preflight_check: true,
            // Phase 19-27: Autonomous learning loop
            covo_enabled: false,
            covo_volatility_weight: 0.5,
            covo_temperature: 1.0,
            skill_kb_enabled: false,
            skill_kb_min_attempts: 3,
            skill_kb_min_success_rate: 0.6,
            fdal_enabled: false,
            domain_detector_enabled: false,
            subgoal_generator_enabled: false,
            plan_cache_enabled: false,
            self_mod_guard_enabled: false,
            tool_bootstrapper_enabled: false,
        };
        info!(event = "cognitive_pipeline_enabled", "Cognitive pipeline enabled: concepts={}, llm_computer={}, mirror_test={}, tool_creation={}, plans={}, usage_tracking={}",
            cp_config.concepts_enabled, cp_config.llm_computer_enabled, cp_config.mirror_test_enabled,
            cp_config.tool_creation_enabled, cp_config.plan_execution_enabled, cp_config.tool_usage_tracking_enabled);
        Some(std::sync::Arc::new(std::sync::Mutex::new(
            CognitivePipeline::new(cp_config),
        )))
    } else {
        None
    };

    let gen_config = ferrisres::inference::generator::GenerateConfig {
        temperature: temperature as f32,
        max_tokens,
        context_extension: yarn_scale.map(|scale| {
            ferrisres::inference::context_extension::ContextExtensionConfig::yarn(
                4096,
                (4096.0 * scale) as usize,
            )
        }),
        cognitive_pipeline,
        speculative: speculative.clone(),
        ..Default::default()
    };

    let final_output = if let Some(ref pipeline_arc) = gen_config.cognitive_pipeline {
        // Use cognitive pipeline for full augmented generation
        let mut pipeline = pipeline_arc.lock().unwrap();
        let result = pipeline.process_generation(&formatted_prompt, |augmented_prompt| {
            let aug_tokens = simple_tokenizer.encode(augmented_prompt);
            match generator.generate(
                &aug_tokens,
                &ferrisres::inference::generator::GenerateConfig {
                    temperature: temperature as f32,
                    max_tokens,
                    speculative: speculative.clone(),
                    ..Default::default()
                },
            ) {
                Ok(tokens) => simple_tokenizer.decode(&tokens),
                Err(_) => "[generation error]".to_string(),
            }
        });
        info!(event = "cognitive_generation_complete",
            "cognitive: concepts_retrieved={}, concepts_stored={}, tool_called={}, mirror_quality={:?}, retries={}",
            result.concepts_retrieved, result.concepts_stored, result.tool_called, result.mirror_quality, result.retries);
        result.output
    } else {
        let output_tokens = generator.generate(&tokens, &gen_config)?;
        simple_tokenizer.decode(&output_tokens)
    };

    // Sanitize output with Armor if enabled
    let display_output = if let Some(ref mut layer) = armor_layer {
        match layer.sanitize_output(&final_output) {
            ferrisres::SecurityVerdict::Redact(sanitized) => {
                info!(event = "armor_output_redacted", "Output sanitized by Armor");
                sanitized
            }
            _ => final_output.clone(),
        }
    } else {
        final_output.clone()
    };

    info!(
        event = "generation_complete",
        "generated output{}",
        if image_patch_count > 0 {
            format!(" (with {} image patches)", image_patch_count)
        } else {
            String::new()
        }
    );
    println!("{}", display_output);

    Ok(())
}

async fn cmd_benchmark(
    _hidden_dim: usize,
    _num_blocks: usize,
    _block_size: usize,
    iterations: u32,
) -> anyhow::Result<()> {
    info!(
        event = "initializing_benchmark_iterations",
        "Initializing benchmark ({} iterations)", iterations
    );
    warn!(
        event = "benchmark_gpu_only",
        "This subcommand measures GPU kernels only (matmul, RMSNorm, softmax, elementwise). \
         It never runs a ternary CPU kernel, and --hidden-dim/--num-blocks/--block-size are \
         accepted but unused. For the CPU model, run `cargo bench --bench ternary_kernels`."
    );

    let compute = match WgpuCompute::new().await {
        Ok(compute) => compute,
        Err(e) => {
            return Err(anyhow::anyhow!(
                "`benchmark` is GPU-only and no usable wgpu adapter was found ({e}). \
                 It does not measure the CPU ternary model. For the CPU kernels and the \
                 decode/prefill path, run: cargo bench --bench ternary_kernels"
            ));
        }
    };
    let capability = compute.detect_capability();
    info!(
        event = "adapter",
        "Adapter: {} ({})", capability.adapter_name, capability.backend
    );

    let device = Arc::new(compute.device().clone());
    let queue = Arc::new(compute.queue().clone());

    let matmul_op = MatMulOp::new(&device, &queue);
    let rmsnorm_op = RmsNormOp::new(&device)?;
    let softmax_op = SoftmaxOp::new(&device, &queue)?;
    let ew_op = ElementWiseOp::new(&device, &queue);

    info!("");
    info!(event = "benchmark_results", "=== Benchmark Results ===");
    info!("");

    for size in [128u32, 256u32, 512u32] {
        let bytes = size as usize * size as usize * std::mem::size_of::<f32>();
        let a = GpuBuffer::new(&device, bytes, Some("bench_a"))?;
        let b = GpuBuffer::new(&device, bytes, Some("bench_b"))?;
        let c_buf = GpuBuffer::new(&device, bytes, Some("bench_c"))?;

        let start = Instant::now();
        for _ in 0..iterations {
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("bench_matmul"),
            });
            matmul_op.dispatch(&mut encoder, &a, &b, &c_buf, size, size, size)?;
            queue.submit(std::iter::once(encoder.finish()));
        }
        device.poll(wgpu::PollType::wait_indefinitely())?;
        let elapsed = start.elapsed();
        let flops = 2.0 * (size as f64).powi(3) * iterations as f64;
        let gflops = flops / elapsed.as_secs_f64() / 1e9;

        info!(
            event = "matmul_x_total_gflops",
            "MatMul {}x{}: {:.2?} total, {:.2} GFLOPS", size, size, elapsed, gflops
        );
    }

    info!("");

    for hd in [512u32, 1024u32] {
        let rows = 1u32;
        let bytes = rows as usize * hd as usize * std::mem::size_of::<f32>();
        let input = GpuBuffer::new(&device, bytes, Some("bench_rn_in"))?;
        let output = GpuBuffer::new(&device, bytes, Some("bench_rn_out"))?;

        let start = Instant::now();
        for _ in 0..iterations {
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("bench_rmsnorm"),
            });
            rmsnorm_op.dispatch(&device, &queue, &mut encoder, &input, &output, rows, hd)?;
            queue.submit(std::iter::once(encoder.finish()));
        }
        device.poll(wgpu::PollType::wait_indefinitely())?;
        let elapsed = start.elapsed();
        let us_per_call = elapsed.as_micros() as f64 / iterations as f64;

        info!(
            event = "rmsnorm_hidden_dim_total_us_call",
            "RmsNorm hidden_dim={}: {:.2?} total, {:.1} us/call", hd, elapsed, us_per_call
        );
    }

    info!("");

    for (rows, cols) in [(1u32, 512u32), (8u32, 512u32)] {
        let bytes = rows as usize * cols as usize * std::mem::size_of::<f32>();
        let input = GpuBuffer::new(&device, bytes, Some("bench_sm_in"))?;
        let output = GpuBuffer::new(&device, bytes, Some("bench_sm_out"))?;

        let start = Instant::now();
        for _ in 0..iterations {
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("bench_softmax"),
            });
            softmax_op.dispatch(&mut encoder, &input, &output, rows, cols)?;
            queue.submit(std::iter::once(encoder.finish()));
        }
        device.poll(wgpu::PollType::wait_indefinitely())?;
        let elapsed = start.elapsed();
        let us_per_call = elapsed.as_micros() as f64 / iterations as f64;

        info!(
            event = "softmax_x_total_us_call",
            "Softmax {}x{}: {:.2?} total, {:.1} us/call", rows, cols, elapsed, us_per_call
        );
    }

    info!("");

    let numel = 4096u32;
    let bytes = numel as usize * std::mem::size_of::<f32>();
    let a = GpuBuffer::new(&device, bytes, Some("bench_ew_a"))?;
    let b = GpuBuffer::new(&device, bytes, Some("bench_ew_b"))?;
    let c_buf = GpuBuffer::new(&device, bytes, Some("bench_ew_c"))?;

    for op_name in ["add", "scale", "relu"] {
        let start = Instant::now();
        for _ in 0..iterations {
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("bench_ew"),
            });
            match op_name {
                "add" => ew_op.dispatch_add(&mut encoder, &a, &b, &c_buf, numel)?,
                "scale" => ew_op.dispatch_scale(&mut encoder, &a, &c_buf, 0.5f32, numel)?,
                "relu" => ew_op.dispatch_relu(&mut encoder, &a, &c_buf, numel)?,
                _ => unreachable!(),
            }
            queue.submit(std::iter::once(encoder.finish()));
        }
        device.poll(wgpu::PollType::wait_indefinitely())?;
        let elapsed = start.elapsed();
        let us_per_call = elapsed.as_micros() as f64 / iterations as f64;

        info!(
            event = "elementwise_numel_total_us_call",
            "ElementWise {} numel={}: {:.2?} total, {:.1} us/call",
            op_name,
            numel,
            elapsed,
            us_per_call
        );
    }

    info!("");
    info!(event = "benchmark_complete", "=== Benchmark Complete ===");

    Ok(())
}

/// Resolve a model config name to a Gemma4Config.
fn resolve_model_config(config_name: &str) -> anyhow::Result<gemma_mapper::Gemma4Config> {
    use ferrisres::model::gemma_mapper::Gemma4Config;
    match config_name {
        "e2b" => {
            info!(event = "model_config_selected", config = "e2b", "Using Gemma 4 E2B config");
            Ok(Gemma4Config::gemma4_e2b())
        }
        "e4b" => {
            info!(event = "model_config_selected", config = "e4b", "Using Gemma 4 E4B config");
            Ok(Gemma4Config::gemma4_e4b())
        }
        "12b" => {
            info!(event = "model_config_selected", config = "12b", "Using Gemma 4 12B config");
            Ok(Gemma4Config::gemma4_12b())
        }
        "27b" => {
            info!(event = "model_config_selected", config = "27b", "Using Gemma 4 27B config");
            Ok(Gemma4Config::gemma4_27b())
        }
        "27b-mm" => {
            info!(event = "model_config_selected", config = "27b-mm", "Using Gemma 4 27B Multimodal config");
            Ok(Gemma4Config::gemma4_27b_mm())
        }
        "26b-a4b" => {
            info!(event = "model_config_selected", config = "26b-a4b", "Using Gemma 4 26B A4B config");
            Ok(Gemma4Config::gemma4_26b_a4b())
        }
        "31b" => {
            info!(event = "model_config_selected", config = "31b", "Using Gemma 4 31B config");
            Ok(Gemma4Config::gemma4_31b())
        }
        "llama3-8b" => {
            info!(event = "model_config_selected", config = "llama3-8b", "Using LLaMA 3.1 8B config");
            Ok(Gemma4Config::llama3_8b())
        }
        "llama3-70b" => {
            info!(event = "model_config_selected", config = "llama3-70b", "Using LLaMA 3.1 70B config");
            Ok(Gemma4Config::llama3_70b())
        }
        "mistral-7b" => {
            info!(event = "model_config_selected", config = "mistral-7b", "Using Mistral 7B config");
            Ok(Gemma4Config::mistral_7b())
        }
        "mixtral-8x7b" => {
            info!(event = "model_config_selected", config = "mixtral-8x7b", "Using Mixtral 8x7B config");
            Ok(Gemma4Config::mixtral_8x7b())
        }
        "phi3-mini" => {
            info!(event = "model_config_selected", config = "phi3-mini", "Using Phi-3 Mini config");
            Ok(Gemma4Config::phi3_mini())
        }
        "qwen2-7b" => {
            info!(event = "model_config_selected", config = "qwen2-7b", "Using Qwen 2.5 7B config");
            Ok(Gemma4Config::qwen2_7b())
        }
        other => anyhow::bail!("Unknown model config: '{}'. Valid: e2b, e4b, 12b, 27b, 27b-mm, 26b-a4b, 31b, llama3-8b, llama3-70b, mistral-7b, mixtral-8x7b, phi3-mini, qwen2-7b", other),
    }
}

async fn cmd_distill(
    model_path: String,
    config_name: String,
    seq_len: usize,
    steps: usize,
    learning_rate: f64,
    temperature: f64,
    data_path: Option<String>,
    output_path: String,
    log_every: usize,
    resume_path: Option<String>,
    model_format: String,
    tokenizer_path: Option<String>,
    checkpoint_every: usize,
    converge_threshold: f64,
    converge_patience: usize,
    data_format: DataFormat,
    chat_template: ChatTemplate,
    require_provenance: bool,
    // use_gpu removed — now determined by DispatchPlan from model size + device capabilities
) -> anyhow::Result<()> {
    info!(
        event = "ferrisres_gemma_4_block_attnres_distillation",
        "=== FerrisRes Gemma 4 → Block AttnRes Distillation ==="
    );

    // Parse config
    let config = match config_name.as_str() {
        "e2b" => { info!(event = "model_config_selected", config = "e2b", "Using Gemma 4 E2B config (dense, ~4 GB)"); Gemma4Config::gemma4_e2b() }

        "e4b" => { info!(event = "model_config_selected", config = "e4b", "Using Gemma 4 E4B config (MoE-16, ~8 GB)"); Gemma4Config::gemma4_e4b() }

        "12b" => { info!(event = "model_config_selected", config = "12b", "Using Gemma 4 12B config (MoE-128, ~24 GB)"); Gemma4Config::gemma4_12b() }

        "27b" => { info!(event = "model_config_selected", config = "27b", "Using Gemma 4 27B config (MoE-128, ~54 GB)"); Gemma4Config::gemma4_27b() }

        "27b-mm" => { info!(event = "model_config_selected", config = "27b-mm", "Using Gemma 4 27B Multimodal IT config (dense, 35 layers, ~10 GB)"); Gemma4Config::gemma4_27b_mm() }

        "26b-a4b" => { info!(event = "model_config_selected", config = "26b-a4b", "Using Gemma 4 26B A4B config (MoE-128, 30 layers)"); Gemma4Config::gemma4_26b_a4b() }

        "31b" => { info!(event = "model_config_selected", config = "31b", "Using Gemma 4 31B config (dense, 60 layers, ~62 GB)"); Gemma4Config::gemma4_31b() }

        "llama3-8b" => { info!(event = "model_config_selected", config = "llama3-8b", "Using LLaMA 3.1 8B config"); Gemma4Config::llama3_8b() }

        "llama3-70b" => { info!(event = "model_config_selected", config = "llama3-70b", "Using LLaMA 3.1 70B config"); Gemma4Config::llama3_70b() }

        "mistral-7b" => { info!(event = "model_config_selected", config = "mistral-7b", "Using Mistral 7B config"); Gemma4Config::mistral_7b() }

        "mixtral-8x7b" => { info!(event = "model_config_selected", config = "mixtral-8x7b", "Using Mixtral 8x7B config"); Gemma4Config::mixtral_8x7b() }

        "phi3-mini" => { info!(event = "model_config_selected", config = "phi3-mini", "Using Phi-3 Mini config"); Gemma4Config::phi3_mini() }

        "qwen2-7b" => { info!(event = "model_config_selected", config = "qwen2-7b", "Using Qwen 2.5 7B config"); Gemma4Config::qwen2_7b() }

        other => anyhow::bail!("Unknown config '{}'. Use: e2b, e4b, 12b, 27b, 27b-mm, 26b-a4b, 31b, llama3-8b, llama3-70b, mistral-7b, mixtral-8x7b, phi3-mini, qwen2-7b", other),
    };

    info!(
        event = "model_config",
        hidden = config.hidden_dim,
        layers = config.num_layers,
        heads = config.num_heads,
        vocab = config.vocab_size,
        "model config"
    );

    // Load weights
    info!(
        event = "loading_weights_from",
        "Loading weights from: {}", model_path
    );
    let path = std::path::Path::new(&model_path);
    if !path.exists() {
        anyhow::bail!("Model file not found: {}", model_path);
    }

    // Check RAM BEFORE loading — decide skeleton vs full
    let model_file_bytes = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    let available_ram = ferrisres::device::dispatch::DispatchPlan::available_ram_bytes();
    // Layer weights are ~48% of model file. Need available RAM > that + overhead.
    let layer_weights_ram = (model_file_bytes as f64 * 0.48) as u64;
    let use_skeleton = available_ram > 0 && available_ram < layer_weights_ram * 3;

    let model1 = if use_skeleton {
        info!(
            event = "skeleton_mode",
            available_ram_gb = available_ram as f64 / 1e9,
            model_gb = model_file_bytes as f64 / 1e9,
            "Loading skeleton model via file I/O (no mmap, low RAM)"
        );
        let mut file_st = ferrisres::model::safetensors::FileSafetensors::open(path)
            .map_err(|e| anyhow::anyhow!("Failed to open model file: {}", e))?;
        gemma_mapper::MappedGemma4Model::from_file_skeleton(config.clone(), &mut file_st)
            .map_err(|e| anyhow::anyhow!("Failed to load skeleton model: {}", e))?
    } else {
        let load_model = |p: &std::path::Path| -> Result<gemma_mapper::MappedGemma4Model, String> {
            match model_format.as_str() {
                "gguf" => load_gemma4_model_gguf(p, config.clone()),
                _ => load_gemma4_model_mmap(p, config.clone()),
            }
        };
        load_model(path).map_err(|e| anyhow::anyhow!("Failed to load model: {}", e))?
    };

    let total_params = model1.embed_tokens.len()
        + model1
            .layers
            .iter()
            .map(|l| {
                let attn = l.attn.q_proj.len()
                    + l.attn.k_proj.len()
                    + l.attn.v_proj.len()
                    + l.attn.o_proj.len();
                let ffn = match &l.ffn {
                    gemma_mapper::Gemma4FfnWeights::Dense {
                        gate_proj,
                        up_proj,
                        down_proj,
                    } => gate_proj.len() + up_proj.len() + down_proj.len(),
                    gemma_mapper::Gemma4FfnWeights::Moe {
                        router,
                        expert_gates,
                        expert_ups,
                        expert_downs,
                    } => {
                        router.len()
                            + expert_gates.iter().map(|v| v.len()).sum::<usize>()
                            + expert_ups.iter().map(|v| v.len()).sum::<usize>()
                            + expert_downs.iter().map(|v| v.len()).sum::<usize>()
                    }
                };
                attn + ffn
            })
            .sum::<usize>()
        + model1.final_norm.len()
        + model1.lm_head.len();
    info!(
        event = "model_loaded",
        layers = model1.layers.len(),
        params = total_params,
        skeleton = use_skeleton,
        "model loaded"
    );

    // Create teacher (frozen) — compute logits, then free weights
    let teacher = Gemma4Teacher::new(model1);
    info!(
        event = "teacher_model_created_frozen",
        "Teacher model created (frozen)"
    );

    // Load training data
    let hf_tokenizer = if let Some(ref tok_path) = tokenizer_path {
        let tok = HfTokenizer::from_tokenizer_json(std::path::Path::new(tok_path))
            .map_err(|e| anyhow::anyhow!("Failed to load tokenizer: {}", e))?;
        info!(
            event = "loaded_tokenizer_with_vocab_size",
            "Loaded tokenizer with vocab size {}",
            tok.vocab_size()
        );
        Some(tok)
    } else {
        info!(
            event = "no_tokenizer_specified_using_byte_fallback",
            "No tokenizer specified, using byte-fallback tokenization"
        );
        None
    };

    if let Some(ref tok) = hf_tokenizer {
        let tok_vocab = tok.vocab_size();
        let model_vocab = teacher.model().embed_tokens.len() / config.hidden_dim.max(1);
        if tok_vocab != config.vocab_size || tok_vocab != model_vocab {
            anyhow::bail!(
                "distill_tokenizer_mismatch: teacher/student tokenizer vocab_size={} but model config vocab_size={} and weights vocab_size={}; teacher and student must use the same tokenizer",
                tok_vocab,
                config.vocab_size,
                model_vocab
            );
        }
    }

    let token_ids = if let Some(ref dp) = data_path {
        info!(
            event = "loading_training_data_from",
            "Loading training data from: {}", dp
        );
        let path = std::path::Path::new(dp);
        let resolved_format = data_format
            .resolve(path)
            .map_err(|e| anyhow::anyhow!("{}", e))?;
        let options = DatasetOptions { require_provenance };
        let mut examples =
            load_dataset_with(path, data_format, &options).map_err(|e| anyhow::anyhow!("{}", e))?;

        let mut ids: Vec<u32> = Vec::new();
        let mut example_count: u64 = 0;
        let mut rendered_tokens: u64 = 0;

        while let Some(example) = examples.next() {
            let example = example.map_err(|e| anyhow::anyhow!("{}", e))?;
            let rendered = example.render(chat_template);
            let encoded: Vec<u32> = match hf_tokenizer {
                Some(ref tok) => tok.encode_raw(&rendered),
                None => rendered.bytes().map(|b| b as u32).collect(),
            };
            example_count += 1;
            rendered_tokens += encoded.len() as u64;
            ids.extend_from_slice(&encoded);
        }

        info!(
            event = "dataset_loaded",
            examples = example_count,
            rendered_tokens = rendered_tokens,
            format = resolved_format.as_str(),
            template = chat_template.as_str(),
            "Loaded {} example(s) from {} and rendered {} token(s)",
            example_count,
            resolved_format.as_str(),
            rendered_tokens
        );

        if let Some(report) = examples.stats().provenance_summary() {
            let stats = examples.stats();
            warn!(
                event = "dataset_missing_provenance",
                source = stats.missing_source,
                licence = stats.missing_licence,
                redacted = stats.missing_redacted,
                "{}",
                report
            );
        }

        if hf_tokenizer.is_some() {
            info!(
                event = "tokenized_to_tokens_using_provided_tokenizer",
                "Tokenized to {} tokens using provided tokenizer",
                ids.len()
            );
        } else {
            info!(
                event = "loaded_byte_level_tokens_from_training",
                "Loaded {} byte-level tokens from training data",
                ids.len()
            );
        }
        ids
    } else {
        info!(
            event = "no_training_data_provided_using_synthetic",
            "No training data provided, using synthetic tokens"
        );
        (0..10000).map(|i| i % config.vocab_size as u32).collect()
    };

    // === DispatchPlan: model-size-aware CPU/GPU delegation ===
    // No more --gpu flag. We detect GPU, measure model size, and compute
    // per-op dispatch decisions.
    info!(
        event = "model_file_size",
        bytes = model_file_bytes,
        size_gb = format!("{:.2}", model_file_bytes as f64 / 1e9)
    );

    let gpu_accel: Option<ferrisres::model::gpu_forward::GpuMatmulAccelerator> =
        match ferrisres::model::gpu_forward::GpuMatmulAccelerator::new() {
            Ok(mut accel) => match accel.validate_model(teacher.model()) {
                Ok(()) => Some(accel),
                Err(e) => {
                    info!(event = "gpu_validation_failed", error = %e, "GPU validation failed, falling back to CPU");
                    None
                }
            },
            Err(e) => {
                info!(event = "gpu_unavailable", error = ?e, "No GPU available, using CPU-only dispatch");
                None
            }
        };

    // Build DispatchPlan from real measurements
    let (profile, vram_bytes, max_buffer_bytes) = match &gpu_accel {
        Some(gpu) => (
            gpu.profile(),
            gpu.estimated_vram_bytes(),
            gpu.max_buffer_bytes(),
        ),
        None => (ferrisres::device::DeviceProfile::Integrated, 0, 0),
    };
    let dispatch = ferrisres::device::DispatchPlan::new(
        profile,
        model_file_bytes,
        vram_bytes,
        max_buffer_bytes,
        config.hidden_dim as u64,
        config.num_heads as u64,
        config.head_dim as u64,
        config.intermediate_dim as u64,
        config.vocab_size as u64,
        seq_len as u64,
        config.num_kv_heads as u64,
    );
    info!(event = "dispatch_plan", "\n{}", dispatch.summary());

    // Pre-compute teacher logits for each chunk, then drop teacher to free ~10GB
    info!(
        event = "teacher_precompute_start",
        "pre-computing teacher logits"
    );
    let mut teacher_logits_chunks: Vec<Vec<f32>> = Vec::new();
    let mut frozen_states_per_chunk: Vec<Vec<Vec<f32>>> = Vec::new();
    let num_chunks = (token_ids.len() + seq_len - 1) / seq_len;

    if gpu_accel.is_some() && dispatch.attn_qkv_dispatch != ferrisres::device::OpTarget::Cpu {
        // GPU-accelerated teacher forward
        let accel = gpu_accel.as_ref().unwrap();

        // Determine upload strategy:
        // - Skeleton model: MUST stream to GPU (no layer weights in RAM)
        // - Full model + resident mode: upload from RAM
        // - Full model + no resident: JIT per-matmul
        let mut weight_cache = if use_skeleton {
            // Skeleton model: projection weights aren't in RAM, must stream from mmap to GPU
            // This works even if DispatchPlan says resident_mode=false — skeleton REQUIRES GPU.
            info!(
                event = "resident_streaming_mode",
                "Streaming weights from disk to GPU via file I/O (skeleton model, low RAM)"
            );
            match ferrisres::model::safetensors::FileSafetensors::open(path) {
                Ok(mut file_st) => match accel
                    .upload_weights_resident_streaming(&teacher.model().config, &mut file_st)
                {
                    Ok(cache) => Some(cache),
                    Err(e) => {
                        tracing::warn!(event = "streaming_upload_failed", error = ?e, "Streaming upload failed");
                        None
                    }
                },
                Err(e) => {
                    tracing::warn!(event = "file_open_failed", error = ?e, "Opening file for streaming failed");
                    None
                }
            }
        } else if dispatch.resident_mode {
            // Full model in RAM + VRAM fits: upload directly
            info!(
                event = "resident_mode",
                "Uploading weights to GPU from loaded model (resident mode)"
            );
            match accel.upload_weights_resident(teacher.model()) {
                Ok(cache) => Some(cache),
                Err(e) => {
                    tracing::warn!(event = "resident_upload_failed", error = ?e, "Resident upload failed, falling back to JIT");
                    None
                }
            }
        } else {
            info!(
                event = "jit_mode",
                "Using JIT uploads (model too large for VRAM)"
            );
            None
        };

        if let Some(ref mut cache) = weight_cache {
            // Upload lm_head + final_norm to GPU for full-GPU forward
            if let Err(e) = accel.enrich_cache_with_lm_head(
                cache,
                &teacher.model().lm_head,
                &teacher.model().final_norm,
            ) {
                tracing::warn!(event = "lm_head_upload_failed", error = ?e, "LM head upload failed, will use CPU fallback");
            }
            info!(
                event = "using_gpu_resident_for_teacher",
                "Using GPU resident weights for teacher forward (full GPU pipeline)"
            );
        } else {
            info!(
                event = "using_gpu_matmul_acceleration_for_teacher",
                "Using GPU matmul acceleration for teacher forward"
            );
        }

        // Limit pre-computed chunks to avoid OOM on Colab (12GB RAM limit)
        // Each chunk: teacher logits (134MB) + frozen states (27MB) ≈ 160MB
        // Limit to 30 chunks ≈ 4.8GB
        let max_precomputed_chunks = 30;
        let total_chunks = num_chunks.min(steps).min(max_precomputed_chunks);
        let teacher_start = std::time::Instant::now();
        for chunk_idx in 0..total_chunks {
            let chunk_start = std::time::Instant::now();
            let start = (chunk_idx * seq_len) % token_ids.len();
            let end = (start + seq_len).min(token_ids.len());
            let chunk: Vec<u32> = token_ids[start..end].to_vec();
            if chunk.len() < seq_len {
                break;
            }

            let logits = if let Some(cache) = &weight_cache {
                accel
                    .forward_resident_gpu(cache, teacher.model(), &chunk)
                    .map_err(|e| anyhow::anyhow!("GPU resident forward failed: {:?}", e))?
            } else if use_skeleton {
                anyhow::bail!("Skeleton model requires GPU resident weights but upload failed. Not enough RAM for JIT fallback.");
            } else {
                accel
                    .forward(teacher.model(), &chunk)
                    .map_err(|e| anyhow::anyhow!("GPU forward failed: {:?}", e))?
            };
            teacher_logits_chunks.push(logits);

            // Compute frozen hidden states from teacher for hidden MSE loss.
            // GPU-resident mode: skip — a full CPU forward alongside GPU would
            // exhaust Colab T4's shared memory (12GB RAM + 16GB VRAM) and
            // cause "Parent device is lost". KL divergence alone is sufficient.
            // CPU-only mode: collect states (no GPU contention).
            let frozen_states_this_chunk = if weight_cache.is_none() {
                teacher.forward_with_hidden_states(&chunk)
            } else {
                Vec::new() // GPU mode: skip hidden state collection
            };
            frozen_states_per_chunk.push(frozen_states_this_chunk);

            let elapsed = teacher_start.elapsed().as_secs_f32();
            let per_chunk = elapsed / (chunk_idx + 1) as f32;
            let remaining = per_chunk * (total_chunks - chunk_idx - 1) as f32;
            let chunk_ms = chunk_start.elapsed().as_millis();
            let tps = seq_len as f32 / chunk_start.elapsed().as_secs_f32();
            info!(
                event = "teacher_chunk",
                chunk = chunk_idx + 1,
                total = total_chunks,
                chunk_ms = chunk_ms,
                tok_per_s = format_args!("{:.2}", tps),
                elapsed_s = elapsed as u32,
                eta_s = remaining as u32,
                "teacher forward"
            );
        }
    } else if use_skeleton {
        anyhow::bail!("Skeleton model requires GPU for layer weights but no GPU available. Increase system RAM or use a GPU machine.");
    } else {
        // CPU teacher forward
        // Limit pre-computed chunks to avoid OOM
        let max_precomputed_chunks = 30;
        let total_chunks = num_chunks.min(steps).min(max_precomputed_chunks);
        let teacher_start = std::time::Instant::now();
        for chunk_idx in 0..total_chunks {
            let chunk_start = std::time::Instant::now();
            let start = (chunk_idx * seq_len) % token_ids.len();
            let end = (start + seq_len).min(token_ids.len());
            let chunk: Vec<u32> = token_ids[start..end].to_vec();
            if chunk.len() < seq_len {
                break;
            }
            let logits = teacher.forward(&chunk);
            teacher_logits_chunks.push(logits);

            // Compute frozen hidden states from teacher (same forward pass, states collected)
            let frozen = teacher.forward_with_hidden_states(&chunk);
            frozen_states_per_chunk.push(frozen);

            let elapsed = teacher_start.elapsed().as_secs_f32();
            let per_chunk = elapsed / (chunk_idx + 1) as f32;
            let remaining = per_chunk * (total_chunks - chunk_idx - 1) as f32;
            let chunk_ms = chunk_start.elapsed().as_millis();
            let tps = seq_len as f32 / chunk_start.elapsed().as_secs_f32();
            info!(
                event = "teacher_chunk",
                chunk = chunk_idx + 1,
                total = total_chunks,
                chunk_ms = chunk_ms,
                tok_per_s = format_args!("{:.2}", tps),
                elapsed_s = elapsed as u32,
                eta_s = remaining as u32,
                "teacher forward"
            );
        }
    }
    info!(
        event = "teacher_precompute_done",
        chunks = teacher_logits_chunks.len(),
        "teacher logits computed"
    );

    // Drop teacher to free ~10GB RAM
    drop(teacher);
    info!(event = "teacher_freed", "teacher weights freed");

    // Re-load model for student (single copy in memory now)
    // Always load full model — teacher was dropped, RAM is available.
    // Skeleton model is only for the teacher (pre-compute) phase.
    let load_model_full = |p: &std::path::Path| -> Result<gemma_mapper::MappedGemma4Model, String> {
        match model_format.as_str() {
            "gguf" => load_gemma4_model_gguf(p, config.clone()),
            _ => load_gemma4_model_mmap(p, config.clone()),
        }
    };
    let model2 = load_model_full(path)
        .map_err(|e| anyhow::anyhow!("Failed to reload model for student: {}", e))?;
    info!(
        event = "student_model_loaded",
        "Student model loaded for weight mapping"
    );

    // Convert teacher weights to CpuBlockAttnResModel (proper FerrisRes architecture)
    // This replaces the broken Gemma4Student with the correct BlockAttnRes student.
    let mut student = ferrisres::model::cpu_block_attn_res::gemma4_to_block_attnres(&model2);
    info!(
        event = "student_ready",
        layers = student.layers.len(),
        "student CpuBlockAttnResModel created from teacher weights"
    );

    // Drop mmap IMMEDIATELY after copying weights to student.
    // On low-RAM systems (Colab T4: 12GB), the mmap (10GB virtual) + student (4GB)
    // + MoE conversion (quadruples FFN) would OOM otherwise.
    drop(model2);
    info!(
        event = "mmap_dropped",
        "Teacher mmap dropped, RAM freed for MoE conversion"
    );

    // Estimate student model size after MoE expansion to choose expert count.
    // 4 full-size experts quadruples FFN params: ~7.3B total (29 GB as f32).
    // 2 experts doubles: ~4.2B total (17 GB as f32).
    // On 32 GB systems, 4 experts leaves <3 GB for optimizer/activations → OOM.
    let student_params_pre_moe: usize = student
        .layers
        .iter()
        .map(|l| {
            l.q_proj.weight().len()
                + l.k_proj.weight().len()
                + l.v_proj.weight().len()
                + l.out_proj.weight().len()
                + l.ffn_gate.as_ref().map_or(0, |g| g.weight().len())
                + l.ffn_up.as_ref().map_or(0, |u| u.weight().len())
                + l.ffn_down.as_ref().map_or(0, |d| d.weight().len())
        })
        .sum::<usize>()
        + student.embed_tokens.len()
        + student.lm_head.len()
        + student.final_norm.len();
    let ffn_params: usize = student
        .layers
        .iter()
        .map(|l| {
            l.ffn_gate.as_ref().map_or(0, |g| g.weight().len())
                + l.ffn_up.as_ref().map_or(0, |u| u.weight().len())
                + l.ffn_down.as_ref().map_or(0, |d| d.weight().len())
        })
        .sum();
    let available_gb = {
        // Read total RAM from /proc/meminfo (Linux)
        let total_kb: u64 = std::fs::read_to_string("/proc/meminfo")
            .ok()
            .and_then(|s| s.lines().find(|l| l.starts_with("MemTotal:"))
                .and_then(|l| l.split_whitespace().nth(1)
                .and_then(|v| v.parse::<u64>().ok())))
            .unwrap_or(32 * 1024 * 1024) // fallback: assume 32GB
            / (1024 * 1024); // KB → GB
        total_kb
    };
    // Each expert adds ffn_params worth of memory (f32 × 4 bytes)
    let est_4exp_gb = (student_params_pre_moe + 3 * ffn_params) as f64 * 4.0 / 1e9;
    let est_2exp_gb = (student_params_pre_moe + 1 * ffn_params) as f64 * 4.0 / 1e9;
    let num_experts = if est_4exp_gb > available_gb as f64 * 0.7 {
        info!(
            event = "moe_ram_adapt",
            available_gb,
            est_4exp_gb = format!("{:.1}", est_4exp_gb),
            est_2exp_gb = format!("{:.1}", est_2exp_gb),
            "Using 2 experts (4 experts would exceed 70% RAM)"
        );
        2
    } else {
        info!(
            event = "moe_ram_adapt",
            available_gb,
            est_4exp_gb = format!("{:.1}", est_4exp_gb),
            "Using 4 experts (fits in RAM)"
        );
        4
    };

    // Convert every dense FFN to MoE (FerrisRes ALWAYS produces MoE models)
    ferrisres::model::cpu_block_attn_res::dense_ffn_to_moe(&mut student, num_experts, 2, 0.01);
    let moe_layers = student.layers.iter().filter(|l| l.moe.is_some()).count();
    info!(
        event = "moe_conversion",
        moe_layers = moe_layers,
        total_layers = student.layers.len(),
        experts = num_experts,
        "Converted dense FFN to MoE"
    );

    // Attach LoRA adapters for training (rank 8, q_proj + v_proj)
    // Attention LoRA rank 8, expert FFN LoRA rank 4 (via separate config)
    let lora_config = ferrisres::training::lora::LoraConfig::targeting(
        8,
        vec![
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "moe.expert.*", // wildcard: matches all expert gate/up/down
        ],
    );
    student.attach_lora(lora_config);
    student
        .validate_distill_gradient()
        .map_err(|e| anyhow::anyhow!("distill_config_unsupported: {}", e))?;
    info!(
        event = "lora_attached",
        "LoRA adapters attached to student model"
    );

    // Create optimizer routed by DeviceProfile
    let mut optimizer = ferrisres::training::optimizer_for_profile(&profile, learning_rate as f32);
    // Register LoRA A and B matrices separately with optimizer
    if let Some(ref lora_m) = student.lora_manager {
        for (layer_idx, module_name, layer) in lora_m.adapters_iter() {
            let name_a = format!("lora_a_{}_{}", layer_idx, module_name);
            let name_b = format!("lora_b_{}_{}", layer_idx, module_name);
            // A: [rank × in_features] — this is the "input" projection
            optimizer.register_matrix(&name_a, layer.rank(), layer.in_features());
            // B: [out_features × rank] — this is the "output" projection
            optimizer.register_matrix(&name_b, layer.out_features(), layer.rank());
            // Mark LoRA B as output layer for SCALE momentum
            optimizer.mark_output_layer(&name_b);
        }
    }

    // Register MoE router weights with optimizer (Task 1)
    for (layer_idx, layer) in student.layers.iter().enumerate() {
        if let Some(ref moe) = layer.moe {
            let name = format!("router_{}", layer_idx);
            optimizer.register_matrix(&name, moe.num_experts, moe.hidden_dim);
        }
    }
    info!(
        event = "optimizer_created",
        optimizer = optimizer.name(),
        matrices = optimizer.num_registered(),
        state_mb = optimizer.state_bytes() as f64 / 1e6,
        "Optimizer created"
    );

    // Training state
    let mut global_step: usize = 0;
    let mut best_loss = f32::INFINITY;

    // Resume from checkpoint if specified
    if let Some(ref ckpt_path) = resume_path {
        // Try new format first (model + LoRA + optimizer + meta)
        let meta_path = format!("{}.meta.json", ckpt_path);
        let lora_path = format!("{}.lora.bin", ckpt_path);
        let opt_path = format!("{}.opt.bin", ckpt_path);

        if let Ok(meta_str) = std::fs::read_to_string(&meta_path) {
            if let Ok(meta) = serde_json::from_str::<serde_json::Value>(&meta_str) {
                global_step = meta["global_step"].as_u64().unwrap_or(0) as usize;
                info!(event = "resuming_meta", step = global_step);
            }
        }

        // Load LoRA adapters
        if let Ok(lora_data) = std::fs::read(&lora_path) {
            if let Some(ref mut lora_m) = student.lora_manager {
                match lora_m.deserialize_adapters(&lora_data) {
                    Ok(()) => info!(
                        event = "lora_restored",
                        adapters = lora_m.adapters_iter().count()
                    ),
                    Err(e) => warn!(event = "lora_restore_failed", error = %e),
                }
            }
        }

        // Load optimizer state
        if let Ok(opt_data) = std::fs::read(&opt_path) {
            match optimizer.deserialize_state(&opt_data) {
                Ok(()) => info!(
                    event = "optimizer_restored",
                    timestep = optimizer.timestep()
                ),
                Err(e) => warn!(event = "optimizer_restore_failed", error = %e),
            }
        }

        if global_step > 0 {
            info!(
                event = "resuming_from_checkpoint",
                step = global_step,
                optimizer = optimizer.name(),
                "Resumed from full checkpoint"
            );
        } else {
            // Fall back to old DistillationCheckpoint format
            match DistillationCheckpoint::load(std::path::Path::new(ckpt_path)) {
                Ok(ckpt) => {
                    global_step = ckpt.global_step;
                    info!(
                        event = "resuming_from_checkpoint",
                        step = global_step,
                        "resuming from old checkpoint format"
                    );
                }
                Err(e) => {
                    tracing::warn!(event = "checkpoint_load_failed", error = %e, "Failed to load checkpoint — starting fresh: {}", e);
                }
            }
        }
    }

    info!("");
    info!(
        event = "distill_start",
        total_steps = steps,
        start_step = global_step,
        seq_len = seq_len,
        lr = learning_rate,
        temp = temperature,
        optimizer = optimizer.name(),
        moe_layers = moe_layers,
        "starting distillation"
    );
    info!("");

    // Since base weights don't change during training, we only need to run
    // the full model forward ONCE per chunk. During training, we only recompute
    // from injection points where block summary layers modify the state.
    // This saves ~80% of per-step compute (skip layers before first injection).
    let vs = config.vocab_size;
    let injection_points = config.block_summary_injection_points();
    let _first_injection = injection_points.first().copied().unwrap_or(0);

    // Frozen states are now computed alongside teacher logits in the teacher loop above.
    // This section just reports stats.

    // GPU-aware matmul helper: consults DispatchPlan, does tiled GPU when needed
    // Used for student-side operations (backprop through LM head).
    // Frozen states were computed alongside teacher logits above.
    // Report stats.
    let total_states_mb = frozen_states_per_chunk
        .iter()
        .map(|c| c.iter().map(|s| s.len() * 4).sum::<usize>())
        .sum::<usize>() as f64
        / (1024.0 * 1024.0);
    info!(
        event = "frozen_states_ready",
        chunks = frozen_states_per_chunk.len(),
        size_mb = total_states_mb as u32,
        "frozen states precomputed (alongside teacher logits)"
    );

    // Run distillation using pre-computed teacher logits
    let mut results: Vec<gemma_mapper::DistillationStepResult> = Vec::new();

    let train_start = std::time::Instant::now();
    let mut prev_loss = f32::NAN;
    let mut loss_ema = f32::NAN; // Exponential moving average for smoothing
    let target_step = global_step + steps;
    let mut converge_best_loss = f32::INFINITY;
    let mut converge_steps_no_improve: usize = 0;

    while global_step < target_step {
        let step_start = std::time::Instant::now();
        let chunk_idx = global_step % teacher_logits_chunks.len();
        let batch_idx = global_step % (token_ids.len() / seq_len.max(1));
        let start = (batch_idx * seq_len) % token_ids.len();
        let end = (start + seq_len).min(token_ids.len());
        let batch_tokens = &token_ids[start..end];
        let actual_seq = batch_tokens.len();

        let teacher_logits = &teacher_logits_chunks[chunk_idx];

        // Student forward using CpuBlockAttnResModel.
        // Stores activations inline for proper layer-by-layer backward.
        // Note: we only use forward_train (not forward_gpu) because:
        // 1. forward_train stores activations needed for backward pass
        // 2. GPU ternary matmul gives same results as CPU (same packed weights)
        // 3. Avoids double-forward (GPU logits + CPU activations = 2× cost)
        let train_output = student.forward_train(batch_tokens);
        let student_logits = &train_output.logits;
        let routing_data = &train_output.routing_data;
        let _activations = &train_output.activations;
        let _final_hidden = &train_output.final_hidden;

        // KL divergence loss and its gradient w.r.t. student logits.
        let (kl_loss, d_logits) = gemma_mapper::kl_divergence_loss_and_grad(
            teacher_logits,
            student_logits,
            temperature as f32,
            vs,
            actual_seq,
        );

        // Hidden state matching loss: MSE between teacher and student per-layer states.
        // Uses per_layer_hidden collected during forward_train (no extra forward pass).
        let mut layer_output_grads: Vec<Vec<f32>> = vec![Vec::new(); student.num_layers];
        let hidden_mse_loss = if chunk_idx < frozen_states_per_chunk.len()
            && !train_output.per_layer_hidden.is_empty()
        {
            let teacher_states = &frozen_states_per_chunk[chunk_idx];
            let student_states = &train_output.per_layer_hidden;
            if teacher_states.len() == student_states.len() && !teacher_states.is_empty() {
                let mut total_mse = 0.0f32;
                let mut num_layers_compared = 0usize;
                let mut compared_layers: Vec<usize> = Vec::new();
                for layer_idx in (0..teacher_states.len()).step_by(5) {
                    let t_state = &teacher_states[layer_idx];
                    let s_state = &student_states[layer_idx];
                    if t_state.len() == s_state.len() {
                        let mse: f32 = t_state
                            .iter()
                            .zip(s_state.iter())
                            .map(|(t, s)| (t - s) * (t - s))
                            .sum::<f32>()
                            / t_state.len() as f32;
                        total_mse += mse;
                        num_layers_compared += 1;
                        compared_layers.push(layer_idx);
                    }
                }
                if num_layers_compared > 0 {
                    let avg = total_mse / num_layers_compared as f32;
                    // loss term = 0.5 * avg; d/ds = (s - t) / (N * num_compared)
                    for &layer_idx in &compared_layers {
                        let t_state = &teacher_states[layer_idx];
                        let s_state = &student_states[layer_idx];
                        let n = t_state.len() as f32;
                        let scale = 1.0 / (n * num_layers_compared as f32);
                        layer_output_grads[layer_idx] = s_state
                            .iter()
                            .zip(t_state.iter())
                            .map(|(s, t)| (s - t) * scale)
                            .collect();
                    }
                    avg
                } else {
                    0.0
                }
            } else {
                0.0
            }
        } else {
            0.0
        };

        // MoE Load balance loss: num_experts × Σ(f_i × P_i)
        // Prevents router collapse (all tokens going to one expert).
        // Uses routing data collected inline during student forward — no extra pass.
        let balance_loss = if !routing_data.is_empty() {
            let mut total_balance = 0.0f32;
            for rd in routing_data {
                let ne = rd.gate_probs.len() / actual_seq.max(1);
                if ne == 0 {
                    continue;
                }
                let mut f = vec![0.0f32; ne]; // fraction of tokens per expert
                let mut p = vec![0.0f32; ne]; // mean router prob per expert
                let tk = rd.selected_experts.len() / actual_seq.max(1);
                for t in 0..actual_seq {
                    for e in 0..ne {
                        p[e] += rd.gate_probs[t * ne + e];
                    }
                    for k in 0..tk {
                        let idx = rd.selected_experts[t * tk + k];
                        if idx < ne {
                            f[idx] += 1.0;
                        }
                    }
                }
                for e in 0..ne {
                    f[e] /= actual_seq as f32;
                    p[e] /= actual_seq as f32;
                    total_balance += f[e] * p[e];
                }
                total_balance *= ne as f32;
            }
            total_balance / routing_data.len() as f32 // average across layers
        } else {
            0.0
        };

        // Combined loss: KL + 0.5 * hidden_MSE + 0.01 * balance_loss
        let loss = kl_loss + 0.5 * hidden_mse_loss + 0.01 * balance_loss;

        // Update EMA
        loss_ema = if loss_ema.is_nan() {
            loss
        } else {
            0.9 * loss_ema + 0.1 * loss
        };
        if loss < best_loss {
            best_loss = loss;
        }

        // === Real reverse-mode gradients (dense/MoE/PLE/KV-sharing) ===
        let extras = ferrisres::training::block_backward::BackwardExtras {
            layer_output_grads: &layer_output_grads,
            balance_loss_weight: 0.01,
        };
        let grads = student
            .compute_distill_gradients(batch_tokens, &train_output, &d_logits, extras)
            .map_err(|e| anyhow::anyhow!("distill_gradient_failed: {}", e))?;
        let grad_norm_sq = ferrisres::training::block_backward::apply_model_gradients(
            &mut student,
            &grads,
            &mut *optimizer,
        );
        let grad_norm = grad_norm_sq.sqrt();

        let lr = learning_rate as f32;

        let step_ms = step_start.elapsed().as_millis();
        let tps = actual_seq as f32 / step_start.elapsed().as_secs_f32();
        let steps_done = global_step + 1; // steps completed so far in this run
        let elapsed = train_start.elapsed().as_secs_f32();
        let per_step = elapsed / steps_done as f32;
        let remaining = target_step - global_step - 1;
        let eta = per_step * remaining as f32;
        let loss_delta = if prev_loss.is_nan() {
            0.0
        } else {
            loss - prev_loss
        };

        results.push(gemma_mapper::DistillationStepResult {
            step: global_step,
            kl_loss: kl_loss,
            bridge_weight: hidden_mse_loss,
            learning_rate: lr,
            layer_cosine_sim: vec![],
        });

        if global_step % log_every == 0 {
            info!(
                event = "distill_step",
                step = global_step,
                target = target_step,
                loss = format_args!("{:.6}", loss),
                loss_delta = format_args!("{:+.6}", loss_delta),
                loss_ema = format_args!("{:.6}", loss_ema),
                best_loss = format_args!("{:.6}", best_loss),
                grad_norm = format_args!("{:.3e}", grad_norm),
                balance_loss = format_args!("{:.6}", balance_loss),
                lr = format_args!("{:.2e}", lr),
                step_ms = step_ms,
                tok_per_s = format_args!("{:.2}", tps),
                eta_s = eta as u32,
                "distillation step"
            );
        }

        // Mid-training checkpoint
        if checkpoint_every > 0 && (global_step + 1) % checkpoint_every == 0 {
            let ckpt_path = format!("{}_step{}", output_path, global_step + 1);
            match ferrisres::model::checkpoint::save_model(&student, &ckpt_path) {
                Ok(()) => {
                    // Save LoRA adapters alongside model weights
                    if let Some(ref lora_m) = student.lora_manager {
                        let lora_path = format!("{}.lora.bin", ckpt_path);
                        let lora_data = lora_m.serialize_adapters();
                        match std::fs::write(&lora_path, &lora_data) {
                            Ok(()) => {
                                info!(event = "lora_saved", bytes = lora_data.len(), path = %lora_path)
                            }
                            Err(e) => warn!(event = "lora_save_failed", error = %e),
                        }
                    }
                    // Save optimizer state
                    let opt_path = format!("{}.opt.bin", ckpt_path);
                    let opt_data = optimizer.serialize_state();
                    match std::fs::write(&opt_path, &opt_data) {
                        Ok(()) => {
                            info!(event = "optimizer_saved", bytes = opt_data.len(), path = %opt_path)
                        }
                        Err(e) => warn!(event = "optimizer_save_failed", error = %e),
                    }
                    // Save training metadata (global step)
                    let meta_path = format!("{}.meta.json", ckpt_path);
                    let meta = serde_json::json!({"global_step": global_step + 1});
                    match std::fs::write(&meta_path, meta.to_string()) {
                        Ok(()) => {}
                        Err(e) => warn!(event = "meta_save_failed", error = %e),
                    }
                    info!(event = "checkpoint_saved", step = global_step + 1, path = %ckpt_path, "Full checkpoint saved (model + LoRA + optimizer)");
                }
                Err(e) => {
                    warn!(event = "checkpoint_save_failed", step = global_step + 1, error = %e, "Failed to save checkpoint")
                }
            }
        }

        prev_loss = loss;
        global_step += 1;
        if loss < 1e-6 {
            break;
        }

        // Convergence detection
        if converge_threshold > 0.0 {
            if loss < converge_best_loss * (1.0 - converge_threshold as f32) {
                converge_best_loss = loss;
                converge_steps_no_improve = 0;
            } else {
                converge_steps_no_improve += 1;
                if converge_steps_no_improve >= converge_patience {
                    info!(
                        event = "converged",
                        step = global_step,
                        loss = format_args!("{:.6}", loss),
                        best_loss = format_args!("{:.6}", converge_best_loss),
                        patience = converge_patience,
                        threshold = format_args!("{:.4}", converge_threshold),
                        "loss converged — stopping early"
                    );
                    break;
                }
            }
        }
    }

    // Report results
    info!("");
    info!(
        event = "distillation_results",
        "=== Distillation Results ==="
    );
    info!(
        event = "steps_completed",
        "Steps completed: {}",
        results.len()
    );

    if let Some(first) = results.first() {
        info!(
            event = "initial_kl_loss",
            "Initial KL loss: {:.6}", first.kl_loss
        );
    }
    if let Some(last) = results.last() {
        info!(
            event = "final_kl_loss",
            "Final KL loss:   {:.6}", last.kl_loss
        );
    }

    // Log loss curve
    for result in &results {
        if result.step % log_every == 0 {
            info!(
                event = "distill_step_summary",
                step = result.step,
                loss = result.kl_loss,
                lr = result.learning_rate,
                "distillation step summary"
            );
        }
    }

    // Save trained Block-MoE-Res model
    match ferrisres::model::checkpoint::save_model(&student, &output_path) {
        Ok(()) => {
            info!(event = "model_saved", path = %output_path, "Trained model saved");
            // Save final LoRA adapters
            if let Some(ref lora_m) = student.lora_manager {
                let lora_path = format!("{}.lora.bin", output_path);
                let lora_data = lora_m.serialize_adapters();
                match std::fs::write(&lora_path, &lora_data) {
                    Ok(()) => info!(event = "lora_saved", bytes = lora_data.len()),
                    Err(e) => warn!(event = "lora_save_failed", error = %e),
                }
            }
            // Save final optimizer state
            let opt_path = format!("{}.opt.bin", output_path);
            let opt_data = optimizer.serialize_state();
            match std::fs::write(&opt_path, &opt_data) {
                Ok(()) => info!(event = "optimizer_saved", bytes = opt_data.len()),
                Err(e) => warn!(event = "optimizer_save_failed", error = %e),
            }
            // Save final training metadata
            let meta_path = format!("{}.meta.json", output_path);
            let meta = serde_json::json!({"global_step": global_step});
            match std::fs::write(&meta_path, meta.to_string()) {
                Ok(()) => {}
                Err(e) => warn!(event = "meta_save_failed", error = %e),
            }
        }
        Err(e) => warn!(event = "model_save_failed", error = %e, "Failed to save model"),
    }

    // Save loss curve as CSV
    let csv_path = format!("{}.loss_curve.csv", output_path);
    let mut csv = String::from("step,kl_loss,learning_rate\n");
    for r in &results {
        csv.push_str(&format!("{},{},{}\n", r.step, r.kl_loss, r.learning_rate));
    }
    std::fs::write(&csv_path, &csv)?;
    info!(
        event = "loss_curve_saved",
        "Loss curve saved → {}", csv_path
    );

    info!("");
    info!(event = "distillation_complete", "Distillation complete!");

    Ok(())
}

/// Run the OpenAI-compatible API server.
async fn cmd_serve(
    model_path: Option<String>,
    config_name: String,
    model_format: String,
    tokenizer_path: Option<String>,
    host: String,
    port: u16,
    model_name: String,
    armor: bool,
    cognitive: bool,
    concepts_path: Option<String>,
    speculative: Option<ferrisres::inference::speculative::SpeculativeConfig>,
) -> anyhow::Result<()> {
    info!(event = "ferrisres_serve", "=== FerrisRes API Server ===");
    info!(event = "server_config", host = %host, port = port, model = %model_name, "Starting server");

    // Load real model if provided
    let loaded_model = if let Some(ref path) = model_path {
        let gemma_config = resolve_model_config(&config_name)?;
        let model_path = std::path::Path::new(path);

        let model = match model_format.as_str() {
            "gguf" => {
                info!(event = "loading_gguf", path = %model_path.display(), "Loading GGUF model");
                gemma_mapper::load_gemma4_model_gguf(model_path, gemma_config)
                    .map_err(|e| anyhow::anyhow!("GGUF load failed: {}", e))?
            }
            "safetensors" => {
                info!(event = "loading_safetensors", path = %model_path.display(), "Loading safetensors model");
                let mmaped = ferrisres::model::safetensors::MmapedSafetensors::open(model_path)
                    .map_err(|e| anyhow::anyhow!("mmap failed: {:?}", e))?;
                gemma_mapper::MappedGemma4Model::from_mmap(gemma_config, &mmaped)
                    .map_err(|e| anyhow::anyhow!("safetensors load failed: {}", e))?
            }
            other => anyhow::bail!(
                "Unknown model format: '{}'. Use 'gguf' or 'safetensors'.",
                other
            ),
        };
        info!(
            event = "model_loaded",
            "Model loaded: {} layers",
            model.layers.len()
        );
        Some(Gemma4Teacher::new(model))
    } else {
        info!(
            event = "no_model",
            "No --model-path provided, server will return placeholder responses"
        );
        None
    };

    // Build tokenizer
    let tokenizer: Arc<dyn Send + Sync + Fn(&str) -> Vec<u32>> =
        if let Some(ref tok_path) = tokenizer_path {
            match ferrisres::model::tokenizer::HfTokenizer::from_tokenizer_json(
                std::path::Path::new(tok_path),
            ) {
                Ok(hf_tok) => {
                    info!(
                        event = "tokenizer_loaded",
                        "Loaded HfTokenizer from {}", tok_path
                    );
                    Arc::new(move |text: &str| hf_tok.encode(text))
                }
                Err(e) => {
                    warn!(
                        event = "tokenizer_fallback",
                        "Failed to load tokenizer: {}, using SimpleTokenizer", e
                    );
                    let tok = SimpleTokenizer::new();
                    Arc::new(move |text: &str| tok.encode(text))
                }
            }
        } else {
            let tok = SimpleTokenizer::new();
            Arc::new(move |text: &str| tok.encode(text))
        };

    // Build cognitive pipeline if requested
    let _cognitive_pipeline = if cognitive {
        use ferrisres::inference::cognitive_pipeline::{
            CognitivePipeline, CognitivePipelineConfig,
        };
        let cp_config = CognitivePipelineConfig {
            concepts_enabled: true,
            concepts_path: concepts_path.clone().map(std::path::PathBuf::from),
            concepts_embedding_dim: 64,
            concepts_max: 10000,
            mirror_test_enabled: true,
            episodic_memory_enabled: true,
            episodic_memory_path: concepts_path.as_ref().map(|p| {
                let mut pb = std::path::PathBuf::from(p);
                pb.set_extension("episodes.json");
                pb
            }),
            intrinsic_motivation_enabled: true,
            proactive_controller_enabled: true,
            tool_usage_tracking_enabled: true,
            ..Default::default()
        };
        info!(
            event = "cognitive_pipeline_enabled",
            "Cognitive pipeline enabled for server"
        );
        Some(CognitivePipeline::new(cp_config))
    } else {
        None
    };

    // Create the API handler
    let handler = Box::new(FerrisResApiHandler {
        model_name: model_name.clone(),
        tokenizer,
        loaded_model,
        _armor: armor,
        speculative,
    });

    let server_config = ferrisres::server::ApiServerConfig {
        host: host.clone(),
        port,
        model_name,
    };

    let server = ferrisres::server::ApiServer::new(server_config, handler);
    info!(
        event = "server_starting",
        "FerrisRes API server starting on {}:{}", host, port
    );
    println!("FerrisRes API server starting on {}:{}", host, port);
    println!("Endpoints:");
    println!("  GET  /health              - Health check");
    println!("  GET  /v1/models            - List models");
    println!("  POST /v1/chat/completions  - Chat completions");
    println!("  POST /v1/completions       - Text completions");

    server.serve()?;
    Ok(())
}

/// API handler that wires the model to the server routes.
struct FerrisResApiHandler {
    model_name: String,
    tokenizer: Arc<dyn Send + Sync + Fn(&str) -> Vec<u32>>,
    loaded_model: Option<Gemma4Teacher>,
    _armor: bool,
    speculative: Option<ferrisres::inference::speculative::SpeculativeConfig>,
}

impl ferrisres::server::ApiHandler for FerrisResApiHandler {
    fn chat_completion(
        &mut self,
        req: &ferrisres::server::ChatCompletionRequest,
    ) -> ferrisres::server::ChatCompletionResponse {
        use ferrisres::server::*;

        // Concatenate messages into a single prompt
        let prompt: String = req
            .messages
            .iter()
            .map(|m| format!("{}: {}", m.role, m.content))
            .collect::<Vec<_>>()
            .join("\n");

        let tokens = (self.tokenizer)(&prompt);

        if let Some(ref model) = self.loaded_model {
            // Real CPU inference
            let gen_tokens = if self.speculative.is_some() {
                generate_cpu(model, &tokens, 256, 0.0, None, self.speculative.as_ref())
                    .unwrap_or_else(|e| {
                        tracing::error!(event = "speculative_generation_refused", error = %e, "{e}");
                        Vec::new()
                    })
            } else {
                generate_cpu(model, &tokens, 256, 0.7, None, None).unwrap_or_default()
            };
            let simple_tok = SimpleTokenizer::new();
            let generated_text = simple_tok.decode(&gen_tokens);

            ChatCompletionResponse {
                id: format!("chatcmpl-{}", chrono_hash(&prompt)),
                object: "chat.completion".into(),
                created: std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_secs())
                    .unwrap_or(0),
                model: self.model_name.clone(),
                choices: vec![Choice {
                    index: 0,
                    message: ChatMessage::assistant(&generated_text),
                    finish_reason: "stop".into(),
                }],
                usage: Usage {
                    prompt_tokens: tokens.len(),
                    completion_tokens: gen_tokens.len(),
                    total_tokens: tokens.len() + gen_tokens.len(),
                },
            }
        } else {
            // Placeholder response
            ChatCompletionResponse {
                id: format!("chatcmpl-{}", chrono_hash(&prompt)),
                object: "chat.completion".into(),
                created: std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_secs())
                    .unwrap_or(0),
                model: self.model_name.clone(),
                choices: vec![Choice {
                    index: 0,
                    message: ChatMessage::assistant(
                        &format!("[FerrisRes] No model loaded. Received {} tokens from {} message(s). Provide --model-path to enable generation.",
                            tokens.len(), req.messages.len())
                    ),
                    finish_reason: "stop".into(),
                }],
                usage: Usage {
                    prompt_tokens: tokens.len(),
                    completion_tokens: 0,
                    total_tokens: tokens.len(),
                },
            }
        }
    }

    fn completion(
        &mut self,
        req: &ferrisres::server::CompletionRequest,
    ) -> ferrisres::server::ChatCompletionResponse {
        use ferrisres::server::*;

        let tokens = (self.tokenizer)(&req.prompt);

        if let Some(ref model) = self.loaded_model {
            // Real CPU inference
            let gen_tokens = if self.speculative.is_some() {
                generate_cpu(
                    model,
                    &tokens,
                    req.max_tokens,
                    0.0,
                    None,
                    self.speculative.as_ref(),
                )
                .unwrap_or_else(|e| {
                    tracing::error!(event = "speculative_generation_refused", error = %e, "{e}");
                    Vec::new()
                })
            } else {
                generate_cpu(model, &tokens, req.max_tokens, 0.7, None, None).unwrap_or_default()
            };
            let simple_tok = SimpleTokenizer::new();
            let generated_text = simple_tok.decode(&gen_tokens);

            ChatCompletionResponse {
                id: format!("cmpl-{}", chrono_hash(&req.prompt)),
                object: "text_completion".into(),
                created: std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_secs())
                    .unwrap_or(0),
                model: self.model_name.clone(),
                choices: vec![Choice {
                    index: 0,
                    message: ChatMessage::assistant(&generated_text),
                    finish_reason: "stop".into(),
                }],
                usage: Usage {
                    prompt_tokens: tokens.len(),
                    completion_tokens: gen_tokens.len(),
                    total_tokens: tokens.len() + gen_tokens.len(),
                },
            }
        } else {
            // Placeholder response
            ChatCompletionResponse {
                id: format!("cmpl-{}", chrono_hash(&req.prompt)),
                object: "text_completion".into(),
                created: std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_secs())
                    .unwrap_or(0),
                model: self.model_name.clone(),
                choices: vec![Choice {
                    index: 0,
                    message: ChatMessage::assistant(
                        &format!("[FerrisRes] No model loaded. Received {} tokens. Provide --model-path to enable generation.", tokens.len())
                    ),
                    finish_reason: "stop".into(),
                }],
                usage: Usage {
                    prompt_tokens: tokens.len(),
                    completion_tokens: 0,
                    total_tokens: tokens.len(),
                },
            }
        }
    }

    fn list_models(&self) -> Vec<ferrisres::server::ModelInfo> {
        vec![ferrisres::server::ModelInfo {
            id: self.model_name.clone(),
            object: "model".into(),
            owned_by: "ferrisres".into(),
        }]
    }
}

/// Autoregressive generation on CPU using a loaded MappedGemma4Model.
///
/// Runs the model's `forward()` in a loop, sampling one token at a time.
/// Returns the generated token IDs (excluding the prompt tokens).
fn generate_cpu(
    model: &Gemma4Teacher,
    prompt_tokens: &[u32],
    max_new_tokens: usize,
    temperature: f32,
    eos_token_id: Option<u32>,
    speculative: Option<&ferrisres::inference::speculative::SpeculativeConfig>,
) -> anyhow::Result<Vec<u32>> {
    if let Some(spec) = speculative {
        if temperature >= 1e-6 {
            anyhow::bail!(
                "spec_sampling_unsupported: speculative decoding is greedy-only; temperature must be 0 (got {temperature})"
            );
        }
        let vs = model.model().config.vocab_size;
        let teacher = model;
        return generate_speculative_full_forward(
            prompt_tokens,
            max_new_tokens,
            eos_token_id,
            vs,
            Some(spec),
            |ids| teacher.forward(ids),
        );
    }
    let mut all_tokens: Vec<u32> = prompt_tokens.to_vec();
    let prompt_len = prompt_tokens.len();
    let vs = model.model().config.vocab_size;

    for step in 0..max_new_tokens {
        // Run full forward pass on all tokens so far
        let logits = model.forward(&all_tokens);

        // Take logits for the last token position
        let last_offset = (all_tokens.len() - 1) * vs;
        let last_logits = &logits[last_offset..last_offset + vs];

        // Diagnostic: dump top-5 logits on first 3 steps
        if step <= 2 {
            let mut indexed: Vec<(usize, f32)> = last_logits
                .iter()
                .enumerate()
                .map(|(i, &v)| (i, v))
                .collect();
            indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
            info!(event = "logits_diagnostic", step = step, "Top-5 logits:");
            for (rank, (id, val)) in indexed.iter().take(5).enumerate() {
                info!(
                    event = "logit",
                    step = step,
                    rank = rank,
                    token_id = id,
                    value = val
                );
            }
            info!(
                event = "logits_range",
                step = step,
                min = indexed.last().unwrap().1,
                max = indexed[0].1,
                "Logit range"
            );
        }

        // Temperature scaling + sampling
        let next_token = if temperature < 1e-6 {
            // Greedy: argmax
            last_logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(i, _)| i as u32)
                .unwrap_or(0)
        } else {
            // Temperature-scaled sampling
            let scaled: Vec<f32> = last_logits.iter().map(|&l| l / temperature).collect();
            // Softmax
            let max_val = scaled.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = scaled.iter().map(|&s| (s - max_val).exp()).collect();
            let sum: f32 = exps.iter().sum();
            let probs: Vec<f32> = exps.iter().map(|&e| e / sum).collect();

            // Weighted random sample
            let r: f32 = rand_in_range(0.0, 1.0);
            let mut cumsum = 0.0f32;
            let mut chosen = 0u32;
            for (i, &p) in probs.iter().enumerate() {
                cumsum += p;
                if cumsum >= r {
                    chosen = i as u32;
                    break;
                }
            }
            chosen
        };

        // Check EOS
        if let Some(eos) = eos_token_id {
            if next_token == eos {
                info!(event = "cpu_gen_eos", step = step, "Hit EOS token");
                break;
            }
        }

        all_tokens.push(next_token);

        // Log the chosen token
        if step <= 5 || step % 10 == 0 {
            info!(
                event = "chosen_token",
                step = step,
                token_id = next_token,
                total = all_tokens.len()
            );
        }

        if step % 10 == 0 {
            info!(
                event = "cpu_gen_progress",
                step = step,
                tokens = all_tokens.len(),
                "Generating..."
            );
        }
    }

    info!(
        event = "cpu_gen_done",
        prompt_len = prompt_len,
        generated = all_tokens.len() - prompt_len,
        "Generation complete"
    );
    Ok(all_tokens[prompt_len..].to_vec())
}

/// Greedy speculative generation over a full-sequence forward function.
///
/// Verification runs the target forward once over `all_tokens + draft`, so the
/// draft block is checked in a single full-sequence pass (the prefix is
/// recomputed on each round; there is no KV cache on this path). Rejected
/// draft suffixes are simply never appended to `all_tokens`.
fn generate_speculative_full_forward<F>(
    prompt_tokens: &[u32],
    max_new_tokens: usize,
    eos_token_id: Option<u32>,
    vocab_size: usize,
    speculative: Option<&ferrisres::inference::speculative::SpeculativeConfig>,
    forward: F,
) -> anyhow::Result<Vec<u32>>
where
    F: Fn(&[u32]) -> Vec<f32>,
{
    use ferrisres::inference::logit_processors::argmax_token;
    use ferrisres::inference::speculative::{
        validate_greedy_compat, verify_greedy_drafts, SpeculativeDecoder,
    };
    if prompt_tokens.is_empty() || max_new_tokens == 0 {
        return Ok(Vec::new());
    }
    let spec_cfg = speculative.ok_or_else(|| {
        anyhow::anyhow!("spec_invalid_params: generate_speculative_full_forward needs a config")
    })?;
    validate_greedy_compat(&ferrisres::inference::LogitProcessorConfig::greedy())
        .map_err(|e| anyhow::anyhow!("{}", e))?;
    let mut decoder = SpeculativeDecoder::new(spec_cfg.clone())
        .map_err(|e| anyhow::anyhow!("{}", e))?;
    decoder.reset_for_prompt(prompt_tokens);
    let mut all_tokens = prompt_tokens.to_vec();
    let mut output = Vec::new();
    while output.len() < max_new_tokens {
        let draft = decoder.propose_draft();
        if draft.is_empty() {
            let logits = forward(&all_tokens);
            let start = (all_tokens.len() - 1) * vocab_size;
            let base = &logits[start..start + vocab_size];
            let token = argmax_token(base) as u32;
            output.push(token);
            all_tokens.push(token);
            decoder.record_output_tokens(&[token]);
            if eos_token_id == Some(token) || output.len() >= max_new_tokens {
                break;
            }
            continue;
        }
        let mut verify_tokens = all_tokens.clone();
        verify_tokens.extend_from_slice(&draft);
        let logits = forward(&verify_tokens);
        let prefix = all_tokens.len();
        let base_start = (prefix - 1) * vocab_size;
        let base_logits = logits[base_start..base_start + vocab_size].to_vec();
        let mut logits_after = Vec::with_capacity(draft.len());
        for i in 0..draft.len() {
            let start = (prefix + i) * vocab_size;
            logits_after.push(logits[start..start + vocab_size].to_vec());
        }
        let result = verify_greedy_drafts(&base_logits, &draft, &logits_after);
        decoder.record_verify(&result);
        let mut stopped = false;
        for &token in &result.tokens {
            output.push(token);
            all_tokens.push(token);
            if eos_token_id == Some(token) || output.len() >= max_new_tokens {
                stopped = true;
                break;
            }
        }
        decoder.record_output_tokens(&result.tokens);
        if stopped {
            break;
        }
    }
    decoder.publish_stats();
    Ok(output)
}

/// Resolve the effective looped depth for `infer`.
///
/// The default is the checkpoint's trained `visits`, so a saved model decodes
/// as it was trained. An explicit flag wins, but a mismatch is logged (never
/// silent). `0` is a named error.
fn resolve_visits(requested: Option<usize>, checkpoint_visits: usize) -> anyhow::Result<usize> {
    match requested {
        Some(0) => anyhow::bail!("--visits must be > 0 (got 0)"),
        Some(v) => {
            if v != checkpoint_visits {
                warn!(
                    event = "visits_override",
                    checkpoint_visits,
                    requested_visits = v,
                    "--visits differs from the checkpoint's trained visits; decoding with the flag"
                );
            }
            Ok(v)
        }
        None => {
            info!(
                event = "visits_from_checkpoint",
                visits = checkpoint_visits,
                "Decoding with the checkpoint's trained visits"
            );
            Ok(checkpoint_visits)
        }
    }
}

/// Decode a trained-shape model with `CpuTokenGenerator`.
///
/// This is the CPU generator that runs the block stack `visits` times per
/// token, matching `src/training/f32_trainer.rs`. The dense wgpu
/// `TokenGenerator` cannot express a looped, ternary, tied-head model.
fn generate_cpu_generator(
    model: ferrisres::model::cpu_block_attn_res::CpuBlockAttnResModel,
    prompt_tokens: &[u32],
    max_new_tokens: usize,
    temperature: f32,
    visits: usize,
    speculative: Option<ferrisres::inference::speculative::SpeculativeConfig>,
    mut prefix_session: Option<&mut ferrisres::inference::prefix_cache_wiring::PrefixSession>,
) -> anyhow::Result<Vec<u32>> {
    use ferrisres::inference::{CpuGenerateConfig, CpuTokenGenerator};

    let checkpoint_visits = model.visits.max(1);
    let max_kv_len = prompt_tokens.len() + max_new_tokens + 8;
    let mut generator = CpuTokenGenerator::new(model, max_kv_len);
    let config = CpuGenerateConfig {
        temperature,
        max_tokens: max_new_tokens,
        max_kv_len,
        visits,
        speculative,
        ..Default::default()
    };
    info!(
        event = "cpu_generator_start",
        prompt_len = prompt_tokens.len(),
        max_new_tokens,
        visits,
        "Starting CpuTokenGenerator decode"
    );
    let tokens = if let Some(session) = prefix_session.as_deref_mut() {
        if visits != checkpoint_visits {
            warn!(
                event = "prefix_cache_unsupported",
                visits,
                checkpoint_visits,
                "Prefix cache skipped for a --visits override: the cached snapshot covers the checkpoint's trained visits"
            );
            generator
                .generate(prompt_tokens, &config)
                .map_err(|e| anyhow::anyhow!("CPU generator decode failed: {}", e))?
        } else {
            let (tokens, covered_len, prefilled_tokens) = generator
                .generate_with_prefix_session(prompt_tokens, &config, session)
                .map_err(|e| anyhow::anyhow!("CPU generator decode failed: {}", e))?;
            let stats = session.stats();
            info!(
                event = "prefix_cache",
                hit = covered_len > 0,
                covered_tokens = covered_len,
                prefilled_tokens,
                prompt_tokens = prompt_tokens.len(),
                hits = stats.hits,
                disk_hits = stats.disk_hits,
                misses = stats.misses,
                evictions = stats.evictions,
                bytes = stats.bytes,
                "Prefix KV cache {}: {} of {} prompt tokens prefilled",
                if covered_len > 0 { "hit" } else { "miss" },
                prefilled_tokens,
                prompt_tokens.len(),
            );
            tokens
        }
    } else {
        generator
            .generate(prompt_tokens, &config)
            .map_err(|e| anyhow::anyhow!("CPU generator decode failed: {}", e))?
    };
    info!(
        event = "cpu_generator_complete",
        generated_tokens = tokens.len(),
        visits,
        "CpuTokenGenerator decode complete"
    );
    Ok(tokens)
}

/// Simple random float in [lo, hi).
/// Autoregressive generation using FerrisRes student model (ternary base).
///
/// This is the inference path for the Block AttnRes + MoE student model.
/// All base weights are ternary {-1, 0, +1} with absmean scaling.
/// Memory footprint: ~2.1 GB for 2-expert MoE vs ~17 GB for FP32.
fn generate_student(
    model: &ferrisres::model::cpu_block_attn_res::CpuBlockAttnResModel,
    prompt_tokens: &[u32],
    max_new_tokens: usize,
    temperature: f32,
    eos_token_id: Option<u32>,
    gpu: Option<&ferrisres::model::gpu_forward::GpuMatmulAccelerator>,
    _dispatch: Option<&ferrisres::device::DispatchPlan>,
    mut prefix_session: Option<&mut ferrisres::inference::prefix_cache_wiring::PrefixSession>,
) -> Vec<u32> {
    let mut all_tokens: Vec<u32> = prompt_tokens.to_vec();
    let vs = model.vocab_size;
    let hd = model.hidden_dim;

    // Collect per-layer KV dims
    let kv_dims: Vec<usize> = model
        .layers
        .iter()
        .map(|l| l.num_kv_heads * l.head_dim)
        .collect();
    let layers_per_block = model.block_config.layers_per_block;
    let ple_dim = model.hidden_size_per_layer_input;

    // The GPU decode kernels run one visit of the stored stack and read a
    // stored lm_head. A looped or tied export needs per-visit KV slots and a
    // head derived from the embedding, both of which the CPU decode path has.
    // Say so instead of decoding a different function.
    let gpu = if model.visits > 1 || model.lm_head.is_empty() {
        if gpu.is_some() {
            info!(
                event = "looped_decode_on_cpu",
                visits = model.visits,
                tied = model.lm_head.is_empty(),
                "GPU decode cannot express this exported model; decoding on CPU"
            );
        }
        None
    } else {
        gpu
    };

    info!(
        event = "student_gen_start",
        prompt_len = prompt_tokens.len(),
        max_new_tokens,
        "Starting student model generation (KV-cached)"
    );

    // === Prefill phase: process the prompt suffix (CPU, populates KV cache) ===
    let t0 = std::time::Instant::now();
    let (mut cache, last_logits): (
        ferrisres::inference::student_kv_cache::ModelKVCache,
        Vec<f32>,
    ) = if let Some(session) = prefix_session.as_deref_mut() {
        let out = session.prefill(model, prompt_tokens);
        let stats = session.stats();
        info!(
            event = "prefix_cache",
            hit = out.covered_len > 0,
            covered_tokens = out.covered_len,
            prefilled_tokens = out.prefilled_tokens,
            prompt_tokens = prompt_tokens.len(),
            hits = stats.hits,
            disk_hits = stats.disk_hits,
            misses = stats.misses,
            evictions = stats.evictions,
            bytes = stats.bytes,
            "Prefix KV cache {}: {} of {} prompt tokens prefilled",
            if out.covered_len > 0 { "hit" } else { "miss" },
            out.prefilled_tokens,
            prompt_tokens.len(),
        );
        (out.cache, out.logits)
    } else {
        let mut cache = ferrisres::inference::student_kv_cache::ModelKVCache::new(
            model.layers.len(),
            hd,
            &kv_dims,
            layers_per_block,
            ple_dim,
        );
        let logits = model.forward_prefill(prompt_tokens, &mut cache);
        let last = logits[(prompt_tokens.len() - 1) * vs..prompt_tokens.len() * vs].to_vec();
        (cache, last)
    };
    let prefill_ms = t0.elapsed().as_millis();
    info!(
        event = "student_prefill",
        prompt_len = prompt_tokens.len(),
        prefill_ms,
        cache_mb = cache.total_memory_bytes() / (1024 * 1024),
        gpu = gpu.is_some(),
        "Prefill complete"
    );

    // Take logits for last position
    let last_logits = last_logits.as_slice();

    // Sample first token from prefill
    let first_token = sample_token(last_logits, temperature);
    all_tokens.push(first_token);

    // Pre-build GPU weight cache and upload to VRAM
    let weight_cache =
        gpu.map(|_| ferrisres::model::cpu_block_attn_res::GpuWeightCache::build(model));
    let vram_cache = match (&weight_cache, gpu) {
        (Some(wc), Some(gpu_ref)) => {
            match ferrisres::model::cpu_block_attn_res::GpuVramCache::upload(wc, gpu_ref) {
                Ok(vram) => {
                    info!(
                        event = "gpu_vram_uploaded",
                        layers = vram.layers.len(),
                        vram_mb = vram.total_vram_bytes / (1024 * 1024),
                        "GPU VRAM weight cache uploaded"
                    );
                    Some(vram)
                }
                Err(e) => {
                    info!(event = "gpu_vram_failed", error = %e, "VRAM upload failed, using per-step upload");
                    None
                }
            }
        }
        _ => None,
    };
    if gpu.is_some() {
        let cache_mb = weight_cache
            .as_ref()
            .map(|c| {
                c.layers
                    .iter()
                    .map(|l| {
                        l.q_packed.len() * 4
                            + l.q_scales.len() * 4
                            + l.k_packed.len() * 4
                            + l.k_scales.len() * 4
                            + l.v_packed.len() * 4
                            + l.v_scales.len() * 4
                            + l.o_packed.len() * 4
                            + l.o_scales.len() * 4
                    })
                    .sum::<usize>()
            })
            .unwrap_or(0)
            / (1024 * 1024);
        info!(
            event = "gpu_weight_cache",
            layers = model.layers.len(),
            cache_mb,
            vram = vram_cache.is_some(),
            "GPU weight cache built"
        );
    }

    // === Decode phase: one token at a time using KV cache ===
    for step in 1..max_new_tokens {
        let t0 = std::time::Instant::now();

        let logits = if let (Some(gpu_ref), Some(vram)) = (gpu, vram_cache.as_ref()) {
            model.forward_decode_gpu_vram(
                all_tokens[all_tokens.len() - 1],
                &mut cache,
                gpu_ref,
                vram,
            )
        } else if let (Some(gpu_ref), Some(wc)) = (gpu, weight_cache.as_ref()) {
            model.forward_decode_gpu_cached(
                all_tokens[all_tokens.len() - 1],
                &mut cache,
                gpu_ref,
                wc,
            )
        } else if gpu.is_some() {
            model.forward_decode_gpu(all_tokens[all_tokens.len() - 1], &mut cache, gpu.unwrap())
        } else {
            model.forward_decode(all_tokens[all_tokens.len() - 1], &mut cache)
        };
        let forward_ms = t0.elapsed().as_millis();

        let last_logits = &logits; // decode returns only last token's logits

        if step <= 3 {
            let mut indexed: Vec<(usize, f32)> = last_logits
                .iter()
                .enumerate()
                .map(|(i, &v)| (i, v))
                .collect();
            indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
            info!(event = "student_logits", step, "Top-5 logits:");
            for (rank, (id, val)) in indexed.iter().take(5).enumerate() {
                info!(
                    event = "student_logit",
                    step,
                    rank,
                    token_id = id,
                    value = val
                );
            }
        }

        let next_token = sample_token(last_logits, temperature);

        if step % 10 == 0 || step == max_new_tokens - 1 {
            info!(
                event = "student_gen_step",
                step,
                tokens_so_far = all_tokens.len(),
                forward_ms,
                next_token,
                "Generation progress"
            );
        }

        all_tokens.push(next_token);

        if let Some(eos) = eos_token_id {
            if next_token == eos {
                info!(event = "student_gen_eos", step, "Hit EOS token");
                break;
            }
        }
    }

    all_tokens[prompt_tokens.len()..].to_vec()
}

/// Sample a token from logits with temperature.
fn sample_token(logits: &[f32], temperature: f32) -> u32 {
    if temperature < 1e-6 {
        logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i as u32)
            .unwrap_or(0)
    } else {
        let scaled: Vec<f32> = logits.iter().map(|&l| l / temperature).collect();
        let max_val = scaled.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = scaled.iter().map(|&s| (s - max_val).exp()).collect();
        let sum: f32 = exps.iter().sum();
        let probs: Vec<f32> = exps.iter().map(|&e| e / sum).collect();

        let r: f32 = rand_in_range(0.0, 1.0);
        let mut cumsum = 0.0f32;
        let mut chosen = 0u32;
        for (i, &p) in probs.iter().enumerate() {
            cumsum += p;
            if cumsum >= r {
                chosen = i as u32;
                break;
            }
        }
        chosen
    }
}

fn rand_in_range(lo: f32, hi: f32) -> f32 {
    use std::time::SystemTime;
    let ns = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let state = ns
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let x = ((state >> 33) as u32) as f32 / u32::MAX as f32;
    lo + x * (hi - lo)
}

/// Simple hash for generating unique IDs.
fn chrono_hash(s: &str) -> String {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};
    let mut hasher = DefaultHasher::new();
    s.hash(&mut hasher);
    format!("{:x}", hasher.finish())
}

async fn cmd_evaluate(
    model_path: Option<String>,
    config_name: String,
    text: Option<String>,
    checkpoint: Option<String>,
    tokenizer: Option<String>,
    data: Option<String>,
    data_format: DataFormat,
    chat_template: ChatTemplate,
    seq_len: usize,
    stride: Option<usize>,
    device: String,
    json: bool,
) -> anyhow::Result<()> {
    let heldout = checkpoint.is_some() || data.is_some() || tokenizer.is_some() || text.is_none();
    if heldout {
        let checkpoint = checkpoint.or(model_path).ok_or_else(|| {
            anyhow::anyhow!(
                "eval_checkpoint_required: pass --checkpoint <prefix|.safetensors> (or --model-path)"
            )
        })?;
        let tokenizer = tokenizer.ok_or_else(|| {
            anyhow::anyhow!("eval_tokenizer_required: pass --tokenizer <tokenizer.json>")
        })?;
        let data = data.ok_or_else(|| {
            anyhow::anyhow!("eval_data_required: pass --data <held-out text|jsonl|tokens file>")
        })?;
        let mut options = ferrisres::eval::EvalOptions::new(&checkpoint, &tokenizer, &data);
        options.data_format = data_format;
        options.chat_template = chat_template;
        options.seq_len = seq_len;
        options.stride = stride;
        options.device = device;
        let report = ferrisres::eval::evaluate_heldout(&options)?;
        if json {
            println!("{}", serde_json::to_string_pretty(&report)?);
        } else {
            println!("checkpoint      {}", report.checkpoint);
            println!("tokenizer       {}", report.tokenizer);
            println!("tokenizer_sha   {}", report.tokenizer_sha256);
            println!("vocab_size      {}", report.tokenizer_vocab_size);
            println!("data            {}", report.data);
            println!("data_format     {}", report.data_format);
            println!("chat_template   {}", report.chat_template);
            println!("device          {}", report.device);
            println!("seq_len         {}", report.seq_len);
            println!("stride          {}", report.stride);
            println!("tokens_total    {}", report.tokens_total);
            println!("tokens_scored   {}", report.tokens_scored);
            println!("chunks          {}", report.chunks);
            println!("mean_nll        {:.6}", report.mean_nll);
            println!("perplexity      {:.6}", report.perplexity);
            println!("elapsed_ms      {:.3}", report.elapsed_ms);
            println!("tokens/sec      {:.2}", report.tokens_per_sec);
            let f = &report.ablation_flags;
            println!(
                "ablation_flags  use_packed_moe_experts={} moe_skip_expert={} moe_skip_bias={} use_eda_router={} eda_router_hidden={} eda_router_state_dim={} router_states_scale={}",
                f.use_packed_moe_experts,
                f.moe_skip_expert,
                f.moe_skip_bias,
                f.use_eda_router,
                f.eda_router_hidden,
                f.eda_router_state_dim,
                f.router_states_scale
            );
            println!(
                "effective_flags packed_moe_experts={} moe_skip_expert={} eda_router={} visits={} kv_sharing={}",
                f.effective_packed_moe_experts,
                f.effective_moe_skip_expert,
                f.effective_eda_router,
                f.visits,
                f.kv_sharing
            );
            if report.active_flags.is_empty() {
                println!("active_flags    none");
            } else {
                println!("active_flags    {}", report.active_flags.join(","));
            }
        }
        return Ok(());
    }

    // Legacy Gemma teacher/student perplexity on inline text.
    cmd_evaluate_legacy_gemma(
        model_path.expect("legacy path requires --model-path"),
        config_name,
        text.expect("legacy path requires --text"),
    )
    .await
}

async fn cmd_evaluate_legacy_gemma(
    model_path: String,
    config_name: String,
    text: String,
) -> anyhow::Result<()> {
    info!(
        event = "ferrisres_evaluation",
        "=== FerrisRes Evaluation ==="
    );

    let config = match config_name.as_str() {
        "e2b" => Gemma4Config::gemma4_e2b(),
        "e4b" => Gemma4Config::gemma4_e4b(),
        "27b-mm" => Gemma4Config::gemma4_27b_mm(),
        "26b-a4b" => Gemma4Config::gemma4_26b_a4b(),
        "31b" => Gemma4Config::gemma4_31b(),
        _ => anyhow::bail!("Use e2b, e4b, 27b-mm, 26b-a4b, or 31b for evaluation"),
    };

    let path = std::path::Path::new(&model_path);
    let model = load_gemma4_model_mmap(path, config.clone())
        .map_err(|e| anyhow::anyhow!("Failed to load model: {}", e))?;

    let teacher = Gemma4Teacher::new(model);

    // Tokenize
    let token_ids: Vec<u32> = text.bytes().map(|b| b as u32).collect();
    info!(
        event = "evaluating_on_byte_level_tokens",
        "Evaluating on {} byte-level tokens",
        token_ids.len()
    );

    let logits = teacher.forward(&token_ids);
    let vs = config.vocab_size;
    let seq = token_ids.len();

    // Compute perplexity: exp(average NLL)
    let mut total_nll = 0.0f64;
    let mut count = 0usize;
    for t in 0..seq.saturating_sub(1) {
        let target = token_ids[t + 1] as usize;
        if target < vs {
            // Softmax to get probabilities
            let offset = t * vs;
            let mut max_logit = f32::NEG_INFINITY;
            for v in 0..vs {
                let l = logits.get(offset + v).copied().unwrap_or(0.0);
                if l > max_logit {
                    max_logit = l;
                }
            }
            let mut sum_exp = 0.0f32;
            let mut probs = vec![0.0f32; vs];
            for v in 0..vs {
                probs[v] = (logits.get(offset + v).copied().unwrap_or(0.0) - max_logit).exp();
                sum_exp += probs[v];
            }
            let target_prob = probs.get(target).copied().unwrap_or(0.0) / sum_exp;
            if target_prob > 1e-10 {
                total_nll -= (target_prob as f64).ln();
                count += 1;
            }
        }
    }

    let avg_nll = if count > 0 {
        total_nll / count as f64
    } else {
        f64::INFINITY
    };
    let perplexity = avg_nll.exp();

    info!(event = "tokens_evaluated", "Tokens evaluated: {}", count);
    info!(event = "average_nll", "Average NLL: {:.4}", avg_nll);
    info!(event = "perplexity", "Perplexity: {:.2}", perplexity);

    Ok(())
}
