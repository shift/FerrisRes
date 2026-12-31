use clap::{Parser, Subcommand, ValueEnum};
use ferrisres::compute::{ElementWiseOp, GpuBuffer, MatMulOp, RmsNormOp, SoftmaxOp};
use ferrisres::eval_results::{self, EvalDataset, EvalResult, EvalSource};
use ferrisres::inference::{CachedKv, EngineConfig, EnginePreset, KvCacheKind, KvCacheStatus};
use ferrisres::model::gguf::load_gguf;
use ferrisres::model::model_mapper::{
    self, load_gguf_model, load_mmap_model, DistillationCheckpoint, ModelConfig, ModelTeacher,
    TeacherSpec,
};
use ferrisres::model::tokenizer::HfTokenizer;
use ferrisres::tokenizer::train::PreTokenizerKind;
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

    /// Inspect a GGUF file: header facts, metadata and tensors by layer.
    Gguf {
        #[command(subcommand)]
        command: GgufCommand,
    },

    /// List every GPU adapter the backend enumerates.
    ///
    /// The index is the value `WGPU_ADAPTER_INDEX` takes, after sorting by name
    /// and filtering software adapters (unless `FERRISRES_ALLOW_SOFTWARE=1`).
    Devices {
        /// Emit JSON instead of a table.
        #[arg(long)]
        json: bool,
    },

    /// Report what each inference backend can actually run.
    ///
    /// The report lists the GGUF quant types and features (KV cache, prefix
    /// cache, MoE, GPU weight residency, …) per backend so cluster placement can
    /// filter without loading a model.
    Capabilities {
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
        /// Train only this layer range, e.g. `--loop-range 2..6`, `--visits`
        /// times; layers outside the range run once. Omit for whole-stack
        /// looping (the historical behaviour). The scope is stored in the
        /// checkpoint and must match on --resume. See docs/loop-scope-config.md.
        #[arg(long)]
        loop_range: Option<String>,
        /// Per-visit loop schedule (U-Loop style, arXiv 2612.41726): comma
        /// separated `START..END[@VISITS]` segments, e.g.
        /// `--loop-schedule 2..4@3,4..6@2`. Adjacent segments with different
        /// counts give the looped span a contracting/expanding schedule
        /// across visits; a segment without `@VISITS` runs `--visits` times.
        /// Mutually exclusive with --loop-range. See docs/loop-scope-config.md.
        #[arg(long)]
        loop_schedule: Option<String>,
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
        /// Coefficient of the MoE load-balance auxiliary loss
        /// `num_experts * sum_e(f_e * P_e)`, averaged over routing sites.
        /// `0.0` (default) disables it and leaves the historical path
        /// unchanged. GPU host-routing path only; the CPU path refuses it.
        #[arg(long, default_value_t = 0.0)]
        moe_load_balance_weight: f32,
        /// Tie the LM head to the embedding table (one parameter tensor).
        #[arg(long)]
        tie_embeddings: bool,
        /// RiRoPE (arXiv 2611.37952): block size for native block-local
        /// position reindexing during training. The model learns the
        /// reindexed phase geometry it will use at inference; it must be
        /// present from the first step. Stored in the checkpoint and reused
        /// on --resume; a repeated flag must match the stored spec.
        #[arg(long)]
        rirope_block_size: Option<usize>,
        /// Anchor stride for RiRoPE block-local reindexing; tiles blocks
        /// contiguously when unset.
        #[arg(long)]
        rirope_anchor_stride: Option<usize>,
        /// Enable the native MTP module (DMTP, arXiv 2611.37561) with this
        /// auxiliary-loss weight. The head trains alongside the target model
        /// and must be present from the first step; it cannot be added to a
        /// checkpoint that never had it. Stored in the checkpoint and reused
        /// on --resume; a repeated flag must match the stored weight.
        /// F32 precision only.
        #[arg(long)]
        mtp_loss_weight: Option<f32>,
        /// Use the 3:1 hybrid arrangement: three constant-state linear
        /// attention layers, then one full-attention layer, repeating.
        /// All-full attention is the default and is unchanged.
        #[arg(long)]
        hybrid_linear_attention: bool,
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
        /// Packed validation shard, same u16 LE format as `--data-format
        /// tokens`. When set, held-out loss is measured every `--val-every`
        /// steps and written to `<output>.loss_curve.csv`. The file must not
        /// be the training shard, by path or by SHA-256.
        #[arg(long)]
        val_data: Option<String>,
        /// Steps between held-out validation passes. The final step is always
        /// validated when `--val-data` is set.
        #[arg(long, default_value_t = 250)]
        val_every: u64,
        /// Fixed number of validation windows to score per pass. The same
        /// windows are used every time so the curve is comparable.
        #[arg(long, default_value_t = 32)]
        val_windows: usize,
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
        /// Local-SGD rank, set by `ferrisres workers`. Default 0.
        #[arg(long, default_value_t = 0)]
        rank: u32,
        /// Number of training processes. Above 1 requires `--device gpu` and
        /// averages whole f32 weights every `--average-every` steps.
        #[arg(long, default_value_t = 1)]
        world_size: u32,
        /// Shared directory for weight-exchange files. Defaults to a
        /// `FERRISRES_RUN_ID` directory under `/dev/shm`, falling back to a
        /// disk temp directory when it is too small.
        #[arg(long)]
        exchange_dir: Option<String>,
        /// Local optimizer steps between local-SGD weight averages.
        #[arg(long, default_value_t = 25)]
        average_every: u64,
        /// Deadline in seconds for one local-SGD weight-exchange barrier.
        /// The 60 s default is unchanged; raise it when a rank's checkpoint
        /// write can outlast one minute (a campaign checkpoint at step 100
        /// timed out at 60 s and was killed). The 10 s floor stops a typo
        /// from disabling the deadline.
        #[arg(long, default_value_t = 60, value_parser = clap::value_parser!(u64).range(10..))]
        exchange_timeout: u64,
        /// Global L2 norm bound on the gradients before each optimizer step.
        /// `0` (default) disables clipping; the GPU step is unchanged.
        #[arg(long, default_value_t = 0.0)]
        grad_clip: f32,
        /// Store the latent master weights as bf16 in the checkpoint (M1.2).
        #[arg(long)]
        latent_bf16: bool,
        /// Store Adam m/v moments as 8-bit blockwise in the checkpoint (M1.2).
        #[arg(long)]
        adam_int8: bool,
        /// Lower bound of the per-step looped-depth sample. With
        /// `--visit-sample-max`, each optimizer step draws its visit count
        /// uniformly from `min..=max` instead of always applying `--visits`.
        /// GPU path only; both bounds must be given together.
        #[arg(long)]
        visit_sample_min: Option<usize>,
        /// Upper bound of the per-step looped-depth sample (see
        /// `--visit-sample-min`). The checkpoint stores `--visits`, so the
        /// sampled depth never changes the shipped architecture.
        #[arg(long)]
        visit_sample_max: Option<usize>,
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
        /// Export even when the checkpoint's attention spec (RiRoPE) cannot be
        /// honoured by CPU inference. The spec is still written to the config,
        /// but generation will use full-causal absolute-position RoPE and will
        /// not reproduce the trained attention distribution.
        #[arg(long)]
        allow_attention_mismatch: bool,
        /// Output format: `safetensors` (default) or `gguf`.
        #[arg(long, default_value = "safetensors")]
        format: String,
        /// Tensor storage: `f32` (default), `f16`, `q8_0` or `ternary`.
        /// GGUF only; `q4_k_m` is not implemented and is refused by name.
        /// `ternary` writes 2-bit weights (f32 scale per 128-element group)
        /// via `export_checkpoint_ternary`.
        #[arg(long, default_value = "f32")]
        quant: String,
        /// Optional `tokenizer.json` (or its artefact directory) to record
        /// tokenizer name/version/sha256 metadata in a GGUF export.
        #[arg(long)]
        tokenizer: Option<String>,
        /// Activation-aware (AWQ-lite) saliency strength for ternary export,
        /// in [0, 1]. `0` (default) disables it; `> 0` requires
        /// `--calibration-data`.
        #[arg(long, default_value_t = 0.0)]
        awq_alpha: f32,
        /// Packed `u16` token shard used to collect per-channel activation
        /// saliency for `--awq-alpha`.
        #[arg(long)]
        calibration_data: Option<String>,
        /// Whole non-overlapping calibration windows to run (default 8).
        #[arg(long, default_value_t = 8)]
        calibration_windows: usize,
        /// Calibration window length. Defaults to `min(max_seq, 256)`.
        #[arg(long)]
        calibration_seq_len: Option<usize>,
    },

    /// Convert a model into a native FRTRAIN1 checkpoint with looped depth.
    ///
    /// Reads a FerrisRes-native GGUF or a `.safetensors` model, maps it into the
    /// native f32 structure, sets the looped depth to `--visits` and writes an
    /// FRTRAIN1 checkpoint. `train --resume` continues training it and `infer`
    /// runs it; see docs/loop-conversion.md.
    Convert {
        /// Source model: a FerrisRes-native `.gguf` or a `.safetensors` file.
        #[arg(long)]
        input: String,
        /// Output FRTRAIN1 checkpoint. Must not exist.
        #[arg(long)]
        output: String,
        /// Applications of the stored layer stack (looped depth). `1` is a
        /// plain transformer; the weights are shared, never copied.
        #[arg(long, default_value_t = 1)]
        visits: usize,
        /// Loop only this layer range, e.g. `--loop-range 2..6`, and run it
        /// `--visits` times. Layers outside the range run once. Replaces any
        /// loop scope the source model carried. See docs/loop-scope-config.md.
        #[arg(long, value_name = "START..END")]
        loop_range: Option<String>,
        /// Model config preset for HuggingFace-format safetensors input
        /// (ignored for native artefacts, which describe themselves).
        #[arg(long, default_value = "e2b")]
        config: String,
        /// HuggingFace config.json; overrides --config for safetensors input.
        #[arg(long)]
        config_path: Option<String>,
        /// Maximum sequence length recorded in the checkpoint. Defaults to the
        /// source GGUF's context length when it records one, else 2048.
        #[arg(long)]
        max_seq: Option<usize>,
    },

    /// Run inference on a prompt using a Block AttnRes model.
    ///
    /// Use --model-path to load a real model, or omit for a blank skeleton model.
    Infer {
        /// Path to a distilled/GGUF model file to load. Omit to use a blank skeleton model.
        #[arg(long)]
        model_path: Option<String>,
        /// Model config preset: e2b, e4b, 12b, 27b, 27b-mm, 26b-a4b, llama3-8b, llama3-70b, mistral-7b, mixtral-8x7b, phi3-mini, qwen2-7b, qwen3-30b-a3b, qwen4-35b-a3b, qwen2-5-0.5b, qwen2-5-1.5b, qwen2-5-3b, qwen2-5-7b, qwen2-5-14b, qwen2-5-32b, minicpm5-1b, minicpm5-2b, minicpm5-15b-a2.5b, llama3-2-1b, llama3-2-3b, mistral-7b-v03, mistral-nemo-12b, ministral-8b, smollm2-135m, smollm2-360m, smollm2-1.7b, olmo2-1b, olmo2-7b, qwen3-1.7b, qwen3-0.6b, nemochonk.
        /// Required when using --model-path. Ignored for skeleton models.
        #[arg(long, default_value = "e2b")]
        config: String,
        /// Path to model config.json (HuggingFace format). When provided, overrides --config preset
        /// with the actual model config, including per-layer parameters.
        #[arg(long)]
        config_path: Option<String>,
        /// Path to a declarative model definition JSON (FerrisRes schema): maps
        /// this checkpoint's tensor names and dimensions. Alternative to
        /// --config, GGUF only. See docs/model-definition.md.
        #[arg(long, conflicts_with_all = ["config", "config_path"])]
        model_definition: Option<String>,
        /// Model file format: safetensors or gguf. Only used with --model-path.
        #[arg(long, default_value = "safetensors")]
        model_format: String,
        /// Path to tokenizer.json (HuggingFace format). Recommended when using --model-path.
        #[arg(long)]
        tokenizer: Option<String>,
        /// Path to a nested (swappable) model file to run inside the host
        /// (GGUF). Its last-token hidden state is blended into HC stream 0
        /// at every block. Currently honoured on the NemoChonk path.
        #[arg(long, requires = "model_path")]
        nested_model_path: Option<String>,
        /// Config preset for the nested model (e.g. minicpm5-1b, qwen4-35b-a3b).
        /// Required with --nested-model-path.
        #[arg(long, requires = "nested_model_path")]
        nested_config: Option<String>,
        /// Mixing weight for the nested model hidden state: 0.0 = host-only,
        /// 1.0 = nested-only. Defaults to 0.5.
        #[arg(long, default_value_t = 0.5)]
        nested_alpha: f32,
        /// Inference-time loop count for the loaded model (dense-teacher path):
        /// re-runs the layer stack N times over the carried residual stream so
        /// a dense (non-loop-trained) model can be decoded at arbitrary depth
        /// as an experiment. 1 = the standard single pass. Honoured on the
        /// MappedModel (GGUF/safetensors) decode path; ignored on the
        /// NemoChonk and native-checkpoint paths. There is no upper bound —
        /// visit counts beyond the trained range are the point.
        #[arg(long, default_value_t = 1)]
        loop_visits: usize,
        /// Inference-time loop plan: which layers to loop and how, e.g.
        /// `"12-17x3"` cycles layers 12..=17 three times as a block before
        /// moving on; `"6-11x2,12-17x3"` cycles two blocks. Overrides
        /// --loop-visits when set. Only some layers need to be looped — the
        /// plan selects which. Honoured on the MappedModel decode path.
        #[arg(long)]
        loop_plan: Option<String>,
        /// Optional text file of paragraphs to retrieve as RAG context. The
        /// prompt is used as a sparse query and matching paragraphs are
        /// prepended to the model prompt.
        #[arg(long)]
        rag_file: Option<String>,
        /// Number of RAG paragraphs to retrieve (default 3).
        #[arg(long, default_value_t = 3)]
        rag_top_k: usize,
        /// Maximum context tokens for RAG context (default 2048).
        #[arg(long, default_value_t = 2048)]
        rag_max_context_tokens: usize,
        /// Calibration text file for learning the host-owned nested projection
        /// and alpha before decoding. Requires --nested-model-path.
        #[arg(long, requires = "nested_model_path")]
        nested_learn_file: Option<String>,
        /// Maximum calibration tokens taken from --nested-learn-file.
        #[arg(long, default_value_t = 12, requires = "nested_learn_file")]
        nested_learn_tokens: usize,
        /// Save the learned nested adapter (projection + alpha) to this path.
        #[arg(long, requires = "nested_learn_file")]
        nested_adapter_out: Option<String>,
        /// Load a previously learned nested adapter before decoding.
        #[arg(long, requires = "nested_model_path")]
        nested_adapter_in: Option<String>,
        /// Comma-separated alpha candidates for nested calibration
        /// (default: 0.005,0.01,0.02,0.05,0.1,0.2).
        #[arg(long, requires = "nested_learn_file")]
        nested_alpha_candidates: Option<String>,
        /// Measure and report subsumption drop: NLL per token with the nested
        /// model active at `alpha` vs removed (host-only, alpha=0). Requires
        /// --nested-model-path and --nested-learn-file.
        #[arg(long)]
        nested_subsumption_test: bool,
        /// Inference device: `cpu` (the audited f32/quant reference) or `gpu`
        /// (Vulkan GGUF projections). `gpu` falls back to CPU, naming the
        /// reason, when the model or adapter is unsupported.
        #[arg(long, default_value = "cpu")]
        device: String,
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
        /// Nucleus sampling: keep the smallest token set whose probability
        /// reaches this mass (1.0 = disabled).
        #[arg(long, default_value_t = 1.0)]
        top_p: f32,
        /// Keep only the N most likely tokens (0 = disabled).
        #[arg(long, default_value_t = 0)]
        top_k: usize,
        /// Multiplicative repetition penalty over the recent window (1.0 = disabled).
        #[arg(long, default_value_t = 1.0)]
        repetition_penalty: f32,
        /// Additive frequency penalty: subtracted per occurrence in the window.
        #[arg(long, default_value_t = 0.0)]
        frequency_penalty: f32,
        /// Additive presence penalty: subtracted once per token seen in the window.
        #[arg(long, default_value_t = 0.0)]
        presence_penalty: f32,
        /// Recent-token window for the penalties (0 = full history).
        #[arg(long, default_value_t = 0)]
        repetition_window: usize,
        /// Stop sequences that end generation. Comma-separated or repeat the
        /// flag. Defaults to `<done>`, the agentic-loop terminator; pass an
        /// empty string to disable.
        #[arg(long, value_delimiter = ',', default_value = "<done>")]
        stop_sequences: Vec<String>,
        /// Named sampler preset, applied first: `greedy`, `creative` or
        /// `precise`. Individual flags above override it.
        #[arg(long)]
        sampling_preset: Option<String>,
        /// Seed for the sampling RNG. A fixed seed reproduces a run exactly.
        #[arg(long)]
        seed: Option<u64>,
        /// Chat template applied to the prompt: `chatml`, `llama2`, `mistral`,
        /// `alpaca` or `raw`. Seeded sampling and min-p/logit-bias/grammar
        /// decoding are documented in docs/inference-sampling.md.
        #[arg(long)]
        template: Option<String>,
        /// Tool definitions as inline JSON or a path to a JSON file. When set,
        /// the prompt is rendered with the `agentic` template and tools are
        /// sorted into their canonical order, so a shared leading tool prefix
        /// can be reused from `--prefix-cache`.
        #[arg(long)]
        tools: Option<String>,
        /// System prompt for the request. Replaces the default British English
        /// persona. Applies to the agentic `--tools` template and to plain or
        /// templated prompts.
        #[arg(long)]
        system_prompt: Option<String>,
        /// Disable the default British English persona. An explicit
        /// `--system-prompt` still applies.
        #[arg(long)]
        no_default_persona: bool,
        /// Principal the run acts for, as `nick!roles@project`, for example
        /// `alice!approver+admin@ferrisres`. It becomes the first line of the
        /// user turn and supplies the project for the default agent identity.
        /// Roles are member, approver, admin and service.
        #[arg(long)]
        principal: Option<String>,
        /// The model's own identity, as `nick!roles@project`. Defaults to
        /// `ferrisres!service@<project>` when `--principal` is given. It is the
        /// first line of the system turn and is never emitted by the model.
        #[arg(long)]
        agent: Option<String>,
        #[arg(long)]
        yarn_scale: Option<f32>,
        #[arg(long)]
        image: Option<String>,
        /// Enable FerrisRes Armor (security filtering).
        #[arg(long)]
        armor: bool,
        /// Path to trained Armor L1 weights (FRAL). Overrides [armor] l1_weights.
        #[arg(long)]
        armor_weights: Option<String>,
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
        /// Entries are keyed by the model file, the tokenizer and the principal
        /// ($FERRISRES_PRINCIPAL, else $USER), so no prefix is shared across principals.
        #[arg(long)]
        prefix_cache: Option<String>,
        /// In-memory budget for the prefix KV cache, in bytes. Entries beyond it are evicted LRU.
        #[arg(long, default_value_t = 64 * 1024 * 1024)]
        cache_budget_bytes: usize,
        /// KV-cache backend: dense (exact reference), basic (exact), turboquant
        /// (3-bit lossy), recurrent (recent-window lossy), or a candidate that
        /// cannot back exact decode (hull, two_phase, paged) and fails loudly.
        #[arg(long, value_enum)]
        kv_cache: Option<KvCacheKind>,
        /// Engine preset: auto (exact default), agentic, speed, memory. An
        /// explicit --kv-cache always wins; auto never selects a lossy backend.
        #[arg(long, value_enum, default_value = "auto")]
        engine: EnginePreset,
        /// Enable native MTP speculative decoding (off by default). Requires a
        /// checkpoint exported from an MTP-trained (`--mtp-loss-weight`)
        /// FRTRAIN1 v6 run; a checkpoint without the head is refused.
        #[arg(long)]
        mtp: bool,
        /// Draft tokens per MTP speculative round (K). Ignored unless --mtp.
        #[arg(long, default_value_t = 4, value_name = "K")]
        mtp_draft_tokens: usize,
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
        /// Path to a sparse-delta overlay JSON. Applied as an output-space
        /// correction over the unchanged fused quant GEMV (runtime only; the
        /// base is never mutated). Entry preconditions are validated against
        /// the loaded base and a mismatch refuses by name.
        #[arg(long)]
        sparse_overlay: Option<String>,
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
        /// Worker threads for the CPU inference kernels. 0 = all available cores.
        #[arg(long, default_value_t = 0)]
        threads: usize,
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

    /// Real, reversible mid-session A/B trial of a LoRA adapter.
    ///
    /// Loads a frozen base model, attaches a `.lora.bin` sidecar, and measures
    /// teacher-forced cross-entropy on a probe set with the adapter disabled
    /// and enabled. Base weights are never mutated; disabling the sidecar
    /// restores the base forward bit-for-bit. A pass is evidence for a
    /// candidate, not permission to ship — see docs/weight-trial.md.
    Trial {
        /// Path to the frozen base model (GGUF or safetensors).
        #[arg(long)]
        model_path: String,
        /// Model config preset (e.g. minicpm5-1b).
        #[arg(long, default_value = "minicpm5-1b")]
        config: String,
        /// HuggingFace config.json; overrides --config.
        #[arg(long)]
        config_path: Option<String>,
        /// Model file format: gguf or safetensors.
        #[arg(long, default_value = "gguf")]
        model_format: String,
        /// HuggingFace tokenizer.json used to tokenise `{"text": ...}` probes.
        #[arg(long)]
        tokenizer: Option<String>,
        /// Candidate LoRA adapter (.lora.bin).
        #[arg(long)]
        adapter: String,
        /// JSONL probe set: `{"text": ...}` or `{"tokens": [...]}` per line.
        #[arg(long)]
        probes: String,
        /// Minimum cross-entropy reduction required for a pass (0 = any win).
        #[arg(long, default_value_t = 0.0)]
        min_improvement: f32,
        /// Emit the report as JSON.
        #[arg(long)]
        json: bool,
        /// KV-cache backend for the teacher-forced forward (dense is the
        /// reference; lossy candidates are reported, never silently selected).
        #[arg(long, value_enum)]
        kv_cache: Option<KvCacheKind>,
        /// Engine preset; an explicit --kv-cache wins.
        #[arg(long, value_enum, default_value = "auto")]
        engine: EnginePreset,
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

    /// Distill a teacher model into Block AttnRes format.
    Distill {
        /// Path to model weights (safetensors or GGUF).
        #[arg(long)]
        model_path: String,
        /// Model config: e2b, e4b, 12b, 27b, 27b-mm, 26b-a4b, llama3-8b, llama3-70b, mistral-7b, mixtral-8x7b, phi3-mini, qwen2-7b, qwen3-30b-a3b, qwen4-35b-a3b, qwen2-5-0.5b, qwen2-5-1.5b, qwen2-5-3b, qwen2-5-7b, qwen2-5-14b, qwen2-5-32b, minicpm5-1b, minicpm5-2b, minicpm5-15b-a2.5b, llama3-2-1b, llama3-2-3b, mistral-7b-v03, mistral-nemo-12b, ministral-8b, smollm2-135m, smollm2-360m, smollm2-1.7b, olmo2-1b, olmo2-7b, qwen3-1.7b, qwen3-0.6b, nemochonk.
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

    /// Evaluate an `FRTRAIN1` checkpoint with the exact native training
    /// forward.
    ///
    /// Builds the model from the checkpoint’s stored config (RiRoPE, MTP,
    /// visits and MoE intact), scores the first `--windows` fixed windows of a
    /// packed token shard, and reports mean cross-entropy and perplexity
    /// `exp(CE)`. Windows are deterministic from the shard start, so repeated
    /// runs score the same examples.
    EvalNative {
        /// `FRTRAIN1` checkpoint written by `train`.
        #[arg(long)]
        checkpoint: String,
        /// Packed little-endian `u16` token shard, the same format
        /// `--data-format tokens` reads for training.
        #[arg(long)]
        data: String,
        /// Evaluation-data format. Only `tokens` is supported.
        #[arg(long, default_value = "tokens")]
        data_format: DataFormat,
        /// Window length in tokens. Must not exceed the checkpoint’s stored
        /// `max_seq`.
        #[arg(long, default_value_t = 4096)]
        seq_len: usize,
        /// Evaluate at most this many windows, in token order from the shard
        /// start.
        #[arg(long, default_value_t = 64)]
        windows: usize,
        /// Evaluation device. Only `gpu` runs the native training graph.
        #[arg(long, default_value = "gpu")]
        device: String,
        /// Assert the checkpoint precision (`f32`, `bf16` or `ternary`).
        /// Omitted, the checkpoint’s stored precision is used.
        #[arg(long)]
        precision: Option<String>,
        /// Ternary weight group size. Not stored in the checkpoint; the
        /// trainer default is 64.
        #[arg(long, default_value_t = 64)]
        ternary_group_size: usize,
        /// Write a machine-readable JSON summary here.
        #[arg(long)]
        json: Option<String>,
        /// Optional output directory for the existing `.eval_results` writer.
        /// A `cross_entropy` entry is written under `<path>/.eval_results/`;
        /// perplexity is recorded in its notes because the Hub schema has one
        /// metric value per entry.
        #[arg(long)]
        eval_results: Option<String>,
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
        /// Model file format for the legacy path: safetensors or gguf.
        #[arg(long, default_value = "safetensors")]
        model_format: String,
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

    /// Write one Hugging Face Hub `.eval_results/*.yaml` entry.
    ///
    /// The output is a YAML sequence that the Hub can read from a model repo.
    /// This command records a score; it does not run the benchmark.
    EvalResults {
        /// Hub dataset id, conventionally `owner/name`. The Hub requires a
        /// registered Benchmark for leaderboard aggregation.
        #[arg(long)]
        dataset_id: String,
        /// Task id declared by the dataset's `eval.yaml`.
        #[arg(long)]
        task_id: String,
        /// Metric value. Must be finite.
        #[arg(long)]
        value: f64,
        /// Optional dataset revision, usually a commit hash.
        #[arg(long)]
        revision: Option<String>,
        /// Optional evaluation date: `YYYY-MM-DD` or an RFC 3339 datetime.
        #[arg(long)]
        date: Option<String>,
        /// Optional source URL. Required when any other source field is set.
        #[arg(long)]
        source_url: Option<String>,
        /// Optional source display name.
        #[arg(long)]
        source_name: Option<String>,
        /// Optional Hub user name.
        #[arg(long)]
        source_user: Option<String>,
        /// Optional Hub organisation name.
        #[arg(long)]
        source_org: Option<String>,
        /// Optional details about the evaluation setup.
        #[arg(long)]
        notes: Option<String>,
        /// Directory that receives `.eval_results/`. Defaults to the current
        /// directory.
        #[arg(long, default_value = ".")]
        out_dir: std::path::PathBuf,
        /// Output file name. Defaults to a stable dataset/task slug.
        #[arg(long)]
        filename: Option<String>,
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
        /// Model config preset: e2b, e4b, 12b, 27b, 27b-mm, 26b-a4b, llama3-8b, llama3-70b, mistral-7b, mixtral-8x7b, phi3-mini, qwen2-7b, qwen3-30b-a3b, qwen4-35b-a3b, qwen2-5-0.5b, qwen2-5-1.5b, qwen2-5-3b, qwen2-5-7b, qwen2-5-14b, qwen2-5-32b, minicpm5-1b, minicpm5-2b, minicpm5-15b-a2.5b, llama3-2-1b, llama3-2-3b, mistral-7b-v03, mistral-nemo-12b, ministral-8b, smollm2-135m, smollm2-360m, smollm2-1.7b, olmo2-1b, olmo2-7b, qwen3-1.7b, qwen3-0.6b, nemochonk.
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
        /// Path to trained Armor L1 weights (FRAL). Overrides [armor] l1_weights.
        #[arg(long)]
        armor_weights: Option<String>,
        /// Enable cognitive pipeline.
        #[arg(long)]
        cognitive: bool,
        /// Path to persist concept memory.
        #[arg(long)]
        concepts_path: Option<String>,
        /// Stop sequences that end generation. Comma-separated or repeat the
        /// flag. Defaults to `<done>`, the agentic-loop terminator; pass an
        /// empty string to disable.
        #[arg(long, value_delimiter = ',', default_value = "<done>")]
        stop_sequences: Vec<String>,
        /// Chat template used to render /v1/chat/completions requests:
        /// agentic, gemma, qwen, lfm or plain.
        /// Defaults to `qwen` (ChatML), which is correct for external models
        /// such as MiniCPM5; use `agentic` only for models trained with the
        /// Ferris agentic template.
        #[arg(long, default_value = "qwen")]
        chat_template: String,
        /// Optional Bearer token required by /v1/* endpoints.
        #[arg(long)]
        api_key: Option<String>,
        /// Disable the default British English persona. It is prepended to a
        /// chat request only when the request has no system message.
        #[arg(long)]
        no_default_persona: bool,
        /// Principal applied to every request, as `nick!roles@project`. It is
        /// the first line of every user turn. Requests cannot override it in
        /// the OpenAI adapter; a per-request principal is a native-protocol
        /// feature and is not implemented here.
        #[arg(long)]
        principal: Option<String>,
        /// The model's own identity applied to every request, as
        /// `nick!roles@project`. Defaults to `ferrisres!service@<project>` when
        /// `--principal` is given.
        #[arg(long)]
        agent: Option<String>,
        /// Permit a non-loopback bind without --api-key. Without this and
        /// without a key, startup refuses. Trusted networks only.
        #[arg(long)]
        allow_insecure_bind: bool,
        /// Reuse the attention K/V of an unchanged prompt prefix, persisted in
        /// this directory. Only the dense-LLaMA GGUF path uses it; entries are
        /// keyed by the model artefact, the tokenizer bytes, the rendered chat
        /// template and stop set, and the principal.
        #[arg(long)]
        prefix_cache: Option<String>,
        /// In-memory budget for the server prefix KV cache, in bytes. Entries
        /// beyond it are evicted LRU; disk entries are kept.
        #[arg(long, default_value_t = 64 * 1024 * 1024)]
        cache_budget_bytes: usize,
        /// KV-cache backend: dense, basic, turboquant, recurrent, hull,
        /// two_phase or paged. See `infer --help` for the exact/lossy split.
        #[arg(long, value_enum)]
        kv_cache: Option<KvCacheKind>,
        /// Engine preset; an explicit --kv-cache always wins.
        #[arg(long, value_enum, default_value = "auto")]
        engine: EnginePreset,
        /// Enable native MTP speculative decoding (off by default). The loaded
        /// model must carry an MTP head; otherwise startup refuses.
        #[arg(long)]
        mtp: bool,
        /// Draft tokens per MTP speculative round (K). Ignored unless --mtp.
        #[arg(long, default_value_t = 4, value_name = "K")]
        mtp_draft_tokens: usize,
        /// Load-time weights overlay manifest (`ferrisres.overlay.v1`).
        /// Safetensors only; a GGUF base is refused by name.
        #[arg(long)]
        overlay: Option<String>,
        /// Run the overlay-v1 evaluation gate before binding the port
        /// (default), or skip it explicitly. Skipping is logged as a warning
        /// and reported by /v1/models and /v1/capabilities.
        #[arg(long, value_enum, default_value_t = ferrisres::overlay::OverlayEvalMode::Required)]
        overlay_eval: ferrisres::overlay::OverlayEvalMode,
        /// Fixed perplexity text for the overlay gate. Defaults to a built-in
        /// short text.
        #[arg(long)]
        overlay_eval_data: Option<String>,
        /// Write the gate evidence JSON to this path before binding the port.
        #[arg(long)]
        overlay_evidence: Option<String>,
        /// Serve BF16/F16 safetensors from the read-only mapping instead of
        /// materialising f32 copies (dense-LLaMA decode path). Needed for a
        /// 2B model on a 16 GB host.
        #[arg(long)]
        mmap_weights: bool,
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

    /// Supervise a worker on an owned listening socket.
    ///
    /// The supervisor binds once, hands the socket to the worker
    /// (`LISTEN_FDS`/`LISTEN_PID`), restarts it on crash with exponential
    /// backoff, health-checks it, and performs gated upgrades with rollback on
    /// SIGHUP. See docs/supervisor.md.
    Supervise(ferrisres::supervisor::SuperviseArgs),

    /// Build, verify, inspect, or sample a reproducible token corpus.
    /// Inspect, apply, or evaluate a `ferrisres.overlay.v1` weights overlay.
    Overlay {
        #[command(subcommand)]
        command: ferrisres::overlay::OverlayCommand,
    },

    /// Record, inspect, verify, apply, remove, or retrieve edit episodes in
    /// the content-addressed, append-only diffset ledger.
    Edit {
        #[command(subcommand)]
        command: ferrisres::edit::EditCommand,
    },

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

    /// Run the phase-1 heterogeneous inference cluster.
    ///
    /// `controller` registers nodes, ingests measured capabilities, and routes
    /// whole OpenAI requests. `node` wraps the existing `serve` path, advertises
    /// per-backend capabilities, and heartbeats. This does not shard a model
    /// across nodes; it routes each request to the best capable node.
    Cluster {
        #[command(subcommand)]
        command: ClusterCommand,
    },
}

#[derive(Subcommand)]
enum GgufCommand {
    /// Print header facts, metadata keys and tensor names grouped by layer.
    Inspect {
        /// Path to the .gguf file.
        #[arg(long)]
        path: std::path::PathBuf,
        /// Print every tensor with its shape and ggml type.
        #[arg(long)]
        tensors: bool,
    },
}

#[derive(Subcommand)]
enum ClusterCommand {
    /// Start the cluster controller and OpenAI-compatible proxy.
    Controller {
        /// Address to bind, e.g. 0.0.0.0:8090. Defaults to the config file or
        /// 0.0.0.0:8090.
        #[arg(long)]
        listen: Option<String>,
        /// Optional JSON policy file (timeouts, body limit, default model).
        #[arg(long)]
        config: Option<String>,
        /// Shared token for nodes and clients. Defaults to
        /// $FERRISRES_CLUSTER_TOKEN.
        #[arg(long)]
        token: Option<String>,
        /// Permit a non-loopback bind without a shared token. Trusted
        /// networks only.
        #[arg(long)]
        allow_insecure_bind: bool,
    },
    /// Start a cluster node around the existing serve path.
    Node {
        /// Controller base URL, e.g. http://127.0.0.1:8090.
        #[arg(long)]
        controller: String,
        /// Address to bind for this node.
        #[arg(long, default_value = "0.0.0.0:8091")]
        listen: String,
        /// URL the controller should call. Defaults to the listen address
        /// with 0.0.0.0 replaced by 127.0.0.1.
        #[arg(long)]
        advertise: Option<String>,
        /// Execution backend: auto, cpu, or vulkan. `auto` prefers Vulkan only
        /// when its measured probe score beats CPU.
        #[arg(long, default_value = "auto")]
        backend: String,
        /// Worker threads passed to the serve child and recorded in the probe.
        #[arg(long, default_value_t = 1)]
        threads: usize,
        /// Shared token. Defaults to $FERRISRES_CLUSTER_TOKEN.
        #[arg(long)]
        token: Option<String>,
        /// Permit a non-loopback bind without a shared token. Trusted
        /// networks only.
        #[arg(long)]
        allow_insecure_bind: bool,
        /// Model artifact. Omit to register an empty node that reports
        /// missing_model clearly.
        #[arg(long)]
        model_path: Option<String>,
        /// Unique node identity. Defaults to host-model-port. Two nodes may
        /// serve the same model id; their node ids must differ.
        #[arg(long)]
        node_id: Option<String>,
        /// Logical model id used by placement and the OpenAI `model` field.
        #[arg(long, default_value = "ferrisres")]
        model_id: String,
        /// Model format: gguf or safetensors.
        #[arg(long, default_value = "gguf")]
        model_format: String,
        /// Model config preset (e.g. minicpm5-1b).
        #[arg(long, default_value = "e2b")]
        model_config: String,
        /// Tokenizer.json for the model.
        #[arg(long)]
        tokenizer: Option<String>,
        /// Chat template used by the serve child.
        #[arg(long, default_value = "qwen")]
        chat_template: String,
        /// Internal loopback port for the serve child.
        #[arg(long)]
        internal_port: Option<u16>,
        /// Extra required feature capability, repeatable (kv_cache, prefix_cache,
        /// tool_prefix_cache, mtp, moe, ssm, qsa, ple, lora, speculative).
        #[arg(long = "require", value_name = "CAPABILITY")]
        require_capabilities: Vec<String>,
        /// Precision for the manifest and KV sizing: f32, f16, or bf16.
        #[arg(long, default_value = "f32")]
        precision: String,
        /// Quant type of the artifact (q4_k, q4_0, q8_0, f16, f32, ternary).
        #[arg(long, default_value = "")]
        quant: String,
        /// Architecture override (llama, gemma, qwen, minicpm, moe, ssm).
        #[arg(long)]
        architecture: Option<String>,
        /// Discarded probe iterations.
        #[arg(long, default_value_t = 1)]
        warmup: u32,
        /// Measured probe iterations (median is reported).
        #[arg(long, default_value_t = 3)]
        iterations: u32,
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
        /// Pre-tokenizer: the GPT-2 byte-level default or a code-aware regex.
        #[arg(long, value_enum, default_value = "byte-level")]
        pre_tokenizer: PreTokenizerKind,
        /// With --pre-tokenizer code, split numbers into single digits.
        #[arg(long)]
        digits_split: bool,
        /// Register multi-space indentation tokens as added tokens.
        #[arg(long)]
        indent_tokens: bool,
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
        Commands::Gguf { command } => match command {
            GgufCommand::Inspect { path, tensors } => cmd_gguf_inspect(&path, tensors),
        },
        Commands::Devices { json } => cmd_devices(json).await,
        Commands::Capabilities { json } => cmd_capabilities(json).await,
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
            loop_range,
            loop_schedule,
            kv_sharing,
            local_window,
            experts,
            moe_load_balance_weight,
            tie_embeddings,
            rirope_block_size,
            rirope_anchor_stride,
            mtp_loss_weight,
            hybrid_linear_attention,
            target_params,
            target_tolerance,
            epochs,
            tokens,
            val_data,
            val_every,
            val_windows,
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
            rank,
            world_size,
            exchange_dir,
            average_every,
            exchange_timeout,
            grad_clip,
            latent_bf16,
            adam_int8,
            visit_sample_min,
            visit_sample_max,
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
                loop_range,
                loop_schedule,
                kv_sharing,
                local_window,
                experts,
                moe_load_balance_weight,
                tie_embeddings,
                rirope_block_size,
                rirope_anchor_stride,
                mtp_loss_weight,
                hybrid_linear_attention,
                target_params,
                target_tolerance,
                epochs,
                tokens,
                val_data,
                val_every,
                val_windows,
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
                rank,
                world_size,
                exchange_dir,
                average_every,
                exchange_timeout,
                grad_clip,
                latent_bf16,
                adam_int8,
                visit_sample_min,
                visit_sample_max,
            )
            .await
        }
        Commands::Export {
            checkpoint,
            output,
            allow_attention_mismatch,
            format,
            quant,
            tokenizer,
            awq_alpha,
            calibration_data,
            calibration_windows,
            calibration_seq_len,
        } => {
            cmd_export(
                &checkpoint,
                &output,
                allow_attention_mismatch,
                &format,
                &quant,
                tokenizer.as_deref(),
                awq_alpha,
                calibration_data.as_deref(),
                calibration_windows,
                calibration_seq_len,
            )
            .await
        }
        Commands::Convert {
            input,
            output,
            visits,
            loop_range,
            config,
            config_path,
            max_seq,
        } => cmd_convert(
            &input,
            &output,
            visits,
            loop_range.as_deref(),
            &config,
            config_path.as_deref(),
            max_seq,
        ),
        Commands::Infer {
            model_path,
            config,
            config_path,
            model_definition,
            model_format,
            tokenizer,
            nested_model_path,
            nested_config,
            nested_alpha,
            loop_visits,
            loop_plan,
            rag_file,
            rag_top_k,
            rag_max_context_tokens,
            nested_learn_file,
            nested_learn_tokens,
            nested_adapter_out,
            nested_adapter_in,
            nested_alpha_candidates,
            nested_subsumption_test,
            device,
            hidden_dim,
            num_blocks,
            block_size,
            prompt,
            max_tokens,
            temperature,
            top_p,
            top_k,
            repetition_penalty,
            frequency_penalty,
            presence_penalty,
            repetition_window,
            stop_sequences,
            sampling_preset,
            seed,
            template,
            tools,
            system_prompt,
            no_default_persona,
            principal,
            agent,
            yarn_scale,
            image,
            armor,
            armor_weights,
            cognitive,
            concepts_path,
            persist_kv,
            kv_path,
            prefix_cache,
            cache_budget_bytes,
            kv_cache,
            engine,
            mtp,
            mtp_draft_tokens,
            student,
            moe_experts,
            lora_path,
            sparse_overlay,
            visits,
            kv_sharing,
            local_window,
            threads,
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
                model_definition,
                model_format,
                tokenizer,
                nested_model_path,
                nested_config,
                nested_alpha,
                loop_visits,
                loop_plan,
                rag_file,
                rag_top_k,
                rag_max_context_tokens,
                nested_learn_file,
                nested_learn_tokens,
                nested_adapter_out,
                nested_adapter_in,
                nested_alpha_candidates,
                nested_subsumption_test,
                device,
                hidden_dim,
                num_blocks,
                block_size,
                prompt,
                max_tokens,
                temperature,
                SamplingArgs {
                    top_p,
                    top_k,
                    repetition_penalty,
                    frequency_penalty,
                    presence_penalty,
                    repetition_window,
                    preset: sampling_preset,
                    seed,
                },
                template,
                tools,
                system_prompt,
                no_default_persona,
                principal,
                agent,
                yarn_scale,
                image,
                armor,
                armor_weights,
                cognitive,
                concepts_path,
                persist_kv,
                kv_path,
                prefix_cache,
                cache_budget_bytes,
                kv_cache,
                engine,
                mtp,
                mtp_draft_tokens,
                student,
                moe_experts,
                lora_path,
                sparse_overlay,
                visits,
                kv_sharing,
                local_window,
                stop_sequences,
                threads,
                speculative,
            )
            .await
        }
        Commands::Trial {
            model_path,
            config,
            config_path,
            model_format,
            tokenizer,
            adapter,
            probes,
            min_improvement,
            json,
            kv_cache,
            engine,
        } => {
            cmd_trial(
                model_path,
                config,
                config_path,
                model_format,
                tokenizer,
                adapter,
                probes,
                min_improvement,
                json,
                kv_cache,
                engine,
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
        Commands::EvalNative {
            checkpoint,
            data,
            data_format,
            seq_len,
            windows,
            device,
            precision,
            ternary_group_size,
            json,
            eval_results,
        } => {
            cmd_eval_native(
                checkpoint,
                data,
                data_format,
                seq_len,
                windows,
                device,
                precision,
                ternary_group_size,
                json,
                eval_results,
            )
            .await
        }
        Commands::Evaluate {
            model_path,
            config,
            model_format,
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
                model_format,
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
        Commands::EvalResults {
            dataset_id,
            task_id,
            value,
            revision,
            date,
            source_url,
            source_name,
            source_user,
            source_org,
            notes,
            out_dir,
            filename,
        } => cmd_eval_results(
            dataset_id,
            task_id,
            value,
            revision,
            date,
            source_url,
            source_name,
            source_user,
            source_org,
            notes,
            out_dir,
            filename,
        ),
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
            armor_weights,
            cognitive,
            concepts_path,
            stop_sequences,
            chat_template,
            api_key,
            no_default_persona,
            principal,
            agent,
            allow_insecure_bind,
            prefix_cache,
            cache_budget_bytes,
            kv_cache,
            engine,
            mtp,
            mtp_draft_tokens,
            overlay,
            overlay_eval,
            overlay_eval_data,
            overlay_evidence,
            mmap_weights,
            spec_type,
            spec_ngram_mod_n_match,
            spec_ngram_mod_n_min,
            spec_ngram_mod_n_max,
            spec_ngram_mod_table_bits,
            spec_ngram_mod_shared_pool,
        } => {
            ferrisres::netguard::require_token_for_public_bind(
                &format!("{}:{}", host, port),
                api_key.as_deref().unwrap_or(""),
                allow_insecure_bind,
                "the OpenAI server",
            )
            .map_err(anyhow::Error::msg)?;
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
                armor_weights,
                cognitive,
                concepts_path,
                stop_sequences,
                chat_template,
                api_key,
                no_default_persona,
                principal,
                agent,
                prefix_cache,
                cache_budget_bytes,
                kv_cache,
                engine,
                mtp,
                mtp_draft_tokens,
                overlay,
                overlay_eval,
                overlay_eval_data,
                overlay_evidence,
                mmap_weights,
                speculative,
            )
            .await
        }
        Commands::Supervise(args) => ferrisres::supervisor::run(args).await,
        Commands::Overlay { command } => ferrisres::overlay::run(command).await,
        Commands::Edit { command } => ferrisres::edit::run(command).await,
        Commands::Corpus { command } => ferrisres::corpus::run(command).await,
        Commands::Synthetic { command } => ferrisres::synthetic::run(command),
        Commands::Cluster { command } => match command {
            ClusterCommand::Controller {
                listen,
                config,
                token,
                allow_insecure_bind,
            } => {
                use ferrisres::cluster::controller::{load_config, ControllerConfig};
                let mut config = match config {
                    Some(path) => load_config(&path)?,
                    None => ControllerConfig::default(),
                };
                if let Some(listen) = listen {
                    config.listen = listen;
                }
                let token = token.or_else(|| std::env::var("FERRISRES_CLUSTER_TOKEN").ok());
                if let Some(token) = token {
                    config.token = token;
                }
                ferrisres::netguard::require_token_for_public_bind(
                    &config.listen,
                    &config.token,
                    allow_insecure_bind,
                    "the cluster controller",
                )
                .map_err(anyhow::Error::msg)?;
                ferrisres::cluster::controller::run(config).await
            }
            ClusterCommand::Node {
                controller,
                listen,
                advertise,
                backend,
                threads,
                token,
                allow_insecure_bind,
                model_path,
                node_id,
                model_id,
                model_format,
                model_config,
                tokenizer,
                chat_template,
                internal_port,
                require_capabilities,
                precision,
                quant,
                architecture,
                warmup,
                iterations,
            } => {
                use ferrisres::cluster::node::NodeConfig;
                let token = token
                    .or_else(|| std::env::var("FERRISRES_CLUSTER_TOKEN").ok())
                    .unwrap_or_default();
                ferrisres::netguard::require_token_for_public_bind(
                    &listen,
                    &token,
                    allow_insecure_bind,
                    "the cluster node",
                )
                .map_err(anyhow::Error::msg)?;
                let config = NodeConfig {
                    controller,
                    listen,
                    advertise,
                    token,
                    backend,
                    threads,
                    model_path,
                    node_id,
                    model_id,
                    model_format,
                    model_config,
                    tokenizer,
                    chat_template,
                    internal_port,
                    warmup,
                    iterations,
                    require_capabilities,
                    precision,
                    quant,
                    architecture,
                    ..NodeConfig::default()
                };
                ferrisres::cluster::node::run(config).await
            }
        },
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
            pre_tokenizer,
            digits_split,
            indent_tokens,
        } => {
            let mut config = TrainConfig::new(corpus, vocab, out);
            config.default_licence = licence;
            config.pre_tokenizer = pre_tokenizer;
            config.digits_split = digits_split;
            config.indent_tokens = indent_tokens;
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

/// Inspect a GGUF file without loading the model into the engine.
///
/// Prints header facts and every metadata key, then groups tensor names by
/// their `blk.N.` layer prefix (or `other` for tensors outside a layer). With
/// `tensors`, every tensor is printed with its shape and ggml type.
fn cmd_gguf_inspect(path: &std::path::Path, tensors: bool) -> anyhow::Result<()> {
    use std::collections::BTreeMap;

    let file = ferrisres::model::gguf::load_gguf(path)?;
    println!("path        {}", path.display());
    println!("architecture {}", file.architecture());
    println!("version     {}", file.version);
    println!("tensors     {}", file.tensor_count);
    println!("metadata    {} keys", file.metadata.len());
    println!("data_offset {}", file.data_offset);
    println!("alignment   {}", file.alignment);

    println!("\n-- metadata --");
    let mut keys: Vec<&String> = file.metadata.keys().collect();
    keys.sort();
    for key in keys {
        let value = format!("{:?}", file.metadata[key]);
        let value = if value.len() > 120 {
            format!("{}…", &value[..120])
        } else {
            value
        };
        println!("{key} = {value}");
    }

    println!("\n-- tensors by layer --");
    let mut layers: BTreeMap<Option<u64>, Vec<&ferrisres::model::gguf::GgufTensorInfo>> =
        BTreeMap::new();
    for info in file.tensor_infos.values() {
        let layer = info
            .name
            .strip_prefix("blk.")
            .and_then(|rest| rest.split('.').next())
            .and_then(|n| n.parse::<u64>().ok());
        layers.entry(layer).or_default().push(info);
    }
    for (layer, mut infos) in layers {
        infos.sort_by(|a, b| a.name.cmp(&b.name));
        let label = layer.map_or_else(|| "other".to_string(), |n| format!("blk.{n}"));
        let names: Vec<&str> = infos.iter().map(|i| i.name.as_str()).collect();
        println!("{label} ({}): {}", infos.len(), names.join(", "));
    }

    if tensors {
        println!("\n-- every tensor --");
        let mut all: Vec<&ferrisres::model::gguf::GgufTensorInfo> =
            file.tensor_infos.values().collect();
        all.sort_by(|a, b| a.name.cmp(&b.name));
        for info in all {
            println!(
                "{:<60} {:>12} dims={:?} type={:?}",
                info.name,
                info.dimensions.iter().product::<u64>(),
                info.dimensions,
                info.ggml_type
            );
        }
    }
    Ok(())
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

async fn cmd_capabilities(json: bool) -> anyhow::Result<()> {
    let caps = ferrisres::model::quant_gpu::capabilities();
    if json {
        println!("{}", serde_json::to_string_pretty(&caps)?);
        return Ok(());
    }
    for backend in ["cpu", "vulkan"] {
        let b = &caps[backend];
        let types = b["quant_types"]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.as_str())
                    .collect::<Vec<_>>()
                    .join(",")
            })
            .unwrap_or_default();
        let feats = b["features"]
            .as_object()
            .map(|o| {
                o.iter()
                    .map(|(k, v)| format!("{}={}", k, v))
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .unwrap_or_default();
        println!(
            "{:<7} gguf={} types={}",
            backend, b["gguf_inference"], types
        );
        println!("        {}", feats);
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
    loop_range: Option<String>,
    loop_schedule: Option<String>,
    kv_sharing: KvSharingArg,
    local_window: usize,
    experts: usize,
    moe_load_balance_weight: f32,
    tie_embeddings: bool,
    rirope_block_size: Option<usize>,
    rirope_anchor_stride: Option<usize>,
    mtp_loss_weight: Option<f32>,
    hybrid_linear_attention: bool,
    target_params: Option<usize>,
    target_tolerance: f64,
    epochs: u32,
    token_target: Option<u64>,
    val_data: Option<String>,
    val_every: u64,
    val_windows: usize,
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
    rank: u32,
    world_size: u32,
    exchange_dir: Option<String>,
    average_every: u64,
    exchange_timeout: u64,
    grad_clip: f32,
    latent_bf16: bool,
    adam_int8: bool,
    visit_sample_min: Option<usize>,
    visit_sample_max: Option<usize>,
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
    anyhow::ensure!(
        world_size > 0,
        "--world-size must be greater than zero (use 1 for a single process)"
    );
    anyhow::ensure!(
        rank < world_size,
        "--rank {} is not in 0..{}",
        rank,
        world_size
    );
    if world_size > 1 {
        anyhow::ensure!(
            device == "gpu",
            "--world-size {} is the local-SGD GPU path; pass --device gpu",
            world_size
        );
        anyhow::ensure!(
            average_every > 0,
            "--world-size {} needs --average-every > 0",
            world_size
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

    anyhow::ensure!(
        moe_load_balance_weight.is_finite() && moe_load_balance_weight >= 0.0,
        "--moe-load-balance-weight must be finite and >= 0, got {}",
        moe_load_balance_weight
    );
    if device == "cpu" && moe_load_balance_weight > 0.0 {
        anyhow::bail!(
            "--moe-load-balance-weight is GPU-only today; rerun with --device gpu or pass 0.0"
        );
    }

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
    let validation = match val_data.as_deref() {
        Some(val_path) => {
            // The validation shard is always packed u16, independent of the
            // training file's format. Refuse the training shard here, before
            // the model allocates, so val_loss can never be a training loss.
            ferrisres::training::validation::ensure_distinct_shards(
                std::path::Path::new(data_path),
                std::path::Path::new(val_path),
            )
            .map_err(|error| anyhow::anyhow!("{}", error))?;
            let ids = ferrisres::training::validation::read_packed_tokens(
                std::path::Path::new(val_path),
                vocab,
            )
            .map_err(|error| anyhow::anyhow!("{}", error))?;
            anyhow::ensure!(
                ids.len() >= seq_len + 1,
                "--val-data has {} tokens but one validation window needs {}; \
                 pass a longer shard or a smaller --seq-len",
                ids.len(),
                seq_len + 1
            );
            anyhow::ensure!(
                val_windows > 0,
                "--val-windows must be > 0 when --val-data is set"
            );
            info!(
                event = "packed_token_shard_used_for_validation",
                path = val_path,
                tokens = ids.len(),
                windows = val_windows,
                every = val_every,
                "Held-out validation ids come from a packed u16 token shard"
            );
            Some(ferrisres::training::validation::ValidationData::new(
                ids,
                val_windows,
            ))
        }
        None => None,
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
    let parsed_loop_range = match loop_range.as_deref() {
        None => None,
        Some(spec) => Some(parse_loop_range(spec)?),
    };
    let parsed_loop_schedule = match loop_schedule.as_deref() {
        None => None,
        Some(spec) => Some(parse_loop_schedule(spec)?),
    };
    anyhow::ensure!(
        parsed_loop_range.is_none() || parsed_loop_schedule.is_none(),
        "--loop-range and --loop-schedule are mutually exclusive; give one loop scope"
    );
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
        attention: if hybrid_linear_attention {
            ferrisres::model::linear_attention::AttentionPattern::Hybrid3To1
        } else {
            ferrisres::model::linear_attention::AttentionPattern::Full
        },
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

    // Per-step looped-depth sampling: both bounds together, min <= max.
    let visit_sample = match (visit_sample_min, visit_sample_max) {
        (None, None) => None,
        (Some(_), None) => anyhow::bail!("--visit-sample-min requires --visit-sample-max"),
        (None, Some(_)) => anyhow::bail!("--visit-sample-max requires --visit-sample-min"),
        (Some(min), Some(max)) => {
            anyhow::ensure!(min >= 1, "--visit-sample-min must be >= 1, got {}", min);
            anyhow::ensure!(
                min <= max,
                "--visit-sample-min ({}) must be <= --visit-sample-max ({})",
                min,
                max
            );
            Some((min, max))
        }
    };
    if let Some((min, max)) = visit_sample {
        info!(
            event = "visit_sampling_enabled",
            min,
            max,
            stored_visits = config.visits,
            "per-step looped-depth sampling: each step draws visits from min..=max"
        );
    }

    let options = TrainOptions {
        config,
        loop_range: parsed_loop_range,
        loop_schedule: parsed_loop_schedule,
        seq_len,
        batch_size: batch_size as usize,
        epochs,
        tokens: token_target,
        val_data: validation,
        val_every,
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
        rirope_block_size,
        rirope_anchor_stride,
        mtp_loss_weight,
        moe_load_balance_weight,
        rank: rank as usize,
        world_size: world_size as usize,
        exchange_dir: exchange_dir.map(std::path::PathBuf::from),
        average_every,
        exchange_timeout: std::time::Duration::from_secs(exchange_timeout),
        grad_clip,
        visit_sample,
        latent_bf16,
        adam_int8,
    };

    let report = match device.as_str() {
        "cpu" => {
            if options.visit_sample.is_some() {
                anyhow::bail!(
                    "--visit-sample-min/--visit-sample-max is GPU-only today; \n                     rerun with --device gpu"
                );
            }
            ferrisres::training::train_loop::run(&options, &tokens)?
        }
        "gpu" => ferrisres::training::gpu_train_loop::run(&options, &tokens).await?,
        other => anyhow::bail!("--device must be `cpu` or `gpu`, got {:?}", other),
    };

    info!(
        event = "training_summary_steps_lr",
        "Training summary: resumed_from={} steps={} total_step={} parameters={} initial_loss={:.6} final_loss={:.6} val_loss={:?} windows_seen={} unique_windows={} token_passes={} unique_tokens={} params_changed={} checkpoint={} loss_csv={}.loss_curve.csv",
        report.resumed_from,
        report.steps_run,
        report.total_step,
        report.parameter_count,
        report.initial_loss,
        report.final_loss,
        report.final_val_loss,
        report.windows_seen,
        report.unique_windows,
        report.token_passes,
        report.unique_tokens,
        report.params_changed,
        report.checkpoint.display(),
        report.checkpoint.display()
    );
    Ok(())
}

async fn cmd_export(
    checkpoint: &str,
    output: &str,
    allow_attention_mismatch: bool,
    format: &str,
    quant: &str,
    tokenizer: Option<&str>,
    awq_alpha: f32,
    calibration_data: Option<&str>,
    calibration_windows: usize,
    calibration_seq_len: Option<usize>,
) -> anyhow::Result<()> {
    if !awq_alpha.is_finite() || !(0.0..=1.0).contains(&awq_alpha) {
        anyhow::bail!("export: awq_alpha_range: --awq-alpha must be in [0, 1], got {awq_alpha}");
    }
    if awq_alpha > 0.0 && !quant.eq_ignore_ascii_case("ternary") {
        anyhow::bail!("export: awq_requires_ternary: --awq-alpha only applies to --quant ternary");
    }
    if awq_alpha > 0.0 && calibration_data.is_none() {
        anyhow::bail!(
            "export: awq_calibration_missing: --awq-alpha requires --calibration-data <token shard>"
        );
    }
    if awq_alpha == 0.0 && calibration_data.is_some() {
        anyhow::bail!("export: awq_alpha_zero: --calibration-data requires --awq-alpha > 0");
    }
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
            let report = ferrisres::training::export::export_checkpoint_with_options(
                std::path::Path::new(checkpoint),
                std::path::Path::new(output),
                ferrisres::training::export::ExportOptions {
                    allow_attention_mismatch,
                },
            )?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(())
        }
        "gguf" => {
            use ferrisres::training::export_gguf::{
                calibration_saliency_from_checkpoint, export_checkpoint_gguf,
                export_checkpoint_ternary, export_checkpoint_ternary_with_awq,
                read_tokenizer_metadata, GgufQuant,
            };
            let quant = GgufQuant::parse(quant)?;
            let tokenizer_meta = match tokenizer {
                Some(path) => Some(read_tokenizer_metadata(std::path::Path::new(path))?),
                None => None,
            };
            let report = match quant {
                GgufQuant::Ternary => {
                    if let Some(data) = calibration_data {
                        let saliency = calibration_saliency_from_checkpoint(
                            std::path::Path::new(checkpoint),
                            std::path::Path::new(data),
                            calibration_windows,
                            calibration_seq_len,
                        )?;
                        export_checkpoint_ternary_with_awq(
                            std::path::Path::new(checkpoint),
                            std::path::Path::new(output),
                            tokenizer_meta.as_ref(),
                            Some(&saliency),
                            awq_alpha,
                        )?
                    } else {
                        export_checkpoint_ternary(
                            std::path::Path::new(checkpoint),
                            std::path::Path::new(output),
                            tokenizer_meta.as_ref(),
                        )?
                    }
                }
                _ => export_checkpoint_gguf(
                    std::path::Path::new(checkpoint),
                    std::path::Path::new(output),
                    quant,
                    tokenizer_meta.as_ref(),
                )?,
            };
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(())
        }
        other => anyhow::bail!(
            "export: format_not_supported: format `{}` is not supported; use `safetensors` or `gguf`",
            other
        ),
    }
}

/// Validate the `convert` request before any model is loaded.
///
/// Kept separate from the I/O so the CLI tests can cover the three named
/// refusals (`--visits 0`, missing input, existing output) without building a
/// model.
fn validate_convert_request(
    input: &std::path::Path,
    output: &std::path::Path,
    visits: usize,
) -> anyhow::Result<()> {
    anyhow::ensure!(visits > 0, "--visits must be > 0 (got 0)");
    anyhow::ensure!(input.exists(), "input {} does not exist", input.display());
    anyhow::ensure!(
        !output.exists(),
        "output {} already exists; refusing to overwrite",
        output.display()
    );
    Ok(())
}

/// Parse a `START..END` loop-range spec into `(start, end)`.
///
/// Refuses malformed specs, empty ranges, and non-numeric bounds by name so
/// `convert` fails before loading the source model.
/// Parse `--loop-schedule`: comma separated `START..END[@VISITS]` segments.
/// A segment without `@VISITS` runs the global `--visits` times.
fn parse_loop_schedule(spec: &str) -> anyhow::Result<Vec<(usize, usize, Option<usize>)>> {
    let mut out = Vec::new();
    for part in spec.split(',') {
        let part = part.trim();
        anyhow::ensure!(
            !part.is_empty(),
            "--loop-schedule has an empty segment in {}",
            spec
        );
        let (range_s, visits_s) = match part.split_once('@') {
            Some((r, v)) => (r, Some(v)),
            None => (part, None),
        };
        let (start_s, end_s) = range_s.split_once("..").ok_or_else(|| {
            anyhow::anyhow!(
                "--loop-schedule expects START..END[@VISITS] segments, got {}",
                part
            )
        })?;
        let start: usize = start_s.trim().parse().map_err(|_| {
            anyhow::anyhow!(
                "--loop-schedule start must be a number, got {}",
                start_s.trim()
            )
        })?;
        let end: usize = end_s.trim().parse().map_err(|_| {
            anyhow::anyhow!("--loop-schedule end must be a number, got {}", end_s.trim())
        })?;
        anyhow::ensure!(
            end > start,
            "--loop-schedule {}..{} is empty (end must be > start)",
            start,
            end
        );
        let visits = match visits_s {
            Some(v) => {
                let n: usize = v.trim().parse().map_err(|_| {
                    anyhow::anyhow!("--loop-schedule visits must be a number, got {}", v.trim())
                })?;
                anyhow::ensure!(n > 0, "--loop-schedule visits must be > 0, got {}", n);
                Some(n)
            }
            None => None,
        };
        out.push((start, end, visits));
    }
    anyhow::ensure!(
        !out.is_empty(),
        "--loop-schedule needs at least one segment"
    );
    Ok(out)
}

fn parse_loop_range(spec: &str) -> anyhow::Result<(usize, usize)> {
    let (start_s, end_s) = spec.split_once("..").ok_or_else(|| {
        anyhow::anyhow!("--loop-range expects START..END (e.g. 2..6), got {}", spec)
    })?;
    let start: usize = start_s.trim().parse().map_err(|_| {
        anyhow::anyhow!(
            "--loop-range start must be a number, got {}",
            start_s.trim()
        )
    })?;
    let end: usize = end_s
        .trim()
        .parse()
        .map_err(|_| anyhow::anyhow!("--loop-range end must be a number, got {}", end_s.trim()))?;
    anyhow::ensure!(
        end > start,
        "--loop-range {}..{} is empty (end must be > start)",
        start,
        end
    );
    Ok((start, end))
}

/// First four bytes are the GGUF magic.
fn has_gguf_magic(path: &std::path::Path) -> bool {
    use std::io::Read;
    let Ok(mut file) = std::fs::File::open(path) else {
        return false;
    };
    let mut magic = [0u8; 4];
    file.read_exact(&mut magic).is_ok() && &magic == b"GGUF"
}

/// Context length to record in the converted checkpoint.
///
/// `--max-seq` wins; a source GGUF that records `ferrisres.context_length`
/// supplies it next; everything else (a `.safetensors` export carries no
/// context length) defaults to 2048.
fn convert_max_seq(
    input: &std::path::Path,
    is_gguf: bool,
    requested: Option<usize>,
) -> anyhow::Result<usize> {
    if let Some(value) = requested {
        anyhow::ensure!(value > 0, "--max-seq must be > 0 (got 0)");
        return Ok(value);
    }
    if is_gguf {
        if let Ok(gguf) = ferrisres::model::gguf::load_gguf(input) {
            if let Some(context) = gguf.metadata_u32("ferrisres.context_length") {
                if context > 0 {
                    return Ok(context as usize);
                }
            }
        }
    }
    Ok(2048)
}

/// The exact `train --resume` invocation that reproduces a converted
/// checkpoint's config. `--seq-len` must equal the recorded `max_seq` because
/// the trainer builds `F32Config.max_seq` from it and refuses a mismatch.
fn convert_resume_hint(
    output: &std::path::Path,
    cfg: &ferrisres::training::f32_trainer::F32Config,
) -> String {
    format!(
        "ferrisres train --resume {} --data <corpus> --seq-len {} --visits {} \
         --hidden-dim {} --num-blocks 1 --block-size {} --heads {} --kv-heads {} \
         --head-dim {} --intermediate {} --vocab {}{}",
        output.display(),
        cfg.max_seq,
        cfg.visits,
        cfg.hidden,
        cfg.num_layers,
        cfg.num_heads,
        cfg.num_kv_heads,
        cfg.head_dim,
        cfg.intermediate,
        cfg.vocab,
        if cfg.tie_embeddings {
            " --tie-embeddings"
        } else {
            ""
        }
    )
}

/// `ferrisres convert`: map a loaded model into the native f32 structure and
/// write it as an `FRTRAIN1` checkpoint with the requested looped depth.
fn cmd_convert(
    input: &str,
    output: &str,
    visits: usize,
    loop_range: Option<&str>,
    config_name: &str,
    config_path: Option<&str>,
    max_seq: Option<usize>,
) -> anyhow::Result<()> {
    use ferrisres::training::loop_conversion;

    let input_path = std::path::Path::new(input);
    let output_path = std::path::Path::new(output);
    validate_convert_request(input_path, output_path, visits)?;
    let parsed_loop_range = match loop_range {
        None => None,
        Some(spec) => Some(parse_loop_range(spec)?),
    };

    let is_gguf = input_path
        .extension()
        .and_then(|ext| ext.to_str())
        .map(|ext| ext.eq_ignore_ascii_case("gguf"))
        .unwrap_or(false)
        || has_gguf_magic(input_path);

    let model = if is_gguf {
        info!(
            event = "convert_loading_gguf",
            path = %input_path.display(),
            "Loading GGUF into the native structure"
        );
        ferrisres::training::export_gguf::load_gguf_model(input_path)
            .map_err(|error| anyhow::anyhow!("convert: {}", error))?
    } else if input_path
        .extension()
        .and_then(|ext| ext.to_str())
        .map(|ext| ext.eq_ignore_ascii_case("safetensors"))
        .unwrap_or(false)
    {
        if let Some(prefix) = native_checkpoint_prefix(input_path) {
            info!(
                event = "convert_loading_native_safetensors",
                path = %input_path.display(),
                "Loading native FerrisRes safetensors checkpoint"
            );
            ferrisres::model::checkpoint::load_model(&prefix.to_string_lossy())
                .map_err(|error| anyhow::anyhow!("convert: {}", error))?
        } else {
            let gemma_config = if let Some(path) = config_path {
                info!(event = "loading_config", "Loading config from {}", path);
                ModelConfig::from_config_file(std::path::Path::new(path))
                    .map_err(|error| anyhow::anyhow!("Config load failed: {}", error))?
            } else {
                resolve_model_config(config_name)?
            };
            info!(
                event = "convert_loading_safetensors",
                path = %input_path.display(),
                "Loading safetensors into the native structure"
            );
            let mmaped = ferrisres::model::safetensors::MmapedSafetensors::open(input_path)
                .map_err(|error| anyhow::anyhow!("mmap failed: {:?}", error))?;
            let mapped = model_mapper::MappedModel::from_mmap(gemma_config, &mmaped)
                .map_err(|error| anyhow::anyhow!("safetensors load failed: {}", error))?;
            ferrisres::model::cpu_block_attn_res::mapped_model_to_block_attnres(&mapped)
        }
    } else {
        anyhow::bail!(
            "convert: input_format: --input must be a FerrisRes-native .gguf or a .safetensors model, got {}",
            input
        );
    };

    let max_seq = convert_max_seq(input_path, is_gguf, max_seq)?;
    let written = loop_conversion::write_converted_checkpoint_with_loop_range(
        &model,
        output_path,
        visits,
        max_seq,
        parsed_loop_range,
    )
    .map_err(|error| anyhow::anyhow!("{}", error))?;

    match parsed_loop_range {
        Some((start, end)) => println!(
            "wrote {} (loop_range={}..{}, visits={}, stored_layers={}, parameters={})",
            output_path.display(),
            start,
            end,
            visits,
            written.num_layers,
            written.param_count()
        ),
        None => println!(
            "wrote {} (visits={}, stored_layers={}, parameters={})",
            output_path.display(),
            written.visits,
            written.num_layers,
            written.param_count()
        ),
    }
    if model.block_config.boundary_layers.is_empty() {
        println!(
            "resume with: {}",
            convert_resume_hint(output_path, &written)
        );
    } else {
        println!(
            "note: this checkpoint keeps {} Block AttnRes boundaries; `train --resume` \
             currently refuses block-boundary checkpoints, so only `infer` can run it \
             until that training path is fixed",
            model.block_config.boundary_layers.len()
        );
    }
    Ok(())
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

/// Sampling knobs shared by the inference paths.
///
/// The order the logit processor applies them in is fixed: penalties, then
/// temperature, then top-k, then top-p, then sample. A preset only fills the
/// defaults; an explicit flag always wins.
#[derive(Debug, Clone, Default)]
struct SamplingArgs {
    top_p: f32,
    top_k: usize,
    repetition_penalty: f32,
    frequency_penalty: f32,
    presence_penalty: f32,
    repetition_window: usize,
    preset: Option<String>,
    seed: Option<u64>,
}

impl SamplingArgs {
    /// Build the logit-processor config: the preset first, then every flag
    /// whose value differs from the neutral default.
    fn to_logit_config(
        &self,
        temperature: f32,
    ) -> anyhow::Result<ferrisres::inference::LogitProcessorConfig> {
        use ferrisres::inference::LogitProcessorConfig;
        let mut cfg = match self.preset.as_deref() {
            None => LogitProcessorConfig::default(),
            Some("greedy") => LogitProcessorConfig::greedy(),
            Some("creative") => LogitProcessorConfig::creative(),
            Some("precise") => LogitProcessorConfig::precise(),
            Some(other) => anyhow::bail!(
                "unknown --sampling-preset {:?}; expected greedy, creative or precise",
                other
            ),
        };
        cfg.temperature = temperature;
        if self.top_p != 1.0 {
            cfg.top_p = self.top_p;
        }
        if self.top_k != 0 {
            cfg.top_k = self.top_k;
        }
        if self.repetition_penalty != 1.0 {
            cfg.repetition_penalty = self.repetition_penalty;
        }
        if self.frequency_penalty != 0.0 {
            cfg.frequency_penalty = self.frequency_penalty;
        }
        if self.presence_penalty != 0.0 {
            cfg.presence_penalty = self.presence_penalty;
        }
        if self.repetition_window != 0 {
            cfg.repetition_window = self.repetition_window;
        }
        cfg.seed = self.seed;
        Ok(cfg)
    }
}

/// Resolve `--engine` / `--kv-cache`, fail loudly on candidates that cannot
/// back exact decode, and warn when a lossy backend is selected explicitly.
fn resolve_engine(
    preset: EnginePreset,
    explicit: Option<KvCacheKind>,
) -> anyhow::Result<EngineConfig> {
    let cfg = EngineConfig::resolve(preset, explicit);
    match cfg.kv_cache.status() {
        KvCacheStatus::Unsupported(reason) => {
            anyhow::bail!(
                "--kv-cache {} is unsupported for exact decode: {}",
                cfg.kv_cache.as_str(),
                reason
            );
        }
        KvCacheStatus::Approximate(reason) => {
            warn!(
                event = "kv_cache_lossy",
                backend = cfg.kv_cache.as_str(),
                reason,
                "Selected a lossy KV-cache backend; outputs may diverge from dense"
            );
        }
        KvCacheStatus::Exact => {}
    }
    info!(
        event = "engine_resolved",
        preset = preset.as_str(),
        kv_cache = cfg.kv_cache.as_str(),
        explicit = cfg.kv_cache_from_flag,
        "Resolved engine configuration"
    );
    Ok(cfg)
}

/// Dedicated Qwen4-Exp inference path. Blocking CPU work is wrapped in
/// `spawn_blocking` by the caller context being a single-threaded CLI command.
async fn run_qwen4_infer(
    model_path: &str,
    prompt: &str,
    max_tokens: usize,
    temperature: f64,
    sampling: &SamplingArgs,
    stop_sequences: &[String],
    threads: usize,
) -> anyhow::Result<()> {
    use std::io::Write as _;
    use std::time::Instant;

    let n_threads = if threads == 0 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    } else {
        threads
    };
    ferrisres::model::qwen4_model::init_threads(n_threads);

    let load_start = Instant::now();
    let mut model =
        ferrisres::model::qwen4_model::Qwen4ExpModel::load(std::path::Path::new(model_path))?;
    let tokenizer = ferrisres::model::qwen4_tokenizer::Qwen4Tokenizer::from_gguf(
        std::path::Path::new(model_path),
    )?;
    tracing::info!(
        event = "qwen4_loaded",
        path = model_path,
        vocab = tokenizer.vocab_size(),
        load_s = load_start.elapsed().as_secs_f64(),
        "Qwen4 model loaded"
    );

    let prompt_ids = tokenizer.encode(prompt);
    if prompt_ids.is_empty() {
        anyhow::bail!("tokenizer produced no tokens for the prompt");
    }
    eprintln!(
        "qwen4: prompt_tokens={} load={:.2}s",
        prompt_ids.len(),
        load_start.elapsed().as_secs_f64()
    );

    let prefill_start = Instant::now();
    let mut logits = model.prefill(&prompt_ids)?;
    let prefill_s = prefill_start.elapsed().as_secs_f64();
    eprintln!(
        "qwen4: prefill {:.2}s ({:.2} tok/s)",
        prefill_s,
        prompt_ids.len() as f64 / prefill_s.max(1e-9)
    );

    let gen_start = Instant::now();
    let mut generated: Vec<u32> = Vec::new();
    let mut stop_hit = false;
    for _ in 0..max_tokens {
        let next = if temperature <= 0.0 || sampling.preset.as_deref() == Some("greedy") {
            (ferrisres::inference::sampling::sample_argmax(&logits) as u32)
        } else {
            let mut l = logits.clone();
            for v in &mut l {
                *v /= temperature as f32;
            }
            if sampling.top_k > 0 {
                (ferrisres::inference::sampling::sample_top_k(&mut l, sampling.top_k) as u32)
            } else if sampling.top_p > 0.0 && sampling.top_p < 1.0 {
                (ferrisres::inference::sampling::sample_top_p(&mut l, sampling.top_p) as u32)
            } else {
                (ferrisres::inference::sampling::sample_argmax(&l) as u32)
            }
        };
        if tokenizer.is_eos(next) {
            break;
        }
        generated.push(next);
        let text = tokenizer.decode(&generated);
        if stop_sequences
            .iter()
            .filter(|s| !s.is_empty())
            .any(|s| text.contains(s.as_str()))
        {
            stop_hit = true;
            break;
        }
        logits = model.step(next)?;
    }
    let gen_s = gen_start.elapsed().as_secs_f64();
    let mut text = tokenizer.decode(&generated);
    for stop in stop_sequences {
        if !stop.is_empty() {
            if let Some(pos) = text.find(stop) {
                text.truncate(pos);
                stop_hit = true;
            }
        }
    }
    print!("{}", text);
    let _ = std::io::stdout().flush();
    if !text.ends_with('\n') {
        println!();
    }

    let rss_kb = std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmHWM:"))
                .and_then(|l| l.split_whitespace().nth(1).map(|v| v.to_string()))
        })
        .unwrap_or_else(|| "?".into());
    eprintln!(
        "qwen4: generated={} decode={:.2}s ({:.2} tok/s) peak_rss={} MiB stop={}",
        generated.len(),
        gen_s,
        generated.len() as f64 / gen_s.max(1e-9),
        rss_kb
            .parse::<f64>()
            .map(|kb| (kb / 1024.0).round())
            .unwrap_or(0.0),
        stop_hit
    );
    Ok(())
}

/// Load paragraphs from `rag_file` into a `RagStore`, retrieve the top matches
/// for `prompt` via sparse TF-IDF search, and return the formatted RAG prompt.
/// No file means the prompt is returned unchanged.
fn apply_rag_context(
    prompt: &str,
    rag_file: Option<&str>,
    top_k: usize,
    max_context_tokens: Option<usize>,
) -> anyhow::Result<String> {
    let Some(path) = rag_file else {
        return Ok(prompt.to_string());
    };
    let text = std::fs::read_to_string(path)
        .map_err(|e| anyhow::anyhow!("failed to read --rag-file '{}': {}", path, e))?;
    let k = top_k.max(1);
    let mut store =
        ferrisres::inference::rag::RagStore::new(ferrisres::inference::rag::RagConfig {
            top_k: k,
            min_score: 0.0,
            ..Default::default()
        });
    let mut count = 0usize;
    for paragraph in text.split("\n\n") {
        let content = paragraph.trim();
        if content.is_empty() {
            continue;
        }
        store.add_document(ferrisres::inference::rag::Document::new(
            format!("doc-{}", count),
            content,
        ));
        count += 1;
    }
    let retrieved = store.sparse_search(prompt, k);
    if retrieved.is_empty() {
        eprintln!(
            "rag: no matching documents in {} ({} paragraphs)",
            path, count
        );
        return Ok(prompt.to_string());
    }
    for r in &retrieved {
        eprintln!(
            "rag: retrieved {} score={:.4} ({} chars)",
            r.document.id,
            r.score,
            r.document.content.len()
        );
    }
    // Enforce context budget: truncate retrieved context so total tokens stay
    // within max_context_tokens (using char-based token estimate ~4 chars/token).
    let max_chars = match max_context_tokens {
        Some(n) => n.saturating_mul(4),
        None => 2048_usize.saturating_mul(4),
    };
    Ok(store.build_rag_prompt_limited(prompt, &retrieved, max_chars))
}

/// Dedicated NemoChonk inference path (GGUF).
///
/// Loads the nemochonk model from GGUF, embeds + runs forward through all blocks,
/// projects the final hidden state through `output.weight` to get logits, and
/// decodes greedily or with temperature sampling.
async fn run_nemochonk_infer(
    model_path: &str,
    prompt: &str,
    max_tokens: usize,
    temperature: f64,
    sampling: &SamplingArgs,
    stop_sequences: &[String],
    threads: usize,
    nested_model_path: Option<&str>,
    nested_config: Option<&str>,
    nested_alpha: f32,
    nested_learn_file: Option<&str>,
    nested_learn_tokens: usize,
    nested_adapter_out: Option<&str>,
    nested_adapter_in: Option<&str>,
    nested_alpha_candidates: Option<&str>,
    nested_subsumption_test: bool,
) -> anyhow::Result<()> {
    use std::io::Write as _;
    use std::time::Instant;

    let n_threads = if threads == 0 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    } else {
        threads
    };
    rayon::ThreadPoolBuilder::new()
        .num_threads(n_threads)
        .build()
        .expect("rayon pool");

    let load_start = Instant::now();
    let mut model =
        ferrisres::model::nemochonk_model::NemoChonkModel::load(std::path::Path::new(model_path))?;

    // Tokenizer: nemochonk GGUF files carry standard GGUF tokenizer metadata
    // (tekken-num3 BPE). GgufTokenizer implements it from the GGUF header.
    let tokenizer = ferrisres::model::gguf_tokenizer::GgufTokenizer::from_path(
        std::path::Path::new(model_path),
    )?;

    // Optional nested (swappable) model, blended into HC stream 0 via alpha.
    if let Some(nested_path) = nested_model_path {
        let preset = nested_config.ok_or_else(|| {
            anyhow::anyhow!(
                "--nested-config is required with --nested-model-path (e.g. minicpm5-1b)"
            )
        })?;
        let nested_start = Instant::now();
        let nested = ferrisres::model::nested::MappedNestedModel::from_gguf(nested_path, preset)?;
        let nested_dim = ferrisres::model::nested::NestedModel::dim(&nested);
        model = model.with_nested(Box::new(nested), nested_alpha)?;
        tracing::info!(
            event = "nemochonk_nested_loaded",
            path = nested_path,
            config = preset,
            nested_dim = nested_dim,
            host_embd = model.cfg.n_embd,
            alpha = model.nested_alpha(),
            load_s = nested_start.elapsed().as_secs_f64(),
            "Nested model loaded and attached"
        );
        eprintln!(
            "nemochonk: nested={} cfg={} dim={} host_embd={} alpha={:.2} load={:.2}s",
            nested_path,
            preset,
            nested_dim,
            model.cfg.n_embd,
            model.nested_alpha(),
            nested_start.elapsed().as_secs_f64()
        );

        if let Some(adapter_in) = nested_adapter_in {
            let adapter = ferrisres::model::nested::NestedAdapter::read_from(
                std::path::Path::new(adapter_in),
            )?;
            model.apply_nested_adapter(&adapter)?;
            eprintln!(
                "nemochonk: loaded nested adapter={} alpha={:.3} projection={}x{}",
                adapter_in,
                model.nested_alpha(),
                adapter.host_embd,
                adapter.nested_dim
            );
        }

        if let Some(learn_file) = nested_learn_file {
            let learn_text = std::fs::read_to_string(learn_file).map_err(|e| {
                anyhow::anyhow!("failed to read --nested-learn-file '{}': {}", learn_file, e)
            })?;
            let mut learn_ids = tokenizer.encode(&learn_text);
            if learn_ids.len() > nested_learn_tokens {
                learn_ids.truncate(nested_learn_tokens);
            }
            if learn_ids.len() < 2 {
                anyhow::bail!(
                    "--nested-learn-file produced {} host tokens (need at least 2)",
                    learn_ids.len()
                );
            }
            eprintln!(
                "nemochonk: calibrating nested projection/alpha on {} tokens from {}",
                learn_ids.len(),
                learn_file
            );
            let alphas: Vec<f32> = match nested_alpha_candidates {
                Some(raw) => {
                    let mut parsed = Vec::new();
                    for part in raw.split(',') {
                        let part = part.trim();
                        if part.is_empty() {
                            continue;
                        }
                        parsed.push(part.parse::<f32>().map_err(|e| {
                            anyhow::anyhow!(
                                "invalid --nested-alpha-candidates value '{}': {}",
                                part,
                                e
                            )
                        })?);
                    }
                    parsed
                }
                None => vec![0.005, 0.01, 0.02, 0.05, 0.1, 0.2],
            };
            if alphas.is_empty() {
                anyhow::bail!("--nested-alpha-candidates produced no candidates");
            }
            let cal_start = Instant::now();
            let report = model.calibrate_nested(&learn_ids, &alphas)?;
            eprintln!(
                "nemochonk: calibrated in {:.2}s alpha={:.3} host_only_nll={:.4} candidates={:?}",
                cal_start.elapsed().as_secs_f64(),
                report.alpha,
                report.host_only_nll,
                report.candidate_nlls
            );
            if let Some(out) = nested_adapter_out {
                let adapter = model.nested_adapter()?;
                adapter.write_to(std::path::Path::new(out))?;
                eprintln!(
                    "nemochonk: saved nested adapter to {} (alpha={:.3}, {} values)",
                    out,
                    adapter.alpha,
                    adapter.projection.len()
                );
            }
            if nested_subsumption_test {
                let rep = model.subsumption_test(&learn_ids, report.alpha)?;
                eprintln!(
                    "nemochonk: subsumption test host_only_nll={:.4} calibrated_nll={:.4} drop={:.4} alpha={:.3} tokens={}",
                    rep.host_only_nll,
                    rep.calibrated_nll,
                    rep.subsumption_drop,
                    rep.alpha,
                    rep.tokens
                );
            }
        }
    }
    let vocab_size = model.cfg.vocab_size.unwrap_or(0);
    tracing::info!(
        event = "nemochonk_loaded",
        path = model_path,
        n_embd = model.cfg.n_embd,
        n_layer_all = model.cfg.n_layer_all,
        vocab_size = vocab_size,
        load_s = load_start.elapsed().as_secs_f64(),
        "NemoChonk model loaded"
    );
    eprintln!(
        "nemochonk: prompt_tokens={} load={:.2}s vocab={}",
        0,
        load_start.elapsed().as_secs_f64(),
        tokenizer.vocab_size()
    );

    let prompt_ids = tokenizer.encode(prompt);
    if prompt_ids.is_empty() {
        anyhow::bail!("tokenizer produced no tokens for the prompt");
    }
    eprintln!(
        "nemochonk: prompt_tokens={} load={:.2}s",
        prompt_ids.len(),
        load_start.elapsed().as_secs_f64()
    );

    let mut generated: Vec<u32> = Vec::new();
    let mut all_ids = prompt_ids.clone();
    let mut stop_hit = false;
    let mut decoded_text = String::new();
    let mut cache = model.new_cache()?;

    let gen_start = Instant::now();
    for step in 0..max_tokens {
        let prefill_start = Instant::now();
        // Prefill the prompt once, then feed only the newly sampled token on
        // subsequent steps. The cache carries GDP recurrent state and MQA K/V
        // (plus the nested model's own KV cache).
        let new_ids: &[u32] = if step == 0 {
            &prompt_ids
        } else {
            &all_ids[all_ids.len() - 1..]
        };
        let logits = model.forward_logits_cached(new_ids, &mut cache)?;
        let prefill_s = prefill_start.elapsed().as_secs_f64();

        let next = if temperature <= 0.0 || sampling.preset.as_deref() == Some("greedy") {
            (ferrisres::inference::sampling::sample_argmax(&logits) as u32)
        } else {
            let mut l = logits.clone();
            for v in &mut l {
                *v /= temperature as f32;
            }
            if sampling.top_k > 0 {
                (ferrisres::inference::sampling::sample_top_k(&mut l, sampling.top_k) as u32)
            } else if sampling.top_p > 0.0 && sampling.top_p < 1.0 {
                (ferrisres::inference::sampling::sample_top_p(&mut l, sampling.top_p) as u32)
            } else {
                (ferrisres::inference::sampling::sample_argmax(&l) as u32)
            }
        };

        if tokenizer.eos_id == Some(next) {
            break;
        }
        generated.push(next);
        all_ids.push(next);
        decoded_text = tokenizer.decode(&generated);

        if stop_sequences
            .iter()
            .filter(|s| !s.is_empty())
            .any(|s| decoded_text.contains(s.as_str()))
        {
            stop_hit = true;
            break;
        }

        eprint!(
            "\rnemochonk: step {} tok={} prefill={:.2}s",
            step + 1,
            next,
            prefill_s.max(1e-9)
        );
    }
    let gen_s = gen_start.elapsed().as_secs_f64();
    eprintln!();

    let text = decoded_text;
    let mut trimmed = text.as_str();
    for stop in stop_sequences {
        if !stop.is_empty() {
            if let Some(pos) = text.find(stop) {
                trimmed = &text[..pos];
                stop_hit = true;
            }
        }
    }
    print!("{}", trimmed);
    let _ = std::io::stdout().flush();
    if !trimmed.ends_with('\n') {
        println!();
    }

    let rss_kb = std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmHWM:"))
                .and_then(|l| l.split_whitespace().nth(1).map(|v| v.to_string()))
        })
        .unwrap_or_else(|| "?".into());
    eprintln!(
        "nemochonk: generated={} decode={:.2}s ({:.2} tok/s) peak_rss={} MiB stop={}",
        generated.len(),
        gen_s,
        generated.len() as f64 / gen_s.max(1e-9),
        rss_kb
            .parse::<f64>()
            .map(|kb| (kb / 1024.0).round())
            .unwrap_or(0.0),
        stop_hit
    );
    Ok(())
}

/// Build the text `infer` sends to the tokenizer.
///
/// An explicit system prompt replaces the default British English persona. The
/// persona is added only when the caller gave no system prompt, and only once:
/// the agentic tool path, the named chat templates and the plain path all go
/// through this function.
fn build_infer_prompt(
    prompt: &str,
    template: Option<&str>,
    tools: Option<&serde_json::Value>,
    system_prompt: Option<&str>,
    no_default_persona: bool,
    agent: Option<&ferrisres::training::Identity>,
    principal: Option<&ferrisres::training::Identity>,
) -> String {
    use ferrisres::inference::persona;
    use ferrisres::training::{ChatTemplate, Message, TrainingExample};

    let system = persona::effective_system_prompt(system_prompt, !no_default_persona);

    if let Some(tools) = tools {
        let mut messages = Vec::new();
        if let Some(system) = system {
            messages.push(Message::new("system", system));
        }
        messages.push(Message::new("user", prompt));
        let example = TrainingExample::Chat {
            messages,
            tools: Some(tools.clone()),
            reasoning: None,
            agent: agent.cloned(),
            principal: principal.cloned(),
            source: None,
            licence: None,
            redacted: None,
        };
        return example.render(ChatTemplate::Agentic);
    }

    // Plain and templated prompts have no `<system>`/`<user>` spans, so the
    // identity speaks its line as the first utterance. It is never dropped
    // silently: a supplied identity always reaches the prompt.
    let system_with_identity = match (agent, system) {
        (Some(agent), Some(system)) => Some(ferrisres::training::speaker_line(agent, system)),
        (Some(agent), None) => Some(ferrisres::training::speaker_line(agent, "")),
        (None, Some(system)) => Some(system.to_string()),
        (None, None) => None,
    };
    let prompt_with_identity = match principal {
        Some(principal) => ferrisres::training::speaker_line(principal, prompt),
        None => prompt.to_string(),
    };

    if let Some(template_name) = template {
        if let Some(format) = ferrisres::TemplateFormat::from_name(template_name) {
            return persona::render_templated_prompt(
                &prompt_with_identity,
                format,
                system_with_identity.as_deref(),
            );
        }
        info!(
            event = "unknown_template",
            "Unknown template '{}', using the plain prompt", template_name
        );
    }

    persona::render_plain_prompt(&prompt_with_identity, system_with_identity.as_deref())
}

/// Resolve `--principal` and `--agent`.
///
/// A supplied `--agent` always wins. When it is absent and `--principal` names
/// a project, the agent defaults to `ferrisres!service@<project>`. With neither
/// flag there is no identity line, which is the v1-compatible shape; the
/// renderer still emits `<system>`/`<user>` (see the v2 contract).
fn resolve_identities(
    principal: Option<&str>,
    agent: Option<&str>,
) -> anyhow::Result<(
    Option<ferrisres::training::Identity>,
    Option<ferrisres::training::Identity>,
)> {
    use ferrisres::training::Identity;

    let principal = principal
        .map(Identity::parse)
        .transpose()
        .map_err(|e| anyhow::anyhow!("--principal: {e}"))?;
    let agent = match agent {
        Some(raw) => Some(Identity::parse(raw).map_err(|e| anyhow::anyhow!("--agent: {e}"))?),
        None => principal
            .as_ref()
            .map(|principal| Identity::default_agent(principal.project()))
            .transpose()
            .map_err(|e| anyhow::anyhow!("--agent default: {e}"))?,
    };
    Ok((agent, principal))
}

/// Compose the `<system>` span body used by the tool-prefix cache.
///
/// The cache hashes and renders this body; the agentic renderer builds the
/// same bytes from the identity and persona separately. Keep the two in one
/// place so a prefix hit can never describe a different prompt.
fn tool_system_body(
    system: Option<&str>,
    agent: Option<&ferrisres::training::Identity>,
) -> Option<String> {
    match (system, agent) {
        (Some(system), Some(agent)) => Some(ferrisres::training::speaker_line(agent, system)),
        (Some(system), None) => Some(system.to_string()),
        (None, Some(agent)) => Some(ferrisres::training::speaker_line(agent, "")),
        (None, None) => None,
    }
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
    use ferrisres::inference::speculative::{NgramModConfig, NgramModPool, SpeculativeConfig};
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
            ngram_mod.validate().map_err(|e| anyhow::anyhow!("{}", e))?;
            let pool = if shared_pool {
                let pool = NgramModPool::new(table_bits).map_err(|e| anyhow::anyhow!("{}", e))?;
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

/// Resolve the Armor layer for a production start.
///
/// `--armor-weights` wins over `[armor] l1_weights` in `armor.toml`. L1 is
/// enabled when a path is configured or when `[l1] enabled = true`. Enabled
/// without a path is a startup error; no effective L1 path keeps L1 off and
/// logs it.
fn resolve_armor_layer(
    armor: bool,
    armor_weights: Option<String>,
) -> anyhow::Result<Option<ferrisres::ArmorLayer>> {
    if !armor {
        return Ok(None);
    }
    info!(event = "armor_enabled", "FerrisRes Armor security enabled");
    let file_cfg = ferrisres::ArmorFileConfig::load_if_exists(std::path::Path::new("armor.toml"))
        .map_err(|e| anyhow::anyhow!("failed to read armor.toml: {e}"))?;
    let weights = armor_weights
        .map(std::path::PathBuf::from)
        .or_else(|| file_cfg.l1_weights.clone().map(std::path::PathBuf::from));
    let l1_enabled = file_cfg.l1_enabled.unwrap_or(false) || weights.is_some();
    if l1_enabled && weights.is_none() {
        anyhow::bail!(
            "L1 is enabled in armor.toml but no weights path is configured; \
             set --armor-weights or [armor] l1_weights \
             (see docs/tasks/armor-l1-enablement.md)"
        );
    }
    if !l1_enabled {
        info!(
            event = "armor_l1_disabled",
            "Armor L1 disabled: no weights path configured; L0/L2/L3 only"
        );
    }
    let config = ferrisres::ArmorConfig {
        l1_enabled,
        l1_threshold: file_cfg.l1_threshold.unwrap_or(0.7),
        ..Default::default()
    };
    let layer = ferrisres::ArmorLayer::try_with_config(config, weights.as_deref())
        .map_err(|e| anyhow::anyhow!("refusing to start Armor: {e}"))?;
    Ok(Some(layer))
}

async fn cmd_infer(
    model_path: Option<String>,
    config_name: String,
    config_path: Option<String>,
    model_definition: Option<String>,
    model_format: String,
    tokenizer_path: Option<String>,
    nested_model_path: Option<String>,
    nested_config: Option<String>,
    nested_alpha: f32,
    loop_visits: usize,
    loop_plan: Option<String>,
    rag_file: Option<String>,
    rag_top_k: usize,
    rag_max_context_tokens: usize,
    nested_learn_file: Option<String>,
    nested_learn_tokens: usize,
    nested_adapter_out: Option<String>,
    nested_adapter_in: Option<String>,
    nested_alpha_candidates: Option<String>,
    nested_subsumption_test: bool,
    device: String,
    hidden_dim: usize,
    num_blocks: usize,
    block_size: usize,
    prompt: String,
    max_tokens: usize,
    temperature: f64,
    sampling: SamplingArgs,
    template: Option<String>,
    tools: Option<String>,
    system_prompt: Option<String>,
    no_default_persona: bool,
    principal: Option<String>,
    agent: Option<String>,
    yarn_scale: Option<f32>,
    image: Option<String>,
    armor: bool,
    armor_weights: Option<String>,
    cognitive: bool,
    concepts_path: Option<String>,
    persist_kv: bool,
    kv_path: Option<String>,
    prefix_cache: Option<String>,
    cache_budget_bytes: usize,
    kv_cache: Option<KvCacheKind>,
    engine: EnginePreset,
    mtp: bool,
    mtp_draft_tokens: usize,
    student: bool,
    moe_experts: usize,
    lora_path: Option<String>,
    sparse_overlay: Option<String>,
    visits: Option<usize>,
    kv_sharing: KvSharingArg,
    local_window: usize,
    stop_sequences: Vec<String>,
    threads: usize,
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
    if model_definition.is_some() && model_path.is_none() {
        anyhow::bail!("--model-definition requires --model-path");
    }

    let (agent, principal) = resolve_identities(principal.as_deref(), agent.as_deref())?;
    if let (Some(agent), Some(principal)) = (agent.as_ref(), principal.as_ref()) {
        info!(
            event = "principal_identity",
            agent = %agent.render(),
            principal = %principal.render(),
            "Rendering identity lines on the system and user turns"
        );
    }

    let engine_cfg = resolve_engine(engine, kv_cache)?;

    // Initialize Armor if enabled. L1 is only loaded when a weights path is
    // configured; an enabled L1 without weights refuses to start.
    let mut armor_layer = resolve_armor_layer(armor, armor_weights)?;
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

    // Optional RAG context: retrieve matching paragraphs with the existing
    // RagStore sparse index and prepend them before persona/template rendering.
    let prompt = apply_rag_context(
        &prompt,
        rag_file.as_deref(),
        rag_top_k,
        Some(rag_max_context_tokens),
    )?;

    // Qwen4-Exp dedicated CPU path (GGUF). Kept separate from MiniCPM5 and
    // the generic teacher path so those stay untouched.
    if let Some(ref path) = model_path {
        if config_name.eq_ignore_ascii_case("qwen4-35b-a3b")
            || config_name.eq_ignore_ascii_case("qwen4exp")
            || config_name.eq_ignore_ascii_case("qwen4")
        {
            // The Qwen4 path has never applied a chat template; add only the
            // persona (or an explicit system prompt) so its prompt shape is
            // otherwise unchanged.
            let persona_prompt = build_infer_prompt(
                &prompt,
                None,
                None,
                system_prompt.as_deref(),
                no_default_persona,
                agent.as_ref(),
                principal.as_ref(),
            );
            return run_qwen4_infer(
                path,
                &persona_prompt,
                max_tokens,
                temperature,
                &sampling,
                &stop_sequences,
                threads,
            )
            .await;
        }

        if config_name.eq_ignore_ascii_case("nemochonk") {
            // NemoChonk dedicated CPU path: model dims come from the GGUF
            // header, so no config preset is needed beyond routing.
            let persona_prompt = build_infer_prompt(
                &prompt,
                None,
                None,
                system_prompt.as_deref(),
                no_default_persona,
                agent.as_ref(),
                principal.as_ref(),
            );
            return run_nemochonk_infer(
                path,
                &persona_prompt,
                max_tokens,
                temperature,
                &sampling,
                &stop_sequences,
                threads,
                nested_model_path.as_deref(),
                nested_config.as_deref(),
                nested_alpha,
                nested_learn_file.as_deref(),
                nested_learn_tokens,
                nested_adapter_out.as_deref(),
                nested_adapter_in.as_deref(),
                nested_alpha_candidates.as_deref(),
                nested_subsumption_test,
            )
            .await;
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

        // Optional canonical tool list for the agentic template. Parsed before
        // tokenisation so the rendered text and the tool-prefix cache agree on
        // the exact bytes.
        let tool_request = tools.as_deref().map(parse_tools_arg).transpose()?;
        let canonical_tool_defs = tool_request
            .as_ref()
            .map(ferrisres::inference::tool_prefix_cache::canonical_tools);
        let effective_template = if canonical_tool_defs.is_some() {
            "agentic".to_string()
        } else {
            template.clone().unwrap_or_default()
        };
        // The prefix cache reconstructs the canonical tool boundary from the
        // same system block the prompt was rendered with, so pass the resolved
        // persona and the agent identity line, not the raw flags. The body is
        // exactly the `<system>` span content the renderer produces.
        let tool_system = tool_system_body(
            ferrisres::inference::persona::effective_system_prompt(
                system_prompt.as_deref(),
                !no_default_persona,
            ),
            agent.as_ref(),
        );
        let tools_value = canonical_tool_defs
            .as_ref()
            .map(|defs| serde_json::Value::Array(defs.clone()));

        // Tokenize. The persona is applied here, once, for every CPU path:
        // native checkpoint, GGUF/teacher, student and plain prompts.
        let formatted_prompt = build_infer_prompt(
            &prompt,
            template.as_deref(),
            tools_value.as_ref(),
            system_prompt.as_deref(),
            no_default_persona,
            agent.as_ref(),
            principal.as_ref(),
        );
        if let Some(defs) = canonical_tool_defs.as_ref() {
            info!(
                event = "applied_template",
                template = "agentic",
                tools = defs.len(),
                prompt_chars = formatted_prompt.len(),
                "Rendered the canonical agentic tool prompt"
            );
        } else if let Some(ref template_name) = template {
            info!(
                event = "applied_template",
                template = template_name,
                prompt_chars = formatted_prompt.len(),
                "Applied chat template"
            );
        }

        // Tokenize — save the tokenizer for decoding later. Stop sequences are
        // resolved to token ids here, while the tokenizer is still owned.
        //
        // `--tokenizer gguf` (or `--tokenizer model.gguf`) uses the GGUF's own
        // tokenizer metadata. With no --tokenizer and --model-format gguf, the
        // tokenizer is read from the model file: this is the Qwen4 path.
        let gguf_source =
            gguf_tokenizer_source(tokenizer_path.as_deref(), Some(path), &model_format);
        let (tokens, decoder, stop_token_sequences, encode_text, tokenizer_base): (
            Vec<u32>,
            Box<dyn Fn(&[u32]) -> String>,
            Vec<Vec<u32>>,
            Box<dyn Fn(&str) -> Vec<u32>>,
            String,
        ) = if let Some(ref source) = gguf_source {
            match ferrisres::model::gguf_tokenizer::GgufTokenizer::from_path(std::path::Path::new(
                source,
            )) {
                Ok(gguf_tok) => {
                    info!(
                        event = "gguf_tokenizer_loaded",
                        pre = %gguf_tok.pre,
                        vocab_size = gguf_tok.vocab_size(),
                        ignore_merges = gguf_tok.ignore_merges,
                        "Loaded GGUF tokenizer"
                    );
                    let base = format!(
                        "gguf-tokenizer-v1:{}:{}",
                        gguf_tok.pre,
                        gguf_tok.vocab_size()
                    );
                    let enc = gguf_tok.encode(&formatted_prompt);
                    let stops = resolve_stop_sequences_gguf(&gguf_tok, &stop_sequences);
                    let gguf_tok = Arc::new(gguf_tok);
                    let dec_tok = Arc::clone(&gguf_tok);
                    let enc_tok = Arc::clone(&gguf_tok);
                    let dec = Box::new(move |ids: &[u32]| -> String { dec_tok.decode(ids) });
                    let encode = Box::new(move |text: &str| -> Vec<u32> { enc_tok.encode(text) });
                    (enc, dec, stops, encode, base)
                }
                Err(e) => {
                    warn!(
                        event = "tokenizer_fallback",
                        "Failed to load GGUF tokenizer {}: {}", source, e
                    );
                    let tok = SimpleTokenizer::new();
                    let enc = tok.encode(&formatted_prompt);
                    let stops = resolve_stop_sequences_simple(&tok, &stop_sequences);
                    let dec: Box<dyn Fn(&[u32]) -> String> =
                        Box::new(|ids: &[u32]| SimpleTokenizer::new().decode(ids));
                    let encode: Box<dyn Fn(&str) -> Vec<u32>> =
                        Box::new(|text: &str| SimpleTokenizer::new().encode(text));
                    (enc, dec, stops, encode, "simple-tokenizer-v1".to_string())
                }
            }
        } else if let Some(ref tok_path) = tokenizer_path {
            match ferrisres::model::tokenizer::HfTokenizer::from_tokenizer_json(
                std::path::Path::new(tok_path),
            ) {
                Ok(hf_tok) => {
                    info!(
                        event = "tokenizer_loaded",
                        vocab_size = hf_tok.vocab_size(),
                        "Loaded HfTokenizer"
                    );
                    let version = match std::fs::read(tok_path) {
                        Ok(bytes) => ferrisres::tokenizer::sha256_hex(&bytes),
                        Err(_) => "simple-tokenizer-v1".to_string(),
                    };
                    let enc = hf_tok.encode(&formatted_prompt);
                    let stops = resolve_stop_sequences_hf(&hf_tok, &stop_sequences);
                    let hf_tok = Arc::new(hf_tok);
                    let dec_tok = Arc::clone(&hf_tok);
                    let enc_tok = Arc::clone(&hf_tok);
                    let dec = Box::new(move |ids: &[u32]| -> String { dec_tok.decode(ids) });
                    let encode = Box::new(move |text: &str| -> Vec<u32> { enc_tok.encode(text) });
                    (enc, dec, stops, encode, version)
                }
                Err(e) => {
                    warn!(
                        event = "tokenizer_fallback",
                        "Failed to load tokenizer: {}", e
                    );
                    let tok = SimpleTokenizer::new();
                    let enc = tok.encode(&formatted_prompt);
                    let stops = resolve_stop_sequences_simple(&tok, &stop_sequences);
                    let dec: Box<dyn Fn(&[u32]) -> String> =
                        Box::new(|ids: &[u32]| SimpleTokenizer::new().decode(ids));
                    let encode: Box<dyn Fn(&str) -> Vec<u32>> =
                        Box::new(|text: &str| SimpleTokenizer::new().encode(text));
                    (enc, dec, stops, encode, "simple-tokenizer-v1".to_string())
                }
            }
        } else {
            info!(
                event = "using_simple_tokenizer",
                "No --tokenizer provided, using SimpleTokenizer"
            );
            let tok = SimpleTokenizer::new();
            let enc = tok.encode(&formatted_prompt);
            let stops = resolve_stop_sequences_simple(&tok, &stop_sequences);
            let dec: Box<dyn Fn(&[u32]) -> String> =
                Box::new(|ids: &[u32]| SimpleTokenizer::new().decode(ids));
            let encode: Box<dyn Fn(&str) -> Vec<u32>> =
                Box::new(|text: &str| SimpleTokenizer::new().encode(text));
            (enc, dec, stops, encode, "simple-tokenizer-v1".to_string())
        };
        info!(
            event = "stop_sequences_resolved",
            requested = stop_sequences.len(),
            resolved = stop_token_sequences.len(),
            "Resolved stop sequences to token ids"
        );

        // Prefix-cache identity for the tokenizer choice. A tokenizer.json that
        // loads is identified by its bytes, a GGUF tokenizer by its
        // pre-tokenizer and vocab size, and the fallback simple tokenizer by a
        // fixed name.
        let tokenizer_version = {
            // A template changes the rendered prompt, and the stop set changes
            // what generation may append; fold both into the cache identity so
            // a changed renderer or stop set is a miss, not a stale hit.
            let stops = stop_sequences.join("\u{1f}");
            format!(
                "{}\0template={}\0stops={}",
                tokenizer_base, effective_template, stops
            )
        };
        // Build the opt-in prefix cache for one artefact. Off unless
        // --prefix-cache was given; when off, the prefill is the full prefill
        // and behaviour is exactly as before.
        let open_prefix_cache = |artifacts: &[&std::path::Path]| -> anyhow::Result<
            ferrisres::inference::prefix_cache_wiring::PrefixSession,
        > {
            use ferrisres::inference::prefix_cache_wiring as wiring;
            let Some(ref dir) = prefix_cache else {
                unreachable!("open_prefix_cache is only called when the flag is set");
            };
            let fingerprint = wiring::artifact_fingerprint(artifacts).map_err(|e| {
                anyhow::anyhow!("prefix cache: cannot fingerprint the model: {}", e)
            })?;
            wiring::PrefixSession::open(
                std::path::Path::new(dir),
                cache_budget_bytes,
                fingerprint,
                tokenizer_version.clone(),
                wiring::principal_from_env(),
            )
            .map_err(|e| anyhow::anyhow!("prefix cache: cannot open {}: {}", dir, e))
        };

        // FerrisRes-native artefact exported from a training checkpoint.
        // Its sibling JSON is a BlockMoeResConfig, not a HuggingFace config; a
        // native GGUF carries `general.architecture = "ferrisres"`.
        let native_prefix = native_checkpoint_prefix(model_path);
        let native_gguf =
            model_format == "gguf" && ferrisres::training::export_gguf::is_native_gguf(model_path);
        // A native FRTRAIN1 checkpoint written by `train` or `convert`.
        let native_checkpoint = ferrisres::training::loop_conversion::is_checkpoint(model_path);
        // Its sibling JSON is a BlockMoeResConfig, not a HuggingFace config.
        if mtp && native_prefix.is_none() {
            anyhow::bail!(
                "--mtp requires a FerrisRes native checkpoint exported from an MTP-trained \
                 FRTRAIN1 v6 run (a .safetensors with a sibling BlockMoeResConfig .json); \
                 this model path has no MTP head"
            );
        }
        if native_prefix.is_some() || native_gguf || native_checkpoint {
            if model_definition.is_some() {
                anyhow::bail!(
                    "--model-definition is not supported for FerrisRes-native checkpoints: \
                     their tensor names are already canonical"
                );
            }
            info!(
                event = "native_checkpoint_inference_path",
                path = %model_path.display(),
                format = if native_gguf {
                    "gguf"
                } else if native_checkpoint {
                    "frtrain1"
                } else {
                    "safetensors"
                },
                "Loading FerrisRes-native checkpoint"
            );
            if engine_cfg.kv_cache != KvCacheKind::Dense {
                warn!(
                    event = "kv_cache_unused",
                    backend = engine_cfg.kv_cache.as_str(),
                    "The native checkpoint path owns its own KV cache; --kv-cache applies to \
                     the dense-LLaMA teacher path only"
                );
            }
            let model = if let Some(prefix) = &native_prefix {
                let prefix = prefix.to_string_lossy();
                let expected_kv_sharing: ferrisres::model::cpu_block_attn_res::KvSharing =
                    kv_sharing.into();
                ferrisres::model::checkpoint::load_model_with_kv_sharing(
                    &prefix,
                    expected_kv_sharing,
                    local_window,
                )
                .map_err(|e| anyhow::anyhow!("native checkpoint load failed: {}", e))?
            } else if native_checkpoint {
                ferrisres::training::loop_conversion::load_checkpoint_as_cpu_model(model_path)
                    .map_err(|e| anyhow::anyhow!("native FRTRAIN1 load failed: {}", e))?
            } else {
                ferrisres::training::export_gguf::load_gguf_model(model_path)
                    .map_err(|e| anyhow::anyhow!("native GGUF load failed: {}", e))?
            };
            let checkpoint_visits = model.visits.max(1);
            let effective_visits = resolve_visits(visits, checkpoint_visits)?;

            // The prefix cache is built from the CpuBlockAttnResModel cached
            // decode path (forward_prefill/forward_decode). It is opened before
            // the decoder is chosen because it decides which path runs.
            let mut prefix_session = if prefix_cache.is_some() {
                let artifacts: Vec<std::path::PathBuf> = match &native_prefix {
                    Some(prefix) => {
                        let prefix = prefix.to_string_lossy();
                        vec![
                            std::path::PathBuf::from(format!("{}.json", prefix)),
                            std::path::PathBuf::from(format!("{}.safetensors", prefix)),
                        ]
                    }
                    // A native GGUF is a single self-describing artefact.
                    None => vec![model_path.to_path_buf()],
                };
                let refs: Vec<&std::path::Path> = artifacts.iter().map(|p| p.as_path()).collect();
                Some(open_prefix_cache(&refs)?)
            } else {
                None
            };

            if model.kv_sharing == ferrisres::model::cpu_block_attn_res::KvSharing::FirstVisitShared
            {
                anyhow::ensure!(
                    !mtp,
                    "--mtp is not supported on the shared-KV decode path; export a plain \
                     per-visit checkpoint"
                );
                anyhow::ensure!(
                    prefix_session.is_none(),
                    "--prefix-cache is not supported with --kv-sharing first_visit_shared: the \
                     snapshot stores one KV length per layer, which a shared-KV ring cache does \
                     not have"
                );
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
                        None,
                        &stop_token_sequences,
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

            // --prefix-cache selects the cached-decode path it supports, which
            // carries the checkpoint's saved visits; it cannot carry the
            // --visits override the CpuTokenGenerator path takes.
            if let Some(session) = prefix_session.as_mut() {
                anyhow::ensure!(
                    !mtp,
                    "--mtp cannot run on the --prefix-cache decode path (it uses the \
                     forward_prefill/forward_decode cache, not CpuTokenGenerator)"
                );
                anyhow::ensure!(
                    effective_visits == checkpoint_visits,
                    "--prefix-cache decodes with the checkpoint's saved visits ({}); \
                     --visits {} cannot be applied on the prefix-cached path",
                    checkpoint_visits,
                    effective_visits
                );
                if let Some(err) = model.attention_refusal("--prefix-cache") {
                    return Err(anyhow::anyhow!("{}", err));
                }
                info!(
                    event = "prefix_cache_decode_selected",
                    visits = checkpoint_visits,
                    layers = model.layers.len(),
                    "Decoding the trained checkpoint with the prefix KV cache"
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
                        Some(session),
                        &stop_token_sequences,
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
                &sampling,
                temperature as f32,
                effective_visits,
                &stop_sequences,
                &stop_token_sequences,
                mtp,
                mtp_draft_tokens,
                speculative.clone(),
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

        let model_definition = if let Some(ref definition_path) = model_definition {
            if model_format != "gguf" {
                anyhow::bail!(
                    "--model-definition is only supported with --model-format gguf (got '{}')",
                    model_format
                );
            }
            let definition = ferrisres::model::definition::ModelDefinition::load(
                std::path::Path::new(definition_path),
            )
            .map_err(|e| anyhow::anyhow!("{}", e))?;
            definition
                .validate()
                .map_err(|e| anyhow::anyhow!("{}", e))?;
            info!(
                event = "model_definition_loaded",
                path = %definition_path,
                arch = ?definition.arch,
                layers = definition.dims.layers,
                hidden = definition.dims.hidden,
                "Loaded declarative model definition"
            );
            Some(definition)
        } else {
            None
        };

        let gemma_config = if let Some(ref definition) = model_definition {
            definition
                .to_model_config()
                .map_err(|e| anyhow::anyhow!("{}", e))?
        } else if let Some(ref cp) = config_path {
            info!(event = "loading_config", "Loading config from {}", cp);
            model_mapper::ModelConfig::from_config_file(std::path::Path::new(cp))
                .map_err(|e| anyhow::anyhow!("Config load failed: {}", e))?
        } else {
            resolve_model_config(&config_name)?
        };

        let mut loaded_model = match model_format.as_str() {
            "gguf" => {
                info!(event = "loading_gguf", path = %model_path.display(), "Loading GGUF model");
                model_mapper::load_gguf_model_with_definition(
                    model_path,
                    gemma_config,
                    model_definition.as_ref(),
                )
                .map_err(|e| anyhow::anyhow!("GGUF load failed: {}", e))?
            }
            "safetensors" => {
                info!(event = "loading_safetensors", path = %model_path.display(), "Loading safetensors model");
                let mmaped = ferrisres::model::safetensors::MmapedSafetensors::open(model_path)
                    .map_err(|e| anyhow::anyhow!("mmap failed: {:?}", e))?;
                model_mapper::MappedModel::from_mmap(gemma_config, &mmaped)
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

        // Inference-time looping (dense-teacher path): re-run the layer stack
        // N times over the carried residual stream, or cycle a configured
        // group of layers. This is a decode-time experiment knob — a dense
        // (visits=1) model can be decoded at arbitrary depth, with no upper
        // bound on the visit count. The KV cache is written on the first
        // execution of each layer (FirstVisitShared semantics); later visits
        // read the same rows.
        if let Some(ref plan) = loop_plan {
            loaded_model
                .set_loop_plan(plan)
                .map_err(|e| anyhow::anyhow!("invalid --loop-plan: {}", e))?;
            info!(
                event = "loop_plan_applied",
                plan = %plan,
                schedule_len = loaded_model.layer_schedule().len(),
                "Inference-time loop plan applied"
            );
        } else if loop_visits > 1 {
            loaded_model.set_loop_visits(loop_visits);
            info!(
                event = "loop_visits_applied",
                visits = loop_visits,
                schedule_len = loaded_model.layer_schedule().len(),
                "Inference-time looping enabled"
            );
        }

        // Sparse-delta overlay (diffset): runtime output-space correction over
        // the unchanged fused quant GEMV. The base is never mutated; entry
        // preconditions are validated against it and a mismatch refuses by
        // name. Rollback is dropping the correction (omit this flag).
        if let Some(ref overlay_path) = sparse_overlay {
            info!(
                event = "sparse_overlay_loading",
                path = %overlay_path,
                "Loading sparse-delta overlay"
            );
            loaded_model
                .load_sparse_overlay(std::path::Path::new(overlay_path))
                .map_err(|e| anyhow::anyhow!("sparse overlay load failed: {}", e))?;
            loaded_model
                .check_sparse_preconditions(1e-6)
                .map_err(|e| anyhow::anyhow!("sparse overlay precondition check failed: {}", e))?;
            let sidecar = loaded_model
                .sparse_overlay
                .as_ref()
                .expect("load_sparse_overlay attaches a sidecar");
            info!(
                event = "sparse_overlay_attached",
                entries = sidecar.overlay().len(),
                tensors = ?sidecar.overlay().tensors(),
                "Sparse-delta overlay attached; base weights untouched"
            );
        }

        // ========================================================================
        // Student (ternary Block AttnRes + MoE) inference path
        // ========================================================================
        if student {
            info!(
                event = "student_inference_path",
                "Converting to FerrisRes student model (ternary Block AttnRes)"
            );
            if engine_cfg.kv_cache != KvCacheKind::Dense {
                warn!(
                    event = "kv_cache_unused",
                    backend = engine_cfg.kv_cache.as_str(),
                    "The student path uses student_kv_cache::ModelKVCache; --kv-cache applies to \
                     the dense-LLaMA teacher path only"
                );
            }

            let mut student_model =
                ferrisres::model::cpu_block_attn_res::mapped_model_to_block_attnres(&loaded_model);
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
            // Our opt-in prefix cache lives on the generate_student path, so a
            // requested session selects it even for a looped model.
            let mut prefix_session = if prefix_cache.is_some() {
                let artifacts: Vec<std::path::PathBuf> = std::iter::once(model_path.to_path_buf())
                    .chain(config_path.as_ref().map(std::path::PathBuf::from))
                    .collect();
                let refs: Vec<&std::path::Path> = artifacts.iter().map(|p| p.as_path()).collect();
                Some(open_prefix_cache(&refs)?)
            } else {
                None
            };
            let cpu_looped = student_model.visits > 1 || student_model.lm_head.is_empty();
            let gen_tokens = if cpu_looped && gpu_accel.is_none() && prefix_session.is_none() {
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
                    &sampling,
                    temperature as f32,
                    effective_visits,
                    &stop_sequences,
                    &stop_token_sequences,
                    mtp,
                    mtp_draft_tokens,
                    speculative.clone(),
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
                        &stop_token_sequences,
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
        let teacher = ModelTeacher::new(loaded_model);

        // Prefix reuse on the dense-LLaMA GGUF path. The same session serves
        // the CPU decode loop and the Vulkan GGUF branch: K/V live in the same
        // f32 `DenseKvCache`, so a snapshot is interchangeable between them.
        // Only this stack has the incremental forward; sandwich/PLE/shared-KV/
        // MoE keep the full-recompute path and the old warning.
        if prefix_cache.is_some() {
            ferrisres::inference::ensure_prefix_supported(engine_cfg.kv_cache)
                .map_err(|e| anyhow::anyhow!("{}", e))?;
        }
        let mut prefix_session = if prefix_cache.is_some() {
            if teacher.supports_kv_cache() {
                let mut artifacts: Vec<std::path::PathBuf> = vec![model_path.to_path_buf()];
                if let Some(ref cp) = config_path {
                    artifacts.push(std::path::PathBuf::from(cp));
                }
                let refs: Vec<&std::path::Path> = artifacts.iter().map(|p| p.as_path()).collect();
                let dir = prefix_cache.as_deref().expect("checked above");
                let fingerprint =
                    ferrisres::inference::prefix_cache_wiring::artifact_fingerprint(&refs)
                        .map_err(|e| {
                            anyhow::anyhow!("prefix cache: cannot fingerprint the model: {}", e)
                        })?;
                Some(
                    ferrisres::inference::tool_prefix_cache::ToolPrefixSession::open(
                        std::path::Path::new(dir),
                        cache_budget_bytes,
                        fingerprint,
                        tokenizer_version.clone(),
                        effective_template.clone(),
                        ferrisres::inference::prefix_cache_wiring::principal_from_env(),
                    )
                    .map_err(|e| anyhow::anyhow!("prefix cache: cannot open {}: {}", dir, e))?,
                )
            } else {
                warn!(
                    event = "prefix_cache_unsupported",
                    "Prefix cache is not used on this architecture: only the dense-LLaMA stack (MiniCPM5) has an incremental KV path. Gemma sandwich/PLE/shared-KV/MoE models run a full forward per step; use --student or a native checkpoint."
                );
                None
            }
        } else {
            None
        };

        // Vulkan GGUF path: quantised projections and LM head on the GPU, the
        // audited CPU attention/activation stack between them. A requested GPU
        // run falls back to CPU and names the reason; it never silently runs
        // the CPU path while claiming `--device gpu`.
        if device == "gpu" {
            match run_gpu_gguf(
                &teacher,
                &tokens,
                max_tokens,
                &sampling,
                temperature as f32,
                &stop_token_sequences,
                &decoder,
                armor_layer.as_mut(),
                prefix_session.as_mut(),
                tool_system.as_deref(),
                canonical_tool_defs.as_deref(),
                &*encode_text,
            ) {
                Ok(Some(gen_tokens)) => {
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
                        event = "gpu_gguf_inference_complete",
                        prompt_tokens = tokens.len(),
                        generated_tokens = gen_tokens.len(),
                        "Vulkan GGUF inference complete"
                    );
                    println!("{}", display_output);
                    return Ok(());
                }
                Ok(None) => {
                    warn!(
                        event = "gpu_gguf_fallback",
                        "Vulkan GGUF path declined; continuing on CPU"
                    );
                }
                Err(e) => {
                    warn!(
                        event = "gpu_gguf_fallback",
                        error = %e,
                        "Vulkan GGUF path failed; continuing on CPU"
                    );
                }
            }
        } else if device != "cpu" {
            anyhow::bail!("--device must be `cpu` or `gpu`, got {:?}", device);
        }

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
            &ferrisres::inference::LogitProcessorConfig {
                temperature: temperature as f32,
                ..Default::default()
            },
            None,
            &stop_token_sequences,
            prefix_session.as_mut(),
            tool_system.as_deref(),
            canonical_tool_defs.as_deref(),
            &*encode_text,
            engine_cfg.kv_cache,
            speculative.as_ref(),
        )?;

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

    // Apply the default persona and any chat template. This skeleton path has
    // no tool registry, so tool definitions are not rendered here.
    let formatted_prompt = build_infer_prompt(
        &prompt,
        template.as_deref(),
        None,
        system_prompt.as_deref(),
        no_default_persona,
        agent.as_ref(),
        principal.as_ref(),
    );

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

    let logit_config = sampling.to_logit_config(temperature as f32)?;

    // This GPU skeleton path tokenizes with SimpleTokenizer, so resolve the
    // CLI stop strings against that same tokenizer before generation.
    let stop_token_sequences =
        resolve_stop_sequences_simple(&SimpleTokenizer::new(), &stop_sequences);

    let gen_config = ferrisres::inference::generator::GenerateConfig {
        temperature: logit_config.temperature,
        top_k: logit_config.top_k,
        top_p: logit_config.top_p,
        repetition_penalty: logit_config.repetition_penalty,
        frequency_penalty: logit_config.frequency_penalty,
        presence_penalty: logit_config.presence_penalty,
        repetition_window: logit_config.repetition_window,
        stop_sequences: if stop_sequences.is_empty() {
            None
        } else {
            Some(stop_sequences.clone())
        },
        stop_token_sequences: if stop_token_sequences.is_empty() {
            None
        } else {
            Some(stop_token_sequences.clone())
        },
        seed: logit_config.seed,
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
                    temperature: gen_config.temperature,
                    top_k: gen_config.top_k,
                    top_p: gen_config.top_p,
                    repetition_penalty: gen_config.repetition_penalty,
                    frequency_penalty: gen_config.frequency_penalty,
                    presence_penalty: gen_config.presence_penalty,
                    repetition_window: gen_config.repetition_window,
                    stop_sequences: gen_config.stop_sequences.clone(),
                    stop_token_sequences: gen_config.stop_token_sequences.clone(),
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

/// Resolve a model config name to a ModelConfig.
fn resolve_model_config(config_name: &str) -> anyhow::Result<model_mapper::ModelConfig> {
    use ferrisres::model::model_mapper::ModelConfig;
    ModelConfig::from_name(config_name).map_err(anyhow::Error::msg)
}

/// Resolve a teacher spec from `--config`, and for GGUF also from the file's
/// metadata. Dense teachers are checked strictly; Gemma keeps its preset for
/// fields GGUF metadata cannot express.
fn resolve_teacher_spec(
    config_name: &str,
    model_path: &str,
    model_format: &str,
) -> anyhow::Result<TeacherSpec> {
    let spec = TeacherSpec::from_config_name(config_name).map_err(|e| anyhow::anyhow!("{}", e))?;
    if !spec.supports_distillation() {
        anyhow::bail!(
            "Teacher '{}' ({}) is a non-Gemma MoE model. Expert mapping is only \
             implemented for Gemma 4; see docs/distillation.md.",
            config_name,
            spec.arch
        );
    }

    let path = std::path::Path::new(model_path);
    if !path.exists() {
        anyhow::bail!("Model file not found: {}", model_path);
    }

    if model_format == "gguf" {
        let gguf = load_gguf(path)
            .map_err(|e| anyhow::anyhow!("Failed to read GGUF metadata: {:?}", e))?;
        spec.reconcile_with_gguf(&gguf, !spec.is_gemma())
            .map_err(|e| anyhow::anyhow!("{}", e))
    } else {
        Ok(spec)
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
        event = "ferrisres_block_attnres_distillation",
        "=== FerrisRes Teacher → Block AttnRes Distillation ==="
    );

    // Load weights
    info!(
        event = "loading_weights_from",
        "Loading weights from: {}", model_path
    );
    let spec = resolve_teacher_spec(&config_name, &model_path, &model_format)?;
    let config = spec.to_model_config();

    info!(
        event = "model_config",
        arch = %spec.arch,
        attention = ?spec.attention,
        experts = spec.experts.map(|e| e.count).unwrap_or(0),
        hidden = config.hidden_dim,
        layers = config.num_layers,
        heads = config.num_heads,
        vocab = config.vocab_size,
        blocks = spec.block_boundaries().len(),
        "model config"
    );

    let path = std::path::Path::new(&model_path);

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
        model_mapper::MappedModel::from_file_skeleton(config.clone(), &mut file_st)
            .map_err(|e| anyhow::anyhow!("Failed to load skeleton model: {}", e))?
    } else {
        let load_model = |p: &std::path::Path| -> Result<model_mapper::MappedModel, String> {
            match model_format.as_str() {
                "gguf" => load_gguf_model(p, config.clone()),
                _ => load_mmap_model(p, config.clone()),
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
                    model_mapper::FfnWeights::Dense {
                        gate_proj,
                        up_proj,
                        down_proj,
                    } => gate_proj.len() + up_proj.len() + down_proj.len(),
                    model_mapper::FfnWeights::Moe {
                        router,
                        expert_gates,
                        expert_ups,
                        expert_downs,
                        ..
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
    let teacher = ModelTeacher::new(model1);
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
    let load_model_full = |p: &std::path::Path| -> Result<model_mapper::MappedModel, String> {
        match model_format.as_str() {
            "gguf" => load_gguf_model(p, config.clone()),
            _ => load_mmap_model(p, config.clone()),
        }
    };
    let model2 = load_model_full(path)
        .map_err(|e| anyhow::anyhow!("Failed to reload model for student: {}", e))?;
    info!(
        event = "student_model_loaded",
        "Student model loaded for weight mapping"
    );

    // Convert teacher weights to CpuBlockAttnResModel (proper FerrisRes architecture)
    // This replaces the broken DistilledStudent with the correct BlockAttnRes student.
    let mut student = ferrisres::model::cpu_block_attn_res::mapped_model_to_block_attnres(&model2);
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
    let gpu_matmul = |a: &[f32],
                      b: &[f32],
                      m: usize,
                      k: usize,
                      n: usize,
                      dispatch: &ferrisres::device::DispatchPlan|
     -> Vec<f32> {
        match dispatch.should_gpu_matmul(m as u64, k as u64, n as u64) {
            ferrisres::device::OpTarget::Cpu => model_mapper::matmul(a, b, m, k, n),
            ferrisres::device::OpTarget::Gpu => {
                if let Some(ref gpu) = gpu_accel {
                    match gpu.gpu_matmul_cpu_b(a, b, m, k, n) {
                        Ok(result) => return result,
                        Err(e) => {
                            tracing::warn!(event = "gpu_matmul_fallback", error = ?e, m, k, n, "GPU matmul failed, falling back to CPU");
                        }
                    }
                }
                model_mapper::matmul(a, b, m, k, n)
            }
            ferrisres::device::OpTarget::GpuTiled => {
                // B is too large for a single GPU buffer. Chunk it.
                // C[m×n] = A[m×k] × B[k×n], process B in column tiles of tile_n columns.
                if let Some(ref gpu) = gpu_accel {
                    let max_cols = (dispatch.max_buffer_bytes as usize / (k * 4)).max(1);
                    let tile_n = max_cols.min(n);
                    if tile_n == n {
                        // Actually fits after all — just do a regular GPU matmul
                        match gpu.gpu_matmul_cpu_b(a, b, m, k, n) {
                            Ok(result) => return result,
                            Err(e) => {
                                tracing::warn!(event = "gpu_matmul_fallback", error = ?e, "GPU tiled matmul fallback");
                                return model_mapper::matmul(a, b, m, k, n);
                            }
                        }
                    }
                    // Tiled: process tile_n columns at a time
                    let mut result = vec![0.0f32; m * n];
                    let num_tiles = (n + tile_n - 1) / tile_n;
                    for tile_idx in 0..num_tiles {
                        let col_start = tile_idx * tile_n;
                        let col_end = (col_start + tile_n).min(n);
                        let cur_n = col_end - col_start;
                        // Extract B tile: rows [0..k], cols [col_start..col_end]
                        let mut b_tile = vec![0.0f32; k * cur_n];
                        for r in 0..k {
                            for c in 0..cur_n {
                                b_tile[r * cur_n + c] = b[r * n + col_start + c];
                            }
                        }
                        match gpu.gpu_matmul_cpu_b(a, &b_tile, m, k, cur_n) {
                            Ok(tile_result) => {
                                // Copy tile into result
                                for t in 0..m {
                                    for c in 0..cur_n {
                                        result[t * n + col_start + c] = tile_result[t * cur_n + c];
                                    }
                                }
                            }
                            Err(e) => {
                                tracing::warn!(event = "gpu_tile_fallback", tile = tile_idx, error = ?e, "GPU tile failed, falling entire matmul to CPU");
                                return model_mapper::matmul(a, b, m, k, n);
                            }
                        }
                    }
                    return result;
                }
                model_mapper::matmul(a, b, m, k, n)
            }
        }
    };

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
    let mut results: Vec<model_mapper::DistillationStepResult> = Vec::new();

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
        let (kl_loss, d_logits) = model_mapper::kl_divergence_loss_and_grad(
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

        results.push(model_mapper::DistillationStepResult {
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
    armor_weights: Option<String>,
    cognitive: bool,
    concepts_path: Option<String>,
    stop_sequences: Vec<String>,
    chat_template_name: String,
    api_key: Option<String>,
    no_default_persona: bool,
    principal: Option<String>,
    agent: Option<String>,
    prefix_cache: Option<String>,
    cache_budget_bytes: usize,
    kv_cache: Option<KvCacheKind>,
    engine: EnginePreset,
    mtp: bool,
    mtp_draft_tokens: usize,
    overlay: Option<String>,
    overlay_eval: ferrisres::overlay::OverlayEvalMode,
    overlay_eval_data: Option<String>,
    overlay_evidence: Option<String>,
    mmap_weights: bool,
    speculative: Option<ferrisres::inference::speculative::SpeculativeConfig>,
) -> anyhow::Result<()> {
    let engine_cfg = resolve_engine(engine, kv_cache)?;
    let (agent, principal) = resolve_identities(principal.as_deref(), agent.as_deref())?;
    info!(event = "ferrisres_serve", "=== FerrisRes API Server ===");
    info!(event = "server_config", host = %host, port = port, model = %model_name, "Starting server");
    if let (Some(agent), Some(principal)) = (agent.as_ref(), principal.as_ref()) {
        info!(
            event = "principal_identity",
            agent = %agent.render(),
            principal = %principal.render(),
            "Applying an identity to every request"
        );
    }

    if overlay.is_some() && model_path.is_none() {
        anyhow::bail!("--overlay requires --model-path pointing at the base file");
    }

    let mut overlay_manifest_label: Option<String> = None;
    let mut overlay_manifest_format: Option<String> = None;
    let mut overlay_base_sha: Option<String> = None;
    let mut overlay_delta_count = 0usize;
    let mut overlay_tensor_count = 0usize;
    let mut overlay_baseline_ppl: Option<f64> = None;
    let mut overlay_serving: Option<String> = None;
    let mut overlay_applied: Vec<ferrisres::overlay::AppliedTensor> = Vec::new();

    // Resolve Armor before binding: an L1 configuration that cannot load
    // refuses to start rather than falling back to a random scanner.
    let armor_layer = resolve_armor_layer(armor, armor_weights)?;

    // Load real model if provided
    let loaded_model = if let Some(ref path) = model_path {
        let gemma_config = resolve_model_config(&config_name)?;
        let model_path = std::path::Path::new(path);

        // Verify once, before a single weight is read. The base format is part
        // of the manifest, so a GGUF manifest cannot be accepted for a
        // safetensors file and vice versa.
        let verified_overlay = if let Some(ref overlay_manifest) = overlay {
            let verified =
                ferrisres::overlay::verify(std::path::Path::new(overlay_manifest), model_path)
                    .map_err(|e| anyhow::anyhow!("overlay refused: {e:#}"))?;
            if verified.manifest.eval.suite != ferrisres::overlay::OVERLAY_SUITE {
                anyhow::bail!(
                    "overlay eval suite is {:?}, not {:?}",
                    verified.manifest.eval.suite,
                    ferrisres::overlay::OVERLAY_SUITE
                );
            }
            if overlay_eval == ferrisres::overlay::OverlayEvalMode::Required
                && verified.manifest.eval.result != "pass"
            {
                anyhow::bail!(
                    "overlay evidence says result={:?}; the author's gate did not pass, \
                     so this server refuses the overlay",
                    verified.manifest.eval.result
                );
            }
            info!(
                event = "overlay_verified",
                manifest = %overlay_manifest,
                base_format = %verified.manifest.base.format,
                base_sha256 = %verified.manifest.base.sha256,
                deltas = verified.manifest.deltas.len(),
                tensors = verified.deltas.len(),
                base_ppl = verified.manifest.eval.ppl,
                "Overlay verified against the exact base"
            );
            overlay_manifest_label = Some(overlay_manifest.clone());
            overlay_manifest_format = Some(verified.manifest.base.format.clone());
            overlay_base_sha = Some(verified.manifest.base.sha256.clone());
            overlay_delta_count = verified.manifest.deltas.len();
            overlay_tensor_count = verified.deltas.len();
            overlay_baseline_ppl = verified
                .manifest
                .eval
                .base_ppl
                .or(Some(verified.manifest.eval.ppl));
            Some(verified)
        } else {
            None
        };

        let model = match model_format.as_str() {
            "gguf" => {
                info!(event = "loading_gguf", path = %model_path.display(), "Loading GGUF model");
                if let Some(verified) = verified_overlay.as_ref() {
                    if verified.manifest.base.format != "gguf" {
                        anyhow::bail!(
                            "overlay declares a {} base but --model-format is gguf",
                            verified.manifest.base.format
                        );
                    }
                    let (model, applied) = ferrisres::overlay::load_gguf_overlaid_model(
                        gemma_config,
                        model_path,
                        verified,
                        ferrisres::overlay::ServingPath::CpuF32Delta,
                    )?;
                    overlay_serving = Some("cpu_f32_delta".to_string());
                    overlay_applied = applied;
                    info!(
                        event = "overlay_applied_gguf",
                        serving = "cpu_f32_delta",
                        tensors = overlay_applied.len(),
                        "GGUF overlay applied to dequantised tensor replacements"
                    );
                    model
                } else {
                    model_mapper::load_gguf_model(model_path, gemma_config)
                        .map_err(|e| anyhow::anyhow!("GGUF load failed: {}", e))?
                }
            }
            "safetensors" => {
                if let Some(verified) = verified_overlay.as_ref() {
                    if verified.manifest.base.format != "safetensors" {
                        anyhow::bail!(
                            "overlay declares a {} base but --model-format is safetensors",
                            verified.manifest.base.format
                        );
                    }
                    info!(
                        event = "loading_safetensors",
                        path = %model_path.display(),
                        "Loading base safetensors with overlay"
                    );
                    ferrisres::overlay::load_overlaid_model(gemma_config, model_path, verified)?
                } else if mmap_weights {
                    info!(
                        event = "loading_safetensors_mmap",
                        path = %model_path.display(),
                        "Loading safetensors from the mapping (no f32 copy)"
                    );
                    ferrisres::overlay::lowmem::load(gemma_config, model_path, None)?
                } else {
                    info!(event = "loading_safetensors", path = %model_path.display(), "Loading safetensors model");
                    let mmaped = ferrisres::model::safetensors::MmapedSafetensors::open(model_path)
                        .map_err(|e| anyhow::anyhow!("mmap failed: {:?}", e))?;
                    model_mapper::MappedModel::from_mmap(gemma_config, &mmaped)
                        .map_err(|e| anyhow::anyhow!("safetensors load failed: {}", e))?
                }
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
        Some(ModelTeacher::new(model))
    } else {
        info!(
            event = "no_model",
            "No --model-path provided, server will return placeholder responses"
        );
        None
    };

    if mtp {
        anyhow::bail!(
            "--mtp is not available on the serve path yet (K={}): this server loads \
             HuggingFace/GGUF models through ModelTeacher, which has no MTP head. Use \
             `infer --model-path <exported>.safetensors --mtp` on an MTP-exported FerrisRes \
             checkpoint, or serve without --mtp.",
            mtp_draft_tokens
        );
    }

    // Build the tokenizer used for BOTH prompt encoding and output decoding.
    // The byte-level fallback is reserved for byte-tokenizer models; a real
    // model run with a `--tokenizer` always decodes through that HF tokenizer.
    let (tokenizer, stop_token_sequences): (ferrisres::server::PromptTokenizer, Vec<Vec<u32>>) =
        if let Some(ref tok_path) = tokenizer_path {
            match HfTokenizer::from_tokenizer_json(std::path::Path::new(tok_path)) {
                Ok(hf_tok) => {
                    info!(
                        event = "tokenizer_loaded",
                        vocab_size = hf_tok.vocab_size(),
                        "Loaded HfTokenizer from {}",
                        tok_path
                    );
                    let stops = resolve_stop_sequences_hf(&hf_tok, &stop_sequences);
                    (ferrisres::server::PromptTokenizer::hf(hf_tok), stops)
                }
                Err(e) => {
                    warn!(
                        event = "tokenizer_fallback",
                        "Failed to load tokenizer: {}, using byte-level SimpleTokenizer", e
                    );
                    let tok = SimpleTokenizer::new();
                    let stops = resolve_stop_sequences_simple(&tok, &stop_sequences);
                    (ferrisres::server::PromptTokenizer::simple(), stops)
                }
            }
        } else {
            warn!(
                event = "tokenizer_fallback",
                "No --tokenizer provided; using the byte-level SimpleTokenizer. \
                 Real models need their tokenizer.json for correct prompts and output."
            );
            let tok = SimpleTokenizer::new();
            let stops = resolve_stop_sequences_simple(&tok, &stop_sequences);
            (ferrisres::server::PromptTokenizer::simple(), stops)
        };
    info!(
        event = "stop_sequences_resolved",
        requested = stop_sequences.len(),
        resolved = stop_token_sequences.len(),
        "Resolved stop sequences to token ids"
    );

    // Load-time overlay gate. The applied model is already in memory; no
    // socket exists yet, so a failed gate cannot leave a serving port behind.
    let mut overlay_gate_cases: Option<(usize, usize)> = None;
    let mut overlay_gate_ppl: Option<f64> = None;
    let overlay_eval_status: Option<String> = if overlay.is_some() {
        match overlay_eval {
            ferrisres::overlay::OverlayEvalMode::Required => {
                let tok_path = tokenizer_path.as_deref().ok_or_else(|| {
                    anyhow::anyhow!(
                        "--overlay with the required gate needs --tokenizer <tokenizer.json>: \
                         the gate renders chat prompts and decodes its own output"
                    )
                })?;
                let gate_tokenizer =
                    HfTokenizer::from_tokenizer_json(std::path::Path::new(tok_path))
                        .map_err(|e| anyhow::anyhow!("overlay gate tokenizer: {}", e))?;
                let eval_text = match overlay_eval_data.as_deref() {
                    Some(path) => std::fs::read_to_string(path)
                        .map_err(|e| anyhow::anyhow!("read --overlay-eval-data {}: {}", path, e))?,
                    None => ferrisres::overlay::DEFAULT_EVAL_TEXT.to_string(),
                };
                let teacher = loaded_model
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("overlay gate needs a loaded model"))?;
                let gate_context = ferrisres::overlay::GateContext {
                    serving: overlay_serving.clone(),
                    applied_tensors: overlay_applied.clone(),
                };
                let outcome = ferrisres::overlay::run_gate(
                    teacher,
                    &gate_tokenizer,
                    &eval_text,
                    overlay_baseline_ppl,
                    &gate_context,
                );
                if let Some(path) = overlay_evidence.as_deref() {
                    let json = serde_json::to_string_pretty(&outcome.eval)?;
                    std::fs::write(path, json)
                        .map_err(|e| anyhow::anyhow!("write --overlay-evidence {}: {}", path, e))?;
                }
                let total = outcome.eval.cases.len();
                let passed = outcome.eval.cases.iter().filter(|case| case.pass).count();
                overlay_gate_cases = Some((passed, total));
                overlay_gate_ppl = Some(outcome.eval.ppl);
                for case in &outcome.eval.cases {
                    if case.pass {
                        info!(event = "overlay_gate_case", case = %case.id, "pass: {}", case.reason);
                    } else {
                        warn!(event = "overlay_gate_case", case = %case.id, "FAIL: {}", case.reason);
                    }
                }
                info!(
                    event = "overlay_gate",
                    result = %outcome.eval.result,
                    cases_passed = passed,
                    cases_total = total,
                    ppl = outcome.eval.ppl,
                    base_ppl = ?overlay_baseline_ppl,
                    tokens = outcome.tokens_generated,
                    seconds = outcome.seconds,
                    "{}",
                    outcome.summary()
                );
                if !outcome.passed() {
                    anyhow::bail!(
                        "overlay-v1 gate FAILED on the applied model; refusing to bind the port. {}",
                        outcome.summary()
                    );
                }
                Some("passed".to_string())
            }
            ferrisres::overlay::OverlayEvalMode::Skip => {
                warn!(
                    event = "overlay_eval_skipped",
                    "OVERLAY EVALUATION SKIPPED by request: this overlay has NOT been validated \
                     on this model. /v1/models and /v1/capabilities report overlay_eval=skipped."
                );
                Some("skipped".to_string())
            }
        }
    } else {
        None
    };

    let overlay_capabilities = serde_json::json!({
        "manifest": overlay_manifest_label,
        "base_sha256": overlay_base_sha,
        "base_format": overlay_manifest_format,
        "deltas": overlay_delta_count,
        "tensors": overlay_tensor_count,
        "base_ppl": overlay_baseline_ppl,
        "applied_ppl": overlay_gate_ppl,
        "cases_passed": overlay_gate_cases.map(|(p, _)| p),
        "cases_total": overlay_gate_cases.map(|(_, t)| t),
        "serving": overlay_serving,
        "applied_tensors": overlay_applied,
        "eval": overlay_eval_status,
    });

    let chat_template = chat_template_name
        .parse::<ChatTemplate>()
        .map_err(|e| anyhow::anyhow!("invalid --chat-template: {e}"))?;
    info!(
        event = "chat_template_selected",
        template = chat_template.as_str(),
        "Rendering chat requests with this template"
    );

    // Prefix-cache identity. The tokenizer bytes are part of the version, and
    // the rendered template and stop set are folded in because both change the
    // prompt or the accepted continuation. This mirrors `cmd_infer`.
    let tokenizer_version = {
        let base = match tokenizer_path.as_deref() {
            Some(p) => match std::fs::read(p) {
                Ok(bytes) => ferrisres::tokenizer::sha256_hex(&bytes),
                Err(_) => "simple-tokenizer-v1".to_string(),
            },
            None => "simple-tokenizer-v1".to_string(),
        };
        format!(
            "{}\0template={}\0stops={}",
            base,
            chat_template.as_str(),
            stop_sequences.join("\u{1f}")
        )
    };

    // Open the GGUF teacher prefix session now, while the artefact paths are
    // still known. The session moves into the handler, which already serialises
    // generation behind its mutex, so no extra locking is needed.
    if prefix_cache.is_some() {
        ferrisres::inference::ensure_prefix_supported(engine_cfg.kv_cache)
            .map_err(|e| anyhow::anyhow!("{}", e))?;
    }
    let prefix_cache_session = if let Some(ref dir) = prefix_cache {
        match loaded_model.as_ref() {
            Some(model) if model.supports_kv_cache() => {
                let artifacts: Vec<std::path::PathBuf> =
                    model_path.iter().map(std::path::PathBuf::from).collect();
                let refs: Vec<&std::path::Path> = artifacts.iter().map(|p| p.as_path()).collect();
                let fingerprint =
                    ferrisres::inference::prefix_cache_wiring::artifact_fingerprint(&refs)
                        .map_err(|e| {
                            anyhow::anyhow!("prefix cache: cannot fingerprint the model: {}", e)
                        })?;
                Some(
                    ferrisres::inference::tool_prefix_cache::ToolPrefixSession::open(
                        std::path::Path::new(dir),
                        cache_budget_bytes,
                        fingerprint,
                        tokenizer_version,
                        chat_template.as_str().to_string(),
                        ferrisres::inference::prefix_cache_wiring::principal_from_env(),
                    )
                    .map_err(|e| anyhow::anyhow!("prefix cache: cannot open {}: {}", dir, e))?,
                )
            }
            Some(_) => {
                warn!(
                    event = "prefix_cache_unsupported",
                    "Prefix cache is not used on this architecture: only the dense-LLaMA GGUF stack has an incremental KV path. Gemma sandwich/PLE/shared-KV/MoE models keep a full forward per step."
                );
                None
            }
            None => {
                warn!(
                    event = "prefix_cache_unsupported",
                    "Prefix cache is not used because no --model-path was provided."
                );
                None
            }
        }
    } else {
        None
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
        checkpoint: model_path.clone(),
        tokenizer,
        loaded_model,
        _armor: armor_layer,
        stop_token_sequences,
        chat_template,
        default_persona: !no_default_persona,
        agent,
        principal,
        prefix_cache: prefix_cache_session,
        kv_cache_kind: engine_cfg.kv_cache,
        overlay_eval: overlay_eval_status.clone(),
        overlay_capabilities: overlay_capabilities.clone(),
        speculative,
    });

    let server_config = ferrisres::server::ApiServerConfig {
        host: host.clone(),
        port,
        model_name,
        api_key,
        ..Default::default()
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
    println!("  POST /v1/chat/completions  - Chat completions (streaming supported)");
    println!("  POST /v1/completions       - Text completions");
    println!("  POST /v1/embeddings        - Mean-pooled token embeddings");

    server.serve().await?;
    Ok(())
}

/// API handler that wires the model to the server routes.
struct FerrisResApiHandler {
    model_name: String,
    /// Path of the loaded checkpoint, reported by `/native/v1/capabilities`.
    checkpoint: Option<String>,
    /// Used for BOTH prompt encoding and output decoding.
    tokenizer: ferrisres::server::PromptTokenizer,
    loaded_model: Option<ModelTeacher>,
    /// Resolved but not yet invoked: the per-request hook is future work.
    _armor: Option<ferrisres::ArmorLayer>,
    /// Stop sequences resolved from `--stop-sequences` at startup.
    stop_token_sequences: Vec<Vec<u32>>,
    /// Renderer for /v1/chat/completions.
    chat_template: ChatTemplate,
    /// Add the default British English persona when a chat request carries no
    /// system message.
    default_persona: bool,
    /// The model's own identity applied to every rendered request.
    agent: Option<ferrisres::training::Identity>,
    /// The principal applied to every rendered user turn. A per-request
    /// principal is a native-protocol feature, not part of this OpenAI
    /// adapter, so this is fixed at startup.
    principal: Option<ferrisres::training::Identity>,
    /// Opt-in GGUF teacher prefix KV cache. The server already serialises
    /// generation behind this handler's mutex, so the session lives here.
    prefix_cache: Option<ferrisres::inference::tool_prefix_cache::ToolPrefixSession>,
    /// KV backend resolved from `--engine` / `--kv-cache` at startup.
    kv_cache_kind: KvCacheKind,
    /// `"passed"`, `"skipped"`, or `None` when no overlay is loaded.
    overlay_eval: Option<String>,
    /// Overlay facts reported by `/v1/capabilities`.
    overlay_capabilities: serde_json::Value,
    /// Optional n-gram speculative decoding config shared by request handlers.
    speculative: Option<ferrisres::inference::speculative::SpeculativeConfig>,
}

impl FerrisResApiHandler {
    fn resolve_stops(&self, request_stop: Option<&ferrisres::server::Stop>) -> Vec<Vec<u32>> {
        match request_stop {
            Some(stop) => self.tokenizer.resolve_stops(&stop.clone().into_vec()),
            None => self.stop_token_sequences.clone(),
        }
    }

    fn logit_config(
        temperature: Option<f32>,
        top_p: Option<f32>,
        top_k: Option<usize>,
        presence_penalty: Option<f32>,
        frequency_penalty: Option<f32>,
        repetition_penalty: Option<f32>,
        seed: Option<u64>,
    ) -> ferrisres::inference::LogitProcessorConfig {
        let mut config = ferrisres::inference::LogitProcessorConfig::default();
        config.temperature = temperature.unwrap_or(1.0);
        if let Some(value) = top_p {
            config.top_p = value;
        }
        if let Some(value) = top_k {
            config.top_k = value;
        }
        if let Some(value) = presence_penalty {
            config.presence_penalty = value;
        }
        if let Some(value) = frequency_penalty {
            config.frequency_penalty = value;
        }
        if let Some(value) = repetition_penalty {
            config.repetition_penalty = value;
        }
        config.seed = seed;
        config
    }

    fn generate(
        &mut self,
        prompt: &str,
        max_tokens: usize,
        config: &ferrisres::inference::LogitProcessorConfig,
        stop_token_sequences: &[Vec<u32>],
        mut on_token: impl FnMut(&[u32]),
    ) -> Result<ferrisres::server::GenerationOutput, ferrisres::server::ApiError> {
        use ferrisres::server::ApiError;

        let Some(model) = self.loaded_model.as_ref() else {
            return Err(ApiError::service_unavailable(
                "No model is loaded. Start the server with --model-path to use this endpoint.",
            ));
        };
        let tokens = self.tokenizer.encode(prompt);
        let eos = self.tokenizer.eos_id();
        let enc_tokenizer = self.tokenizer.clone();
        let encode_text = move |text: &str| enc_tokenizer.encode(text);
        let gen_tokens = generate_cpu_streaming(
            model,
            &tokens,
            max_tokens.max(1),
            config,
            eos,
            stop_token_sequences,
            self.prefix_cache.as_mut(),
            None,
            None,
            &encode_text,
            self.kv_cache_kind,
            self.speculative.as_ref(),
            &mut on_token,
        )
        .map_err(|e| ApiError::internal(e.to_string()))?;
        let text = self.tokenizer.decode(&gen_tokens);
        // Special tokens are skipped by `decode`, but the tool-call delimiters
        // are specials, so parse the raw decode instead.
        let raw_text = self.tokenizer.decode_raw(&gen_tokens);
        let tool_calls = ferrisres::server::tool_calls_from_text(&raw_text);
        let finish_reason = ferrisres::server::finish_reason(
            gen_tokens.len(),
            max_tokens.max(1),
            !tool_calls.is_empty(),
        )
        .to_string();
        Ok(ferrisres::server::GenerationOutput {
            text,
            tool_calls,
            finish_reason,
            prompt_tokens: tokens.len(),
            completion_tokens: gen_tokens.len(),
        })
    }
}

impl ferrisres::server::ApiHandler for FerrisResApiHandler {
    fn ready(&self) -> bool {
        self.loaded_model.is_some()
    }

    fn native_capabilities(&self) -> ferrisres::server::native::NativeCapabilities {
        let mut capabilities = ferrisres::server::native::NativeCapabilities::default();
        capabilities.checkpoint = self.checkpoint.clone();
        capabilities.tokenizer_id = Some(if self.tokenizer.is_hf() {
            format!("hf:{}", self.tokenizer.vocab_size())
        } else {
            format!("byte:{}", self.tokenizer.vocab_size())
        });
        if let Some(model) = self.loaded_model.as_ref() {
            let config = &model.model().config;
            capabilities.context_length = Some(config.max_position_embeddings);
            let has_full = config
                .layer_types
                .iter()
                .any(|layer| layer == "full_attention");
            let has_sliding = config
                .layer_types
                .iter()
                .any(|layer| layer == "sliding_attention");
            capabilities.attention_mode = if has_full && has_sliding {
                "hybrid".to_string()
            } else if has_full {
                "dense".to_string()
            } else if has_sliding {
                "sliding-window".to_string()
            } else if config.num_kv_shared_layers > 0 {
                "shared-kv".to_string()
            } else {
                "dense".to_string()
            };
        }
        // `mtp` stays `None`: the serve path has no MTP head, so the server
        // must not advertise draft events it cannot emit.
        capabilities
    }

    fn chat_completion(
        &mut self,
        req: &ferrisres::server::ChatCompletionRequest,
    ) -> Result<ferrisres::server::GenerationOutput, ferrisres::server::ApiError> {
        let prompt = ferrisres::server::render_chat_request_with_identity(
            req,
            self.chat_template,
            self.default_persona,
            self.agent.as_ref(),
            self.principal.as_ref(),
        );
        let stops = self.resolve_stops(req.stop.as_ref());
        let max_tokens = req
            .max_tokens
            .unwrap_or(ferrisres::server::DEFAULT_MAX_TOKENS);
        let config = Self::logit_config(
            req.temperature,
            req.top_p,
            req.top_k,
            req.presence_penalty,
            req.frequency_penalty,
            req.repetition_penalty,
            req.seed,
        );
        info!(
            event = "chat_sampling",
            temperature = config.temperature,
            top_k = config.top_k,
            top_p = config.top_p,
            repetition_penalty = config.repetition_penalty,
            presence_penalty = config.presence_penalty,
            frequency_penalty = config.frequency_penalty,
            prompt_chars = prompt.len(),
            "sampling settings for this request"
        );
        self.generate(&prompt, max_tokens, &config, &stops, |_| {})
    }

    fn completion(
        &mut self,
        req: &ferrisres::server::CompletionRequest,
    ) -> Result<ferrisres::server::GenerationOutput, ferrisres::server::ApiError> {
        let stops = self.resolve_stops(req.stop.as_ref());
        let max_tokens = req
            .max_tokens
            .unwrap_or(ferrisres::server::DEFAULT_MAX_TOKENS);
        let config = Self::logit_config(
            req.temperature,
            req.top_p,
            req.top_k,
            req.presence_penalty,
            req.frequency_penalty,
            req.repetition_penalty,
            req.seed,
        );
        // A raw completion is its own prompt; do not wrap it in a chat template.
        self.generate(&req.prompt, max_tokens, &config, &stops, |_| {})
    }

    fn chat_completion_stream(
        &mut self,
        req: &ferrisres::server::ChatCompletionRequest,
        tx: tokio::sync::mpsc::UnboundedSender<ferrisres::server::StreamEvent>,
    ) -> Result<(), ferrisres::server::ApiError> {
        use ferrisres::server::StreamEvent;

        let prompt = ferrisres::server::render_chat_request_with_identity(
            req,
            self.chat_template,
            self.default_persona,
            self.agent.as_ref(),
            self.principal.as_ref(),
        );
        let stops = self.resolve_stops(req.stop.as_ref());
        let max_tokens = req
            .max_tokens
            .unwrap_or(ferrisres::server::DEFAULT_MAX_TOKENS);
        let config = Self::logit_config(
            req.temperature,
            req.top_p,
            req.top_k,
            req.presence_penalty,
            req.frequency_penalty,
            req.repetition_penalty,
            req.seed,
        );

        let mut decoded_so_far = String::new();
        let mut suppress_tool_text = false;
        // Clone the tokenizer (an Arc handle) so the closure does not borrow
        // `self` while `generate` takes it mutably for the prefix session.
        let tokenizer = self.tokenizer.clone();
        let output = self.generate(&prompt, max_tokens, &config, &stops, |generated| {
            if suppress_tool_text {
                return;
            }
            let raw = tokenizer.decode_raw(generated);
            let text = tokenizer.decode(generated);
            if raw.contains("<tool_call>") || raw.contains("<|tool_call_start|>") {
                // Do not stream raw control tokens; the tool calls are sent in
                // their OpenAI shape at the end instead.
                suppress_tool_text = true;
                return;
            }
            if text.starts_with(&decoded_so_far) && text.len() > decoded_so_far.len() {
                let delta = text[decoded_so_far.len()..].to_string();
                decoded_so_far = text;
                if !delta.is_empty() {
                    let _ = tx.send(StreamEvent::Content(delta));
                }
            }
        })?;

        if !output.tool_calls.is_empty() {
            let _ = tx.send(StreamEvent::ToolCalls(output.tool_calls.clone()));
        }
        let usage = output.usage();
        let _ = tx.send(StreamEvent::Finish {
            finish_reason: output.finish_reason,
            usage,
        });
        Ok(())
    }

    fn embeddings(
        &mut self,
        inputs: &[String],
    ) -> Result<ferrisres::server::EmbeddingOutput, ferrisres::server::ApiError> {
        use ferrisres::server::ApiError;

        let Some(model) = self.loaded_model.as_ref() else {
            return Err(ApiError::service_unavailable("No model is loaded."));
        };
        let mapped = model.model();
        let hidden = mapped.config.hidden_dim;
        let table = &mapped.embed_tokens;
        if hidden == 0 || table.len() < hidden {
            return Err(ApiError::not_implemented(
                "This model does not expose a usable token embedding matrix.",
            ));
        }

        let mut prompt_tokens = 0usize;
        let mut embeddings = Vec::with_capacity(inputs.len());
        for input in inputs {
            let ids = self.tokenizer.encode(input);
            prompt_tokens += ids.len();
            let mut sum = vec![0f32; hidden];
            let mut count = 0usize;
            for id in ids {
                let offset = id as usize * hidden;
                if offset + hidden <= table.len() {
                    for (dst, value) in sum.iter_mut().zip(&table[offset..offset + hidden]) {
                        *dst += *value;
                    }
                    count += 1;
                }
            }
            if count > 0 {
                let scale = 1.0 / count as f32;
                for value in &mut sum {
                    *value *= scale;
                }
            }
            embeddings.push(sum);
        }
        Ok(ferrisres::server::EmbeddingOutput {
            embeddings,
            prompt_tokens,
        })
    }

    fn list_models(&self) -> Vec<ferrisres::server::ModelInfo> {
        vec![ferrisres::server::ModelInfo {
            id: self.model_name.clone(),
            object: "model".into(),
            created: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0),
            owned_by: "ferrisres".into(),
            overlay_eval: self.overlay_eval.clone(),
        }]
    }

    fn capabilities(&self) -> serde_json::Value {
        serde_json::json!({
            "object": "capabilities",
            "overlay_eval": self.overlay_eval,
            "overlay": self.overlay_capabilities,
        })
    }
}

/// Parse `--tools`: inline JSON or a path to a JSON file. Accepts an array of
/// tool definitions or a single definition object.
fn parse_tools_arg(arg: &str) -> anyhow::Result<serde_json::Value> {
    let trimmed = arg.trim();
    let text = if trimmed.starts_with('[') || trimmed.starts_with('{') {
        trimmed.to_string()
    } else {
        std::fs::read_to_string(trimmed)
            .map_err(|e| anyhow::anyhow!("--tools: cannot read {}: {}", trimmed, e))?
    };
    let value: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| anyhow::anyhow!("--tools: invalid JSON: {}", e))?;
    if !value.is_array() && !value.is_object() {
        anyhow::bail!("--tools must be a JSON array or object");
    }
    Ok(value)
}

/// Autoregressive generation on CPU using a loaded MappedModel.
///
/// Vulkan GGUF generation: upload once, prefilling the prompt in one GEMM,
/// then decode one token at a time through the same KV cache.
///
/// Returns `Ok(None)` when the model is not the dense-LLaMA quantised stack
/// this path implements, so the caller can continue on CPU without pretending
/// the GPU ran anything.
#[allow(clippy::too_many_arguments)]
fn run_gpu_gguf(
    model: &ModelTeacher,
    prompt_tokens: &[u32],
    max_new_tokens: usize,
    sampling: &SamplingArgs,
    temperature: f32,
    stop_token_sequences: &[Vec<u32>],
    decoder: &dyn Fn(&[u32]) -> String,
    _armor: Option<&mut ferrisres::ArmorLayer>,
    mut prefix_cache: Option<&mut ferrisres::inference::tool_prefix_cache::ToolPrefixSession>,
    tool_system: Option<&str>,
    tool_defs: Option<&[serde_json::Value]>,
    encode_text: &dyn Fn(&str) -> Vec<u32>,
) -> anyhow::Result<Option<Vec<u32>>> {
    use ferrisres::model::quant_gpu::QuantGpuModel;

    let _ = decoder;
    let qw = match model.model().quant_weights.as_ref() {
        Some(q) => q,
        None => {
            warn!(
                event = "gpu_gguf_unsupported",
                reason = "model has no quantised GGUF weights (use --model-format gguf)",
                "Vulkan GGUF path declined"
            );
            return Ok(None);
        }
    };
    if !model.supports_kv_cache() {
        warn!(
            event = "gpu_gguf_unsupported",
            reason = "architecture is not the dense-LLaMA KV-cached stack",
            "Vulkan GGUF path declined"
        );
        return Ok(None);
    }
    for (i, l) in qw.layers.iter().enumerate() {
        for (name, t) in [
            ("q", &l.q_proj),
            ("k", &l.k_proj),
            ("v", &l.v_proj),
            ("o", &l.o_proj),
            ("gate", &l.gate_proj),
            ("up", &l.up_proj),
            ("down", &l.down_proj),
        ] {
            if ferrisres::model::quant_gpu::supported_quant_types()
                .iter()
                .all(|s| *s != t.ggml_type)
            {
                warn!(
                    event = "gpu_gguf_unsupported",
                    layer = i,
                    tensor = name,
                    ggml_type = ?t.ggml_type,
                    "Vulkan GGUF path declined: unsupported quant type"
                );
                return Ok(None);
            }
        }
    }

    let capacity = prompt_tokens.len() + max_new_tokens + 16;
    let gpu = match QuantGpuModel::from_model(model.model(), prompt_tokens.len().max(1)) {
        Ok(g) => g,
        Err(e) => {
            warn!(
                event = "gpu_gguf_unavailable",
                error = %e,
                "Vulkan adapter/weight upload failed; falling back to CPU"
            );
            return Ok(None);
        }
    };
    info!(
        event = "gpu_gguf_selected",
        adapter = gpu.adapter_name(),
        software = gpu.software,
        resident_mb = gpu.resident_bytes / (1024 * 1024),
        layers = gpu.layers.len(),
        "Vulkan GGUF decode selected"
    );

    let logit_config = sampling.to_logit_config(temperature)?;

    let mut processor = ferrisres::inference::LogitProcessor::new(logit_config);
    processor.record_prompt(prompt_tokens);
    let mut all_tokens: Vec<u32> = prompt_tokens.to_vec();
    let prompt_len = prompt_tokens.len();
    let mut cache = model.new_kv_cache(capacity);
    let mut next_input: Vec<u32> = prompt_tokens.to_vec();
    let gen_start = std::time::Instant::now();
    let mut prefill_secs = 0.0f64;
    let mut prefill_tokens = prompt_len;
    let mut cached_tokens = 0usize;

    for step in 0..max_new_tokens {
        let logits = if step == 0 {
            if let Some(session) = prefix_cache.as_deref_mut() {
                let tool_value = tool_defs.map(|defs| serde_json::Value::Array(defs.to_vec()));
                let forward =
                    |ids: &[u32], cache: &mut ferrisres::model::model_mapper::DenseKvCache| {
                        model.forward_cached_gpu(ids, cache, &gpu)
                    };
                let out = session.prefill_with(
                    model,
                    prompt_tokens,
                    capacity,
                    tool_system,
                    tool_value.as_ref(),
                    encode_text,
                    &forward,
                );
                info!(
                    event = "prefix_cache",
                    hit = out.cached_tokens > 0,
                    cached_tokens = out.cached_tokens,
                    prefill_tokens = out.prefill_tokens,
                    tool_prefix_hit_len = out.tool_prefix_hit_len,
                    tool_prefix_hit_tools = out.tool_prefix_hit_tools,
                    prompt_tokens = prompt_tokens.len(),
                    source = ?out.source,
                    device = "gpu",
                    "Prefix KV cache {}: {} cached, {} prefilled of {} prompt tokens (tool prefix: {} tokens / {} tools)",
                    if out.cached_tokens > 0 { "hit" } else { "miss" },
                    out.cached_tokens,
                    out.prefill_tokens,
                    prompt_tokens.len(),
                    out.tool_prefix_hit_len,
                    out.tool_prefix_hit_tools,
                );
                cache = out.cache;
                cached_tokens = out.cached_tokens;
                prefill_tokens = out.prefill_tokens;
                prefill_secs = gen_start.elapsed().as_secs_f64();
                out.logits
            } else {
                let input = std::mem::take(&mut next_input);
                let out = model.forward_cached_gpu(&input, &mut cache, &gpu);
                prefill_secs = gen_start.elapsed().as_secs_f64();
                out
            }
        } else {
            let input = std::mem::take(&mut next_input);
            model.forward_cached_gpu(&input, &mut cache, &gpu)
        };
        let mut logits = logits;
        let next_token = processor.process_and_sample(&mut logits) as u32;
        processor.record_token(next_token);

        all_tokens.push(next_token);
        if let Some(stop_len) = ferrisres::inference::cpu_generator::matched_stop_len(
            &all_tokens[prompt_len..],
            stop_token_sequences,
        ) {
            all_tokens.truncate(all_tokens.len() - stop_len);
            break;
        }
        next_input = vec![next_token];
    }

    // Persist the prompt plus every token whose K/V the cache actually holds.
    // The last sampled token is not fed back when generation stops, so the
    // cache can be one row shorter than `all_tokens`.
    if let Some(session) = prefix_cache.as_deref_mut() {
        let cache_len = cache.len;
        if cache_len <= all_tokens.len() {
            match session.persist(model, &all_tokens[..cache_len], &cache) {
                Ok(()) => info!(
                    event = "prefix_cache_persisted",
                    tokens = cache_len,
                    device = "gpu",
                    "Persisted the extended KV prefix"
                ),
                Err(err) => warn!(
                    event = "prefix_cache_persist_skipped",
                    error = %err,
                    "Extended KV prefix was not persisted"
                ),
            }
        }
    }

    let total_secs = gen_start.elapsed().as_secs_f64();
    let decode_secs = (total_secs - prefill_secs).max(1e-9);
    let generated = all_tokens.len().saturating_sub(prompt_len);
    info!(
        event = "gpu_gguf_perf",
        adapter = gpu.adapter_name(),
        software = gpu.software,
        prompt_len,
        prefill_tokens,
        cached_tokens,
        generated,
        prefill_ms = (prefill_secs * 1000.0) as u64,
        decode_ms = (decode_secs * 1000.0) as u64,
        prompt_tok_s = prompt_len as f64 / prefill_secs.max(1e-9),
        decode_tok_s = generated as f64 / decode_secs,
        "Vulkan GGUF generation performance"
    );
    Ok(Some(all_tokens[prompt_len..].to_vec()))
}

/// Runs the model's `forward()` in a loop, sampling one token at a time.
/// Returns the generated token IDs (excluding the prompt tokens).
fn generate_cpu(
    model: &ModelTeacher,
    prompt_tokens: &[u32],
    max_new_tokens: usize,
    logit: &ferrisres::inference::LogitProcessorConfig,
    eos_token_id: Option<u32>,
    stop_token_sequences: &[Vec<u32>],
    prefix_cache: Option<&mut ferrisres::inference::tool_prefix_cache::ToolPrefixSession>,
    tool_system: Option<&str>,
    tool_defs: Option<&[serde_json::Value]>,
    encode_text: &dyn Fn(&str) -> Vec<u32>,
    kv_cache_kind: KvCacheKind,
    speculative: Option<&ferrisres::inference::speculative::SpeculativeConfig>,
) -> anyhow::Result<Vec<u32>> {
    generate_cpu_streaming(
        model,
        prompt_tokens,
        max_new_tokens,
        logit,
        eos_token_id,
        stop_token_sequences,
        prefix_cache,
        tool_system,
        tool_defs,
        encode_text,
        kv_cache_kind,
        speculative,
        &mut |_| {},
    )
}

/// Materialise any backend into the exact f32 `DenseKvCache` shape the prefix
/// snapshot store writes.
fn backend_to_dense(
    model: &ModelTeacher,
    cache: &dyn ferrisres::inference::CachedKv,
) -> ferrisres::model::model_mapper::DenseKvCache {
    let len = cache.len();
    let mut dense = model.new_kv_cache(len.max(1));
    for layer in 0..model.model().layers.len() {
        let (k, v) = cache.get_range(layer, 0, len);
        dense.append(layer, &k, &v);
    }
    dense
}

/// Copy a dense cache (for example a prefix snapshot restored by the dense
/// prefix store) into the selected backend, preserving f32 values on exact
/// backends and quantising once on lossy ones.
fn dense_to_backend(
    model: &ModelTeacher,
    dense: ferrisres::model::model_mapper::DenseKvCache,
    kind: KvCacheKind,
) -> anyhow::Result<Box<dyn ferrisres::inference::CachedKv>> {
    if kind == KvCacheKind::Dense {
        return Ok(Box::new(dense));
    }
    let len = dense.len();
    let mut out = model.new_kv_cache_backend(kind, dense.capacity())?;
    for layer in 0..model.model().layers.len() {
        let (k, v) = dense.get_range(layer, 0, len);
        out.append(layer, &k, &v);
    }
    Ok(out)
}

/// The KV-cached CPU decode loop with a per-accepted-token callback.
///
/// `on_token` receives the generated tokens (excluding the prompt) whenever a
/// token survives the EOS/stop checks, so an SSE handler can decode and send a
/// delta without waiting for the whole completion.
fn generate_cpu_streaming(
    model: &ModelTeacher,
    prompt_tokens: &[u32],
    max_new_tokens: usize,
    logit: &ferrisres::inference::LogitProcessorConfig,
    eos_token_id: Option<u32>,
    stop_token_sequences: &[Vec<u32>],
    mut prefix_cache: Option<&mut ferrisres::inference::tool_prefix_cache::ToolPrefixSession>,
    tool_system: Option<&str>,
    tool_defs: Option<&[serde_json::Value]>,
    encode_text: &dyn Fn(&str) -> Vec<u32>,
    kv_cache_kind: KvCacheKind,
    speculative: Option<&ferrisres::inference::speculative::SpeculativeConfig>,
    on_token: &mut dyn FnMut(&[u32]),
) -> anyhow::Result<Vec<u32>> {
    if let Some(spec) = speculative {
        if logit.temperature >= 1e-6 {
            anyhow::bail!(
                "spec_sampling_unsupported: speculative decoding is greedy-only; temperature must be 0 (got {})",
                logit.temperature
            );
        }
        let vs = model.model().config.vocab_size;
        return generate_speculative_full_forward(
            prompt_tokens,
            max_new_tokens,
            eos_token_id,
            vs,
            Some(spec),
            |ids| model.forward(ids),
        );
    }
    let mut processor = ferrisres::inference::LogitProcessor::new(logit.clone());
    processor.record_prompt(prompt_tokens);
    let mut all_tokens: Vec<u32> = prompt_tokens.to_vec();
    let prompt_len = prompt_tokens.len();
    let vs = model.model().config.vocab_size;

    // Incremental decode for architectures that support it: prefill the prompt
    // once, then feed one token per step instead of recomputing the prefix.
    // The opt-in prefix session replaces the full prefill with a cached prefix
    // plus a suffix-only run, but only on this same supported stack.
    let kv_capacity = prompt_len + max_new_tokens + 16;
    let mut kv_cache: Option<Box<dyn CachedKv>> = if model.supports_kv_cache() {
        Some(model.new_kv_cache_backend(kv_cache_kind, kv_capacity)?)
    } else {
        None
    };
    let mut next_input: Vec<u32> = prompt_tokens.to_vec();
    let gen_start = std::time::Instant::now();
    let mut prefill_secs = 0.0f64;

    for step in 0..max_new_tokens {
        let last_logits: Vec<f32> = if let Some(ref mut cache) = kv_cache {
            if step == 0 {
                if let Some(session) = prefix_cache.as_deref_mut() {
                    let tool_value = tool_defs.map(|defs| serde_json::Value::Array(defs.to_vec()));
                    let out = session.prefill(
                        model,
                        prompt_tokens,
                        kv_capacity,
                        tool_system,
                        tool_value.as_ref(),
                        encode_text,
                    );
                    info!(
                        event = "prefix_cache",
                        hit = out.cached_tokens > 0,
                        cached_tokens = out.cached_tokens,
                        prefill_tokens = out.prefill_tokens,
                        tool_prefix_hit_len = out.tool_prefix_hit_len,
                        tool_prefix_hit_tools = out.tool_prefix_hit_tools,
                        prompt_tokens = prompt_tokens.len(),
                        source = ?out.source,
                        "Prefix KV cache {}: {} cached, {} prefilled of {} prompt tokens (tool prefix: {} tokens / {} tools)",
                        if out.cached_tokens > 0 { "hit" } else { "miss" },
                        out.cached_tokens,
                        out.prefill_tokens,
                        prompt_tokens.len(),
                        out.tool_prefix_hit_len,
                        out.tool_prefix_hit_tools,
                    );
                    *cache = dense_to_backend(model, out.cache, kv_cache_kind)?;
                    next_input = Vec::new();
                    prefill_secs = gen_start.elapsed().as_secs_f64();
                    out.logits
                } else {
                    let out = model.forward_cached(&next_input, cache.as_mut());
                    next_input = Vec::new();
                    prefill_secs = gen_start.elapsed().as_secs_f64();
                    out
                }
            } else {
                let out = model.forward_cached(&next_input, cache.as_mut());
                next_input = Vec::new();
                out
            }
        } else {
            // Fallback: rerun the full prefix (Gemma sandwich/PLE/shared-KV).
            let logits = model.forward(&all_tokens);
            let last_offset = (all_tokens.len() - 1) * vs;
            logits[last_offset..last_offset + vs].to_vec()
        };

        if step == 0 && prefill_secs == 0.0 {
            prefill_secs = gen_start.elapsed().as_secs_f64();
        }

        // Diagnostic: dump top-5 logits on first 3 steps
        if step <= 2 && ferrisres::model::model_mapper::infer_diag_enabled() {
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

        // The same processor the generator paths use: penalties, temperature,
        // top-k, top-p, then sample.
        let mut logits = last_logits.to_vec();
        let next_token = processor.process_and_sample(&mut logits) as u32;
        processor.record_token(next_token);

        // Check EOS
        if let Some(eos) = eos_token_id {
            if next_token == eos {
                info!(event = "cpu_gen_eos", step = step, "Hit EOS token");
                break;
            }
        }

        all_tokens.push(next_token);
        if kv_cache.is_some() {
            next_input = vec![next_token];
        }

        if let Some(stop_len) = ferrisres::inference::cpu_generator::matched_stop_len(
            &all_tokens[prompt_len..],
            stop_token_sequences,
        ) {
            info!(event = "cpu_gen_stop", step = step, "Hit stop sequence");
            // Strip the matched stop tokens so the decoded text does not
            // contain the user-facing stop string (e.g. `<done>`).
            all_tokens.truncate(all_tokens.len() - stop_len);
            break;
        }

        on_token(&all_tokens[prompt_len..]);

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

    // Persist the prompt plus every token whose K/V the cache actually holds.
    // The last sampled token is not fed back when generation stops, so the
    // cache can be one row shorter than `all_tokens`.
    if let (Some(session), Some(cache)) = (prefix_cache.as_deref_mut(), kv_cache.as_ref()) {
        let cache_len = cache.len();
        if cache_len <= all_tokens.len() {
            let dense = backend_to_dense(model, cache.as_ref());
            match session.persist(model, &all_tokens[..cache_len], &dense) {
                Ok(()) => info!(
                    event = "prefix_cache_persisted",
                    tokens = cache_len,
                    "Persisted the extended KV prefix"
                ),
                Err(err) => warn!(
                    event = "prefix_cache_persist_skipped",
                    error = %err,
                    "Extended KV prefix was not persisted"
                ),
            }
        }
    }

    let total_secs = gen_start.elapsed().as_secs_f64();
    let decode_secs = (total_secs - prefill_secs).max(1e-9);
    let generated = all_tokens.len() - prompt_len;
    info!(
        event = "cpu_gen_perf",
        prompt_len,
        generated,
        prefill_ms = (prefill_secs * 1000.0) as u64,
        decode_ms = (decode_secs * 1000.0) as u64,
        prompt_tok_s = prompt_len as f64 / prefill_secs.max(1e-9),
        decode_tok_s = generated as f64 / decode_secs,
        "CPU generation performance"
    );
    info!(
        event = "cpu_gen_done",
        prompt_len = prompt_len,
        generated = all_tokens.len() - prompt_len,
        "Generation complete"
    );
    Ok(all_tokens[prompt_len..].to_vec())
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

/// Which file supplies the GGUF tokenizer, if any.
///
/// `--tokenizer gguf` means "use --model-path"; an explicit `.gguf` path is
/// used directly; and a `--model-format gguf` model auto-detects its own
/// tokenizer when no `--tokenizer` was given.
fn gguf_tokenizer_source(
    tokenizer: Option<&str>,
    model_path: Option<&str>,
    model_format: &str,
) -> Option<String> {
    match tokenizer {
        Some("gguf") | Some("GGUF") => model_path.map(str::to_string),
        Some(path) if path.to_ascii_lowercase().ends_with(".gguf") => Some(path.to_string()),
        Some(_) => None,
        None if model_format.eq_ignore_ascii_case("gguf") => model_path.map(str::to_string),
        None => None,
    }
}

/// Resolve stop strings to token ids for a GGUF tokenizer.
fn resolve_stop_sequences_gguf(
    tokenizer: &ferrisres::model::gguf_tokenizer::GgufTokenizer,
    stops: &[String],
) -> Vec<Vec<u32>> {
    stops
        .iter()
        .filter(|stop| !stop.is_empty())
        .filter_map(|stop| match tokenizer.token_id(stop) {
            Some(id) => Some(vec![id]),
            None => {
                let ids = tokenizer.encode_stop_sequence(stop);
                if ids.is_empty() {
                    None
                } else {
                    Some(ids)
                }
            }
        })
        .collect()
}

/// Resolve stop strings to token ids for a HuggingFace tokenizer.
///
/// Single special tokens (`<done>`, `</tool_call>`, `<eos>`) hit the
/// special-token map and become a one-id sequence. Anything else falls back to
/// BPE/byte encoding, so a multi-token stop is still matched on the generated
/// token tail without decoding output every step.
fn resolve_stop_sequences_hf(tokenizer: &HfTokenizer, stops: &[String]) -> Vec<Vec<u32>> {
    stops
        .iter()
        .filter(|stop| !stop.is_empty())
        .filter_map(|stop| match tokenizer.token_id(stop) {
            Some(id) => Some(vec![id]),
            None => {
                let ids = tokenizer.encode_stop_sequence(stop);
                if ids.is_empty() {
                    None
                } else {
                    Some(ids)
                }
            }
        })
        .collect()
}

/// Resolve stop strings with the byte-level fallback tokenizer.
fn resolve_stop_sequences_simple(tokenizer: &SimpleTokenizer, stops: &[String]) -> Vec<Vec<u32>> {
    stops
        .iter()
        .filter(|stop| !stop.is_empty())
        .map(|stop| tokenizer.encode(stop))
        .filter(|ids| !ids.is_empty())
        .collect()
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
    sampling: &SamplingArgs,
    temperature: f32,
    visits: usize,
    stop_sequences: &[String],
    stop_token_sequences: &[Vec<u32>],
    mtp: bool,
    mtp_draft_tokens: usize,
    speculative: Option<ferrisres::inference::speculative::SpeculativeConfig>,
) -> anyhow::Result<Vec<u32>> {
    use ferrisres::inference::{CpuGenerateConfig, CpuTokenGenerator};

    let logit = sampling.to_logit_config(temperature)?;
    let max_kv_len = prompt_tokens.len() + max_new_tokens + 8;
    let mut generator = CpuTokenGenerator::new(model, max_kv_len);
    let config = CpuGenerateConfig {
        temperature: logit.temperature,
        top_k: logit.top_k,
        top_p: logit.top_p,
        repetition_penalty: logit.repetition_penalty,
        frequency_penalty: logit.frequency_penalty,
        presence_penalty: logit.presence_penalty,
        repetition_window: logit.repetition_window,
        seed: logit.seed,
        max_tokens: max_new_tokens,
        max_kv_len,
        visits,
        stop_sequences: if stop_sequences.is_empty() {
            None
        } else {
            Some(stop_sequences.to_vec())
        },
        stop_token_sequences: Some(stop_token_sequences.to_vec()),
        mtp_draft_tokens: if mtp { mtp_draft_tokens.max(1) } else { 0 },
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
    let tokens = generator
        .generate(prompt_tokens, &config)
        .map_err(|e| anyhow::anyhow!("CPU generator decode failed: {}", e))?;
    if let Some(stats) = generator.mtp_stats() {
        info!(
            event = "mtp_decode_stats",
            draft_tokens = stats.draft_tokens,
            rounds = stats.rounds,
            proposed = stats.proposed,
            accepted = stats.accepted,
            acceptance_rate = stats.acceptance_rate(),
            tokens_per_step = stats.tokens_per_step(),
            decode_tokens_per_sec = stats.tokens_per_sec(),
            generated_tokens = tokens.len(),
            "MTP speculative decode metrics"
        );
    }
    info!(
        event = "cpu_generator_complete",
        generated_tokens = tokens.len(),
        visits,
        "CpuTokenGenerator decode complete"
    );
    Ok(tokens)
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
    let mut decoder =
        SpeculativeDecoder::new(spec_cfg.clone()).map_err(|e| anyhow::anyhow!("{}", e))?;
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
    prefix_cache: Option<&mut ferrisres::inference::prefix_cache_wiring::PrefixSession>,
    stop_token_sequences: &[Vec<u32>],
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
    // With --prefix-cache a shared prefix comes from the cache and only the
    // suffix runs through the model; without it this is the same full prefill
    // as before.
    let t0 = std::time::Instant::now();
    let (mut cache, logits) = if let Some(session) = prefix_cache {
        let out = session.prefill(model, prompt_tokens);
        info!(
            event = "prefix_cache",
            hit = out.covered_len > 0,
            covered_tokens = out.covered_len,
            prefilled_tokens = out.prefilled_tokens,
            prompt_tokens = prompt_tokens.len(),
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
    let last_logits = logits.as_slice();

    // Sample first token from prefill
    let first_token = sample_token(last_logits, temperature);
    all_tokens.push(first_token);
    if let Some(stop_len) = ferrisres::inference::cpu_generator::matched_stop_len(
        &all_tokens[prompt_tokens.len()..],
        stop_token_sequences,
    ) {
        all_tokens.truncate(all_tokens.len() - stop_len);
        return all_tokens[prompt_tokens.len()..].to_vec();
    }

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

        if let Some(stop_len) = ferrisres::inference::cpu_generator::matched_stop_len(
            &all_tokens[prompt_tokens.len()..],
            stop_token_sequences,
        ) {
            info!(event = "student_gen_stop", step, "Hit stop sequence");
            // Strip the matched stop tokens so the decoded text does not
            // contain the user-facing stop string (e.g. `<done>`).
            all_tokens.truncate(all_tokens.len() - stop_len);
            break;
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

/// Real, reversible A/B trial: frozen base vs LoRA sidecar on a probe set.
#[allow(clippy::too_many_arguments)]
async fn cmd_trial(
    model_path: String,
    config_name: String,
    config_path: Option<String>,
    model_format: String,
    tokenizer_path: Option<String>,
    adapter: String,
    probes_path: String,
    min_improvement: f32,
    json: bool,
    kv_cache: Option<KvCacheKind>,
    engine: EnginePreset,
) -> anyhow::Result<()> {
    use ferrisres::inference::trial::{ProbeSet, RealTrialEvaluator, TrialEvaluator};

    // Resolve and validate the selection so `trial` accepts the same runtime
    // axes as `infer`/`serve`. The teacher-forced evaluator currently scores
    // through the dense forward; a non-dense selection is reported, not
    // silently applied.
    let engine_cfg = resolve_engine(engine, kv_cache)?;
    if engine_cfg.kv_cache != KvCacheKind::Dense {
        warn!(
            event = "kv_cache_unused",
            backend = engine_cfg.kv_cache.as_str(),
            "trial scores through the dense forward; the KV selection is accepted for CLI \
             parity but does not change the measured logits"
        );
    }

    let config = if let Some(ref cp) = config_path {
        ModelConfig::from_config_file(std::path::Path::new(cp))
            .map_err(|e| anyhow::anyhow!("Config load failed: {}", e))?
    } else {
        resolve_model_config(&config_name)?
    };

    let path = std::path::Path::new(&model_path);
    let mut model = match model_format.as_str() {
        "gguf" => load_gguf_model(path, config.clone())
            .map_err(|e| anyhow::anyhow!("GGUF load failed: {}", e))?,
        "safetensors" => {
            let mmaped = ferrisres::model::safetensors::MmapedSafetensors::open(path)
                .map_err(|e| anyhow::anyhow!("mmap failed: {:?}", e))?;
            model_mapper::MappedModel::from_mmap(config.clone(), &mmaped)
                .map_err(|e| anyhow::anyhow!("safetensors load failed: {}", e))?
        }
        other => anyhow::bail!("unknown model format '{}'; use gguf or safetensors", other),
    };

    model
        .load_lora_sidecar(std::path::Path::new(&adapter))
        .map_err(|e| anyhow::anyhow!("LoRA sidecar load failed: {}", e))?;
    let sidecar = model
        .lora_sidecar
        .as_ref()
        .expect("load_lora_sidecar attaches a sidecar");
    let adapter_summary = serde_json::json!({
        "path": adapter,
        "adapters": sidecar.num_adapters(),
        "params": sidecar.total_params(),
        "target_modules": sidecar.target_modules(),
    });

    let probes = match tokenizer_path {
        Some(tp) => {
            let tokenizer = HfTokenizer::from_tokenizer_json(std::path::Path::new(&tp))
                .map_err(|e| anyhow::anyhow!("tokenizer load failed: {}", e))?;
            ProbeSet::from_jsonl_with(std::path::Path::new(&probes_path), |text| {
                tokenizer.encode(text)
            })
        }
        None => ProbeSet::from_jsonl(std::path::Path::new(&probes_path)),
    }
    .map_err(|e| anyhow::anyhow!("probe set: {}", e))?;

    // Fingerprint the frozen base *before* any trial, then again after the
    // evaluator has restored the disabled state. Equal vectors prove the base
    // forward was not perturbed.
    let first_probe = probes.probes()[0].clone();
    model.set_lora_enabled(false);
    let base_before = ModelTeacher::new(model.clone()).forward(&first_probe);

    let evaluator =
        RealTrialEvaluator::new(model.clone(), probes).with_min_improvement(min_improvement);
    let report = evaluator
        .evaluate()
        .map_err(|e| anyhow::anyhow!("trial failed: {}", e))?;

    model.set_lora_enabled(false);
    let base_after = ModelTeacher::new(model.clone()).forward(&first_probe);
    let base_unchanged = base_before == base_after;

    if json {
        let out = serde_json::json!({
            "adapter": adapter_summary,
            "report": report,
            "base_unchanged": base_unchanged,
            "base_logits_compared": base_before.len(),
        });
        println!("{}", serde_json::to_string_pretty(&out)?);
        return Ok(());
    }

    println!("=== FerrisRes weight trial ===");
    println!("adapter: {}", adapter);
    println!(
        "  {} adapter(s), {} params, targets {:?}",
        sidecar.num_adapters(),
        sidecar.total_params(),
        sidecar.target_modules()
    );
    println!(
        "probes: {} ({} scored token predictions)",
        report.samples, report.tokens_evaluated
    );
    println!(
        "baseline: loss {:.6}  perplexity {:.4}",
        report.baseline_loss,
        report.baseline_perplexity()
    );
    println!(
        "trial:    loss {:.6}  perplexity {:.4}",
        report.trial_loss,
        report.trial_perplexity()
    );
    println!(
        "delta:    {:+.6}  (negative = lower loss / better quality)",
        report.delta
    );
    println!("verdict:  {}", report.verdict);
    for p in &report.per_probe {
        println!(
            "  probe {:>3}: baseline {:.6}  trial {:.6}  delta {:+.6}  ({} tok)",
            p.index, p.baseline_loss, p.trial_loss, p.delta, p.tokens
        );
    }
    println!(
        "base unchanged after trial: {} ({} logits compared bit-for-bit)",
        base_unchanged,
        base_before.len()
    );
    if report.passed {
        println!(
            "NOTE: a pass is evidence for the candidate. To ship, merge it into \
             the base, re-quantise, and re-evaluate the merged artefact."
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cmd_eval_results(
    dataset_id: String,
    task_id: String,
    value: f64,
    revision: Option<String>,
    date: Option<String>,
    source_url: Option<String>,
    source_name: Option<String>,
    source_user: Option<String>,
    source_org: Option<String>,
    notes: Option<String>,
    out_dir: std::path::PathBuf,
    filename: Option<String>,
) -> anyhow::Result<()> {
    let source = if source_url.is_some()
        || source_name.is_some()
        || source_user.is_some()
        || source_org.is_some()
    {
        Some(EvalSource {
            url: source_url.unwrap_or_default(),
            name: source_name,
            user: source_user,
            org: source_org,
        })
    } else {
        None
    };

    let result = EvalResult {
        dataset: EvalDataset {
            id: dataset_id,
            task_id,
            revision,
        },
        value,
        verify_token: None,
        date,
        source,
        notes,
    };

    let path = eval_results::write_entry(&out_dir, filename.as_deref(), &result)
        .map_err(anyhow::Error::from)?;
    println!("wrote {}", path.display());
    Ok(())
}

async fn cmd_eval_native(
    checkpoint: String,
    data: String,
    data_format: DataFormat,
    seq_len: usize,
    windows: usize,
    device: String,
    precision: Option<String>,
    ternary_group_size: usize,
    json: Option<String>,
    eval_results: Option<String>,
) -> anyhow::Result<()> {
    use ferrisres::training::native_eval::{evaluate, NativeEvalOptions};
    use ferrisres::training::ternary::Precision;

    let data_format = match data_format {
        DataFormat::Tokens => "tokens".to_string(),
        other => format!("{:?}", other).to_lowercase(),
    };
    let precision = precision
        .map(|value| value.parse::<Precision>())
        .transpose()
        .map_err(|error: String| anyhow::anyhow!(error))?;

    let options = NativeEvalOptions {
        checkpoint: std::path::PathBuf::from(&checkpoint),
        data: std::path::PathBuf::from(&data),
        data_format,
        seq_len,
        windows,
        device,
        precision,
        ternary_group_size,
        expect_mtp_loss_weight: None,
        expect_rirope: None,
    };
    let report = evaluate(&options)
        .await
        .map_err(|error| anyhow::anyhow!("{}", error))?;

    let rirope = report
        .rirope
        .map(|spec| {
            format!(
                "{:?}(block_size={}, anchor_stride={:?})",
                spec.kind, spec.block_size, spec.anchor_stride
            )
        })
        .unwrap_or_else(|| "none".to_string());
    let mtp = report
        .mtp_loss_weight
        .map(|weight| format!("{weight}"))
        .unwrap_or_else(|| "none".to_string());
    let config = &report.config;

    println!(
        "native eval: checkpoint={} step={}",
        report.checkpoint.display(),
        report.step
    );
    println!(
        "precision={} adapter=\"{}\"",
        report.precision.as_str(),
        report.adapter
    );
    println!(
        "model: hidden={} layers={} heads={} kv_heads={} head_dim={} intermediate={} vocab={} max_seq={} visits={} experts={} tied={} attention={}",
        config.hidden,
        config.num_layers,
        config.num_heads,
        config.num_kv_heads,
        config.head_dim,
        config.intermediate,
        config.vocab,
        config.max_seq,
        config.visits,
        config.experts,
        config.tie_embeddings,
        config.attention.name()
    );
    println!("features: mtp_loss_weight={} rirope={}", mtp, rirope);
    println!(
        "data: path={} seq_len={} windows={} tokens={}",
        report.data.display(),
        report.seq_len,
        report.windows,
        report.tokens_evaluated
    );
    println!(
        "cross_entropy: mean={:.6} min={:.6} max={:.6} perplexity={:.6}",
        report.mean_ce, report.min_ce, report.max_ce, report.perplexity
    );
    println!(
        "windows_ce: [{}]",
        report
            .per_window_ce
            .iter()
            .map(|value| format!("{value:.6}"))
            .collect::<Vec<_>>()
            .join(", ")
    );

    if let Some(path) = json {
        let path = std::path::PathBuf::from(path);
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let value = serde_json::json!({
            "command": "eval-native",
            "checkpoint": report.checkpoint.display().to_string(),
            "data": report.data.display().to_string(),
            "step": report.step,
            "precision": report.precision.as_str(),
            "adapter": report.adapter,
            "config": {
                "hidden": config.hidden,
                "num_layers": config.num_layers,
                "num_heads": config.num_heads,
                "num_kv_heads": config.num_kv_heads,
                "head_dim": config.head_dim,
                "intermediate": config.intermediate,
                "vocab": config.vocab,
                "max_seq": config.max_seq,
                "visits": config.visits,
                "experts": config.experts,
                "tie_embeddings": config.tie_embeddings,
                "attention": config.attention.name(),
            },
            "mtp_loss_weight": report.mtp_loss_weight,
            "rirope": report.rirope.map(|spec| serde_json::json!({
                "kind": match spec.kind {
                    ferrisres::training::rirope::ReindexKind::BlockLocal => "block_local",
                    ferrisres::training::rirope::ReindexKind::SlidingWindow => "sliding_window",
                },
                "block_size": spec.block_size,
                "anchor_stride": spec.anchor_stride,
            })),
            "seq_len": report.seq_len,
            "windows": report.windows,
            "tokens_evaluated": report.tokens_evaluated,
            "mean_cross_entropy": report.mean_ce,
            "perplexity": report.perplexity,
            "min_window_cross_entropy": report.min_ce,
            "max_window_cross_entropy": report.max_ce,
            "per_window_cross_entropy": report.per_window_ce,
        });
        std::fs::write(&path, serde_json::to_string_pretty(&value)?)?;
        println!("wrote {}", path.display());
    }

    if let Some(out_dir) = eval_results {
        let notes = format!(
            "{}. native eval: step={} precision={} seq_len={} windows={} tokens={} \
             perplexity={:.6} min_window_ce={:.6} max_window_ce={:.6} mtp_loss_weight={} \
             rirope={} adapter={} data={}",
            "Held-out cross-entropy from ferrisres eval-native",
            report.step,
            report.precision.as_str(),
            report.seq_len,
            report.windows,
            report.tokens_evaluated,
            report.perplexity,
            report.min_ce,
            report.max_ce,
            mtp,
            rirope,
            report.adapter,
            report.data.display()
        );
        let result = EvalResult {
            dataset: EvalDataset {
                id: "ferrisres/native-heldout".to_string(),
                task_id: "cross_entropy".to_string(),
                revision: None,
            },
            value: report.mean_ce as f64,
            verify_token: None,
            date: None,
            source: None,
            notes: Some(notes),
        };
        let path =
            eval_results::write_entry(&out_dir, None, &result).map_err(anyhow::Error::from)?;
        println!("wrote {}", path.display());
    }

    Ok(())
}

async fn cmd_evaluate(
    model_path: Option<String>,
    config_name: String,
    model_format: String,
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
        model_format,
        text.expect("legacy path requires --text"),
    )
    .await
}

async fn cmd_evaluate_legacy_gemma(
    model_path: String,
    config_name: String,
    model_format: String,
    text: String,
) -> anyhow::Result<()> {
    info!(
        event = "ferrisres_evaluation",
        "=== FerrisRes Evaluation ==="
    );

    let spec = resolve_teacher_spec(&config_name, &model_path, &model_format)?;
    let config = spec.to_model_config();

    let path = std::path::Path::new(&model_path);
    let model = match model_format.as_str() {
        "gguf" => load_gguf_model(path, config.clone()),
        "safetensors" => load_mmap_model(path, config.clone()),
        other => anyhow::bail!(
            "Unknown model format: '{}'. Use 'gguf' or 'safetensors'.",
            other
        ),
    }
    .map_err(|e| anyhow::anyhow!("Failed to load model: {}", e))?;

    let teacher = ModelTeacher::new(model);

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

/// Compute LoRA A and B gradients for a single projection across multiple tokens.
///
/// LoRA forward: y = Wx + scaling * B @ (A @ x)
/// dL/dA[r][d] = scaling * Σ_t (Σ_o B[o][r] · d_y[t][o]) · x[t][d]
/// dL/dB[o][r] = scaling * Σ_t d_y[t][o] · (Σ_d A[r][d] · x[t][d])
///
/// `input`: [seq * in_f] — input to the projection
/// Compute LoRA gradients for a single adapter.
/// `input`: [seq * in_f] — activations from forward pass
/// `d_output`: [seq * out_f] — gradient signal (may be truncated from d_hidden)
fn compute_lora_grad(
    lora_layer: &ferrisres::training::lora::LoraLayer,
    input: &[f32],
    d_output: &[f32],
    seq: usize,
    _hd: usize,
) -> (Vec<f32>, Vec<f32>) {
    let rank = lora_layer.rank();
    let in_f = lora_layer.in_features();
    let out_f = lora_layer.out_features();
    let scaling = lora_layer.scaling();
    let b = lora_layer.lora_b();
    let a = lora_layer.lora_a();

    let mut ga = vec![0.0f32; rank * in_f];
    let mut gb = vec![0.0f32; out_f * rank];

    // d_output has stride out_f (possibly truncated from hd)
    let actual_seq = seq
        .min(input.len() / in_f.max(1))
        .min(d_output.len() / out_f.max(1));

    for r in 0..rank {
        for d in 0..in_f {
            let mut grad = 0.0f32;
            for t in 0..actual_seq {
                let mut btdy = 0.0f32;
                for o in 0..out_f {
                    btdy += b[o * rank + r] * d_output[t * out_f + o];
                }
                grad += btdy * input[t * in_f + d];
            }
            ga[r * in_f + d] = scaling * grad;
        }
    }

    for o in 0..out_f {
        for r in 0..rank {
            let mut grad = 0.0f32;
            for t in 0..actual_seq {
                let mut ax_r = 0.0f32;
                for d in 0..in_f {
                    ax_r += a[r * in_f + d] * input[t * in_f + d];
                }
                grad += d_output[t * out_f + o] * ax_r;
            }
            gb[o * rank + r] = scaling * grad;
        }
    }

    (ga, gb)
}

/// Compute LoRA gradient for a single token.
/// `input`: [in_f], `d_output`: [out_f]
fn compute_lora_grad_single(
    lora_layer: &ferrisres::training::lora::LoraLayer,
    input: &[f32],
    d_output: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    let rank = lora_layer.rank();
    let in_f = lora_layer.in_features();
    let out_f = lora_layer.out_features();
    let scaling = lora_layer.scaling();
    let b = lora_layer.lora_b();
    let a = lora_layer.lora_a();

    let mut ga = vec![0.0f32; rank * in_f];
    let mut gb = vec![0.0f32; out_f * rank];

    for r in 0..rank {
        for d in 0..in_f {
            let mut btdy = 0.0f32;
            for o in 0..out_f.min(d_output.len()) {
                btdy += b[o * rank + r] * d_output[o];
            }
            ga[r * in_f + d] = scaling * btdy * input[d];
        }
    }

    for o in 0..out_f.min(d_output.len()) {
        for r in 0..rank {
            let mut ax_r = 0.0f32;
            for d in 0..in_f.min(input.len()) {
                ax_r += a[r * in_f + d] * input[d];
            }
            gb[o * rank + r] = scaling * d_output[o] * ax_r;
        }
    }

    (ga, gb)
}

/// Accumulate LoRA gradients. If entry exists, adds; otherwise pushes new.
fn accumulate_lora_grad(
    grads: &mut Vec<(usize, String, Vec<f32>, Vec<f32>)>,
    layer_idx: usize,
    module_name: &str,
    ga: Vec<f32>,
    gb: Vec<f32>,
    total_norm: &mut f32,
) {
    if let Some((_, _, existing_a, existing_b)) = grads
        .iter_mut()
        .find(|(li, mn, _, _)| *li == layer_idx && mn == module_name)
    {
        for (i, v) in ga.iter().enumerate() {
            existing_a[i] += v;
            *total_norm += v * v;
        }
        for (i, v) in gb.iter().enumerate() {
            existing_b[i] += v;
            *total_norm += v * v;
        }
    } else {
        *total_norm += ga.iter().chain(gb.iter()).map(|x| x * x).sum::<f32>();
        grads.push((layer_idx, module_name.to_string(), ga, gb));
    }
}

/// Truncate d_hidden [seq × hd] to [seq × out_dim] for Q/K/V projections.
fn truncate_grad(d_hidden: &[f32], seq: usize, out_dim: usize, hd: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; seq * out_dim];
    for t in 0..seq {
        let src_off = t * hd;
        let dst_off = t * out_dim;
        let copy_len = out_dim.min(hd).min(d_hidden.len().saturating_sub(src_off));
        for d in 0..copy_len {
            out[dst_off + d] = d_hidden[src_off + d];
        }
    }
    out
}

#[cfg(test)]
mod cli_tests {
    use super::*;

    fn infer_args(extra: &[&str]) -> Vec<String> {
        let mut args = vec![
            "ferrisres".to_string(),
            "infer".to_string(),
            "--model-path".to_string(),
            "model.gguf".to_string(),
            "--prompt".to_string(),
            "hi".to_string(),
        ];
        args.extend(extra.iter().map(|s| s.to_string()));
        args
    }

    fn assert_persona_once(prompt: &str) {
        assert_eq!(
            prompt
                .matches(ferrisres::inference::persona::DEFAULT_PERSONA)
                .count(),
            1,
            "{prompt}"
        );
    }

    #[test]
    fn infer_plain_prompt_gets_the_default_persona_once() {
        let prompt = build_infer_prompt("Hello.", None, None, None, false, None, None);
        assert_persona_once(&prompt);
        assert!(prompt.contains("Hello."));
    }

    #[test]
    fn infer_template_prompt_gets_the_default_persona_once() {
        let prompt = build_infer_prompt("Hello.", Some("chatml"), None, None, false, None, None);
        assert_persona_once(&prompt);
        assert!(prompt.contains("Hello."));
    }

    #[test]
    fn infer_agentic_tool_prompt_gets_the_default_persona_once() {
        let tools = serde_json::json!([{
            "type": "function",
            "function": {"name": "math_eval", "parameters": {"type": "object"}}
        }]);
        let prompt = build_infer_prompt("Hello.", None, Some(&tools), None, false, None, None);
        assert_persona_once(&prompt);
        assert!(prompt.contains("math_eval"), "{prompt}");
    }

    #[test]
    fn infer_explicit_system_prompt_replaces_the_default_persona() {
        let prompt = build_infer_prompt(
            "Hello.",
            Some("chatml"),
            None,
            Some("Be terse."),
            false,
            None,
            None,
        );
        assert!(prompt.contains("Be terse."), "{prompt}");
        assert!(
            !prompt.contains(ferrisres::inference::persona::DEFAULT_PERSONA),
            "{prompt}"
        );
    }

    #[test]
    fn infer_no_default_persona_flag_removes_it() {
        let prompt = build_infer_prompt("Hello.", None, None, None, true, None, None);
        assert!(
            !prompt.contains(ferrisres::inference::persona::DEFAULT_PERSONA),
            "{prompt}"
        );
        assert!(prompt.contains("Hello."));
    }

    fn identity(nick: &str, roles: &str, project: &str) -> ferrisres::training::Identity {
        ferrisres::training::Identity::parse(&format!("{nick}!{roles}@{project}")).unwrap()
    }

    #[test]
    fn infer_identity_defaults_the_agent_from_the_principal_project() {
        let (agent, principal) =
            resolve_identities(Some("alice!approver+admin@ferrisres"), None).unwrap();
        assert_eq!(
            principal.unwrap().render(),
            "alice!approver+admin@ferrisres"
        );
        assert_eq!(agent.unwrap().render(), "ferrisres!service@ferrisres");

        let (agent, principal) =
            resolve_identities(Some("bob!member@other"), Some("helper!service@other")).unwrap();
        assert_eq!(principal.unwrap().render(), "bob!member@other");
        assert_eq!(
            agent.unwrap().render(),
            "helper!service@other",
            "an explicit --agent wins over the default"
        );

        let (agent, principal) = resolve_identities(None, None).unwrap();
        assert!(agent.is_none() && principal.is_none());
        assert!(resolve_identities(Some("Alice!admin@ferrisres"), None).is_err());
        assert!(resolve_identities(None, Some("agent!wizard@ferrisres")).is_err());
    }

    #[test]
    fn infer_tool_prompt_carries_identity_lines_in_v2_system_and_user_spans() {
        let tools = serde_json::json!([{
            "type": "function",
            "function": {"name": "math_eval", "parameters": {"type": "object"}}
        }]);
        let agent = identity("ferrisres", "service", "ferrisres");
        let principal = identity("alice", "admin+approver", "ferrisres");
        let prompt = build_infer_prompt(
            "What is 2+3*4?",
            None,
            Some(&tools),
            None,
            false,
            Some(&agent),
            Some(&principal),
        );
        assert!(
            prompt.starts_with("<system>\nferrisres!service@ferrisres> "),
            "{prompt}"
        );
        assert!(
            prompt.contains("<user>\nalice!approver+admin@ferrisres> "),
            "{prompt}"
        );
        assert!(!prompt.contains("<plan>"), "{prompt}");
        assert!(prompt.contains("<tool>"), "{prompt}");
    }

    #[test]
    fn infer_plain_and_templated_prompts_carry_identity_lines() {
        let agent = identity("ferrisres", "service", "ferrisres");
        let principal = identity("alice", "admin+approver", "ferrisres");

        let plain = build_infer_prompt(
            "What is 2+2?",
            None,
            None,
            Some("Be terse."),
            false,
            Some(&agent),
            Some(&principal),
        );
        assert_eq!(
            plain,
            "ferrisres!service@ferrisres> Be terse.\n\nalice!approver+admin@ferrisres> What is 2+2?"
        );

        let templated = build_infer_prompt(
            "What is 2+2?",
            Some("chatml"),
            None,
            Some("Be terse."),
            false,
            Some(&agent),
            Some(&principal),
        );
        assert!(
            templated
                .contains("<|im_start|>system\nferrisres!service@ferrisres> Be terse.<|im_end|>"),
            "{templated}"
        );
        assert!(
            templated.contains(
                "<|im_start|>user\nalice!approver+admin@ferrisres> What is 2+2?<|im_end|>"
            ),
            "{templated}"
        );
    }

    #[test]
    fn infer_parses_principal_and_agent_flags() {
        let cli = Cli::try_parse_from(infer_args(&[
            "--principal",
            "alice!admin@ferrisres",
            "--agent",
            "ferrisres!service@ferrisres",
        ]))
        .unwrap();
        match cli.command {
            Commands::Infer {
                principal, agent, ..
            } => {
                assert_eq!(principal.as_deref(), Some("alice!admin@ferrisres"));
                assert_eq!(agent.as_deref(), Some("ferrisres!service@ferrisres"));
            }
            _ => panic!("expected infer"),
        }
    }

    #[test]
    fn model_definition_flag_conflicts_with_config() {
        assert!(
            Cli::try_parse_from(infer_args(&[
                "--model-definition",
                "definition.json",
                "--config",
                "qwen2-7b",
            ]))
            .is_err(),
            "--model-definition and --config are mutually exclusive"
        );
        assert!(
            Cli::try_parse_from(infer_args(&[
                "--model-definition",
                "definition.json",
                "--config-path",
                "config.json",
            ]))
            .is_err(),
            "--model-definition and --config-path are mutually exclusive"
        );
        let cli = Cli::try_parse_from(infer_args(&[
            "--model-definition",
            "definition.json",
            "--model-format",
            "gguf",
        ]))
        .expect("model definition alone parses");
        match cli.command {
            Commands::Infer {
                model_definition, ..
            } => assert_eq!(model_definition.as_deref(), Some("definition.json")),
            _ => panic!("expected infer"),
        }
    }

    #[test]
    fn parses_kv_cache_and_engine_flags() {
        let cli = Cli::try_parse_from(infer_args(&[
            "--kv-cache",
            "turboquant",
            "--engine",
            "memory",
        ]))
        .expect("parse");
        match cli.command {
            Commands::Infer {
                kv_cache, engine, ..
            } => {
                assert_eq!(kv_cache, Some(KvCacheKind::Turboquant));
                assert_eq!(engine, EnginePreset::Memory);
            }
            _ => panic!("expected infer"),
        }
    }

    #[test]
    fn parses_every_kv_cache_value_including_two_phase() {
        for value in [
            "dense",
            "basic",
            "turboquant",
            "recurrent",
            "hull",
            "two_phase",
            "paged",
        ] {
            let cli = Cli::try_parse_from(infer_args(&["--kv-cache", value]))
                .unwrap_or_else(|e| panic!("{value}: {e}"));
            match cli.command {
                Commands::Infer { kv_cache, .. } => {
                    assert_eq!(kv_cache.unwrap().as_str(), value)
                }
                _ => panic!("expected infer"),
            }
        }
    }

    #[test]
    fn rejects_unknown_kv_cache() {
        assert!(Cli::try_parse_from(infer_args(&["--kv-cache", "magic"])).is_err());
    }

    fn train_exchange_timeout(extra: &[&str]) -> Result<u64, clap::Error> {
        let mut args = vec!["ferrisres".to_string(), "train".to_string()];
        args.extend(extra.iter().map(|s| s.to_string()));
        match Cli::try_parse_from(&args)?.command {
            Commands::Train {
                exchange_timeout, ..
            } => Ok(exchange_timeout),
            _ => panic!("expected train"),
        }
    }

    #[test]
    fn exchange_timeout_defaults_to_the_unchanged_sixty_seconds() {
        let secs = train_exchange_timeout(&[]).expect("train parses without the flag");
        assert_eq!(secs, 60);
        assert_eq!(
            std::time::Duration::from_secs(secs),
            ferrisres::multi_gpu::DEFAULT_EXCHANGE_TIMEOUT,
            "the CLI default must stay the historical barrier deadline"
        );
    }

    #[test]
    fn exchange_timeout_parses_seconds() {
        let secs = train_exchange_timeout(&["--exchange-timeout", "300"]).expect("parse 300");
        assert_eq!(secs, 300);
    }

    #[test]
    fn exchange_timeout_below_ten_seconds_is_refused() {
        let error = train_exchange_timeout(&["--exchange-timeout", "9"])
            .expect_err("a deadline below the floor must not parse");
        assert!(
            error.to_string().contains("exchange-timeout"),
            "the refusal must name the flag: {error}"
        );
    }

    #[test]
    fn auto_and_presets_never_select_lossy_unless_memory() {
        let auto = EngineConfig::resolve(EnginePreset::Auto, None);
        assert_eq!(auto.kv_cache, KvCacheKind::Dense);
        let agentic = EngineConfig::resolve(EnginePreset::Agentic, None);
        assert_eq!(agentic.kv_cache, KvCacheKind::Dense);
        let speed = EngineConfig::resolve(EnginePreset::Speed, None);
        assert_eq!(speed.kv_cache, KvCacheKind::Dense);
        let memory = EngineConfig::resolve(EnginePreset::Memory, None);
        assert_eq!(memory.kv_cache, KvCacheKind::Turboquant);
        let explicit = EngineConfig::resolve(EnginePreset::Auto, Some(KvCacheKind::Basic));
        assert_eq!(explicit.kv_cache, KvCacheKind::Basic);
        assert!(explicit.kv_cache_from_flag);
    }

    fn convert_args(extra: &[&str]) -> Vec<String> {
        let mut args = vec![
            "ferrisres".to_string(),
            "convert".to_string(),
            "--input".to_string(),
            "model.gguf".to_string(),
            "--output".to_string(),
            "model.frs".to_string(),
        ];
        args.extend(extra.iter().map(|s| s.to_string()));
        args
    }

    fn convert_test_dir(name: &str) -> std::path::PathBuf {
        let dir =
            std::env::temp_dir().join(format!("frs-convert-cli-{}-{}", name, std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create test dir");
        dir
    }

    #[test]
    fn convert_defaults_to_one_visit() {
        match Cli::try_parse_from(convert_args(&[]))
            .expect("parse")
            .command
        {
            Commands::Convert {
                visits,
                config,
                config_path,
                max_seq,
                ..
            } => {
                assert_eq!(visits, 1);
                assert_eq!(config, "e2b");
                assert!(config_path.is_none());
                assert!(max_seq.is_none());
            }
            _ => panic!("expected convert"),
        }
    }

    #[test]
    fn convert_parses_visits_config_path_and_max_seq() {
        match Cli::try_parse_from(convert_args(&[
            "--visits",
            "4",
            "--config",
            "smollm2-135m",
            "--config-path",
            "config.json",
            "--max-seq",
            "4096",
        ]))
        .expect("parse")
        .command
        {
            Commands::Convert {
                visits,
                config,
                config_path,
                max_seq,
                ..
            } => {
                assert_eq!(visits, 4);
                assert_eq!(config, "smollm2-135m");
                assert_eq!(config_path.as_deref(), Some("config.json"));
                assert_eq!(max_seq, Some(4096));
            }
            _ => panic!("expected convert"),
        }
    }

    #[test]
    fn convert_parses_loop_range() {
        match Cli::try_parse_from(convert_args(&["--loop-range", "2..6", "--visits", "3"]))
            .expect("parse")
            .command
        {
            Commands::Convert {
                visits, loop_range, ..
            } => {
                assert_eq!(visits, 3);
                assert_eq!(loop_range.as_deref(), Some("2..6"));
            }
            _ => panic!("expected convert"),
        }
    }

    #[test]
    fn parse_loop_range_names_bad_specs() {
        assert_eq!(parse_loop_range("2..6").expect("valid"), (2, 6));
        assert_eq!(parse_loop_range(" 0 .. 4 ").expect("valid"), (0, 4));

        let err = parse_loop_range("2").unwrap_err().to_string();
        assert!(err.contains("START..END"), "{err}");

        let err = parse_loop_range("6..2").unwrap_err().to_string();
        assert!(err.contains("empty"), "{err}");

        let err = parse_loop_range("a..b").unwrap_err().to_string();
        assert!(err.contains("number"), "{err}");
    }

    #[test]
    fn parse_loop_schedule_parses_segments_and_names_bad_specs() {
        assert_eq!(
            parse_loop_schedule("2..4@3,4..6@2").expect("valid"),
            vec![(2, 4, Some(3)), (4, 6, Some(2))]
        );
        assert_eq!(
            parse_loop_schedule(" 2..6 ").expect("valid"),
            vec![(2, 6, None)]
        );
        assert_eq!(
            parse_loop_schedule("2..4@3,4..6").expect("valid"),
            vec![(2, 4, Some(3)), (4, 6, None)]
        );

        let err = parse_loop_schedule("2").unwrap_err().to_string();
        assert!(err.contains("START..END[@VISITS]"), "{err}");

        let err = parse_loop_schedule("6..2@3").unwrap_err().to_string();
        assert!(err.contains("empty"), "{err}");

        let err = parse_loop_schedule("2..6@x").unwrap_err().to_string();
        assert!(err.contains("number"), "{err}");

        let err = parse_loop_schedule("2..6@0").unwrap_err().to_string();
        assert!(err.contains("> 0"), "{err}");

        let err = parse_loop_schedule("2..4@3,,4..6").unwrap_err().to_string();
        assert!(err.contains("empty segment"), "{err}");
    }

    #[test]
    fn convert_validation_names_zero_visits() {
        let dir = convert_test_dir("zero-visits");
        let input = dir.join("in.gguf");
        std::fs::write(&input, b"GGUF").expect("seed input");
        let error = validate_convert_request(&input, &dir.join("out.frs"), 0)
            .expect_err("visits=0 must be refused");
        assert!(error.to_string().contains("--visits"), "{error}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn convert_validation_refuses_missing_input() {
        let dir = convert_test_dir("missing-input");
        let error = validate_convert_request(&dir.join("absent.gguf"), &dir.join("out.frs"), 1)
            .expect_err("a missing input must be refused");
        assert!(error.to_string().contains("does not exist"), "{error}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn convert_validation_refuses_existing_output() {
        let dir = convert_test_dir("existing-output");
        let input = dir.join("in.gguf");
        let output = dir.join("out.frs");
        std::fs::write(&input, b"GGUF").expect("seed input");
        std::fs::write(&output, b"keep").expect("seed output");
        let error = validate_convert_request(&input, &output, 1)
            .expect_err("an existing output must be refused");
        assert!(error.to_string().contains("already exists"), "{error}");
        std::fs::remove_dir_all(&dir).ok();
    }
    use clap::Parser;

    /// `--config qwen3-1.7b` must parse and resolve to a dense teacher with
    /// no expert path. This is the CLI half of the test; the mapping half is
    /// in `model_mapper::tests`.
    #[test]
    fn test_cli_config_qwen3_1_7b_parses() {
        let cli = Cli::try_parse_from([
            "ferrisres",
            "distill",
            "--model-path",
            "Qwen3-1.7B.Q4_K_M.gguf",
            "--config",
            "qwen3-1.7b",
        ])
        .expect("qwen3-1.7b must parse");
        match cli.command {
            Commands::Distill { config, .. } => assert_eq!(config, "qwen3-1.7b"),
            _ => panic!("expected Distill"),
        }
        let spec = TeacherSpec::from_config_name("qwen3-1.7b").unwrap();
        assert!(spec.experts.is_none());
        assert_eq!(spec.to_model_config().num_experts, 1);
    }

    #[test]
    fn test_cli_config_qwen3_0_6b_parses() {
        let cli = Cli::try_parse_from([
            "ferrisres",
            "distill",
            "--model-path",
            "Qwen3-0.6B.Q4_K_M.gguf",
            "--config",
            "qwen3-0.6b",
        ])
        .expect("qwen3-0.6b must parse");
        match cli.command {
            Commands::Distill { config, .. } => assert_eq!(config, "qwen3-0.6b"),
            _ => panic!("expected Distill"),
        }
        let spec = TeacherSpec::from_config_name("qwen3-0.6b").unwrap();
        assert!(spec.experts.is_none());
        assert_eq!(spec.to_model_config().num_experts, 1);
    }

    #[test]
    fn test_cli_evaluate_qwen3_0_6b_gguf_parses() {
        let cli = Cli::try_parse_from([
            "ferrisres",
            "evaluate",
            "--model-path",
            "Qwen3-0.6B.Q4_K_M.gguf",
            "--config",
            "qwen3-0.6b",
            "--model-format",
            "gguf",
            "--text",
            "hello",
        ])
        .expect("evaluate with qwen3-0.6b must parse");
        match cli.command {
            Commands::Evaluate {
                config,
                model_format,
                ..
            } => {
                assert_eq!(config, "qwen3-0.6b");
                assert_eq!(model_format, "gguf");
            }
            _ => panic!("expected Evaluate"),
        }
    }
}
