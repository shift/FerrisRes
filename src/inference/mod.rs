pub mod abstraction_engine;
pub mod acp;
pub mod block_draft;
pub mod circular_kv;
pub mod cognitive_pipeline;
pub mod concept_memory;
pub mod consolidation;
pub mod context_extension;
pub mod context_notes;
pub mod cpu_generator;
pub mod cross_modal;
pub mod decs;
pub mod diff_llm_computer;
pub mod domain_detector;
pub mod ee;
pub mod emergence_benchmark;
pub mod episodic_memory;
pub mod generator;
pub mod head_dispatcher;
pub mod host_tools;
pub mod hull_kv_cache;
pub mod intrinsic_motivation;
pub mod kv_cache;
pub mod llm_computer;
pub mod logit_processors;
pub mod lsp_tools;
pub mod matryoshka;
pub mod mirror_test;
pub mod model_prefix_cache;
pub mod model_time;
pub mod paca;
pub mod paged_attention;
pub mod prefix_cache_wiring;
pub mod prefix_kv_cache;
pub mod pdf_ingestion;
pub mod persona;
pub mod plan_cache;
pub mod plan_executor;
pub mod proactive_controller;
pub mod prompt_templates;
pub mod rag;
pub mod recurrent_kv;
pub mod sampling;
pub mod science2;
pub mod scientific;
pub mod self_modification_guard;
pub mod speculative;
pub mod student_kv_cache;
pub mod subgoal_generator;
pub mod tactile;
pub mod token_merging;
pub mod tool_bootstrapper;
pub mod tool_creation;
pub mod tool_prefix_cache;
pub mod tool_search;
pub mod tool_usage_tracker;
pub mod trial;
pub mod tts_stream;
pub mod turboquant_kv;
pub mod two_phase;
pub mod unified_generator;
pub mod video_compression;
pub mod vision_tool;
pub mod vla;
pub mod wasm_sandbox;

pub use cached_kv::{
    build_uniform, candidate_matrix, ensure_prefix_supported, CachedKv, EngineConfig, EnginePreset,
    KvCacheError, KvCacheKind, KvCacheStatus, STUDENT_PATH_ONLY,
};
pub use cpu_generator::{CpuGenerateConfig, CpuLayerKVCache, CpuModelKVCache, CpuTokenGenerator};

pub use cognitive_pipeline::{
    CalmResult, CognitiveGenerationResult, CognitivePipeline, CognitivePipelineConfig,
    ToolExecutionResult,
};
pub use context_extension::{
    AttentionSinkManager, ContextExtensionConfig, ContextExtensionEngine, ExtensionMethod,
    YarnParams,
};
pub use decs::{DecsConfig, DecsOptimizer, ReasoningChain, ReasoningMetrics, StopReason};
pub use diff_llm_computer::{
    DiffLlmComputer, DiffLlmComputerConfig, DiffMemoryBank, DiffProgramResult, DiffStepResult,
    OpLogits,
};
pub use episodic_memory::{
    Episode, EpisodeOutcome, EpisodicMemory, EpisodicMemoryConfig, EpisodicMemoryStats,
    RetrievedEpisode, ToolTrace,
};
pub use generator::{GenerateConfig, TokenGenerator};
pub use head_dispatcher::{
    AstGrammarHead, ComposableHead, HeadDispatcher, HeadFrame, HeadState,
};
pub use hull_kv_cache::{Attention2D, HullKVCache, Point2D};
pub use kv_cache::{LayerKVCache, ModelKVCache};
pub use llm_computer::{CalmInstruction, CalmOp, LlmComputer, LlmComputerConfig, VmState};
pub use logit_processors::{LogitProcessor, LogitProcessorConfig, TokenHistory};
pub use matryoshka::ElasticRagStore;
pub use paca::{ClusterAssignment, ClusterMethod, PacaConfig, PacaEngine};
pub use persona::DEFAULT_PERSONA;
pub use prompt_templates::{ChatMessage, PromptTemplateRegistry, Role, TemplateFormat};
pub use rag::{
    cosine_similarity, Document, InContextLearner, RagConfig, RagStore, RetrievalMethod,
    RetrievedDocument,
};
pub use sampling::{sample_argmax, sample_temperature, sample_top_k, sample_top_p};
pub use token_merging::{cosine_sim, ToMeConfig, ToMeMerger, TokenSizes};
pub use tool_search::{
    parse_tool_call_blocks, SelectedTool, Tool, ToolCall, ToolRegistry, ToolResult,
    ToolSearchConfig,
};
pub use two_phase::{GenerationState, KVCache, Sampler, TwoPhaseConfig, TwoPhaseInference};
pub mod adaptive_blocks;
pub mod buddy_moe;
pub mod cached_kv;
pub mod compressed_kv;
pub mod covo;
pub mod elastic_expert;
pub mod fdal;
pub mod positional_uncertainty;
pub mod prescope;
pub mod skill_kb;
