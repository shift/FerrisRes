pub mod autodiff;
pub mod cluster;
pub mod compute;
pub mod corpus;
pub mod device;
pub mod edit;
pub mod error;
pub mod eval;
pub mod eval_results;
pub mod in_weights_wasm;
pub mod inference;
pub mod model;
pub mod multi_gpu;
pub mod netguard;
pub mod overlay;
pub mod tensor;
pub mod tokenizer;
pub mod training;

pub use compute::turboquant::{
    OutlierChannelSplitter, TurboQuantConfig, TurboQuantEngine, TurboQuantError,
};
pub use compute::{
    ComputeDispatcher, FusedPatchEmbedOp, GpuBuffer, MatMulDoubleBufferOp, MemoryBudget,
    MemoryPool, TiledCompute, WgpuCompute,
};
pub use device::{Capability, DeviceProfile};
pub use error::{FerrisResError, Result};
pub use inference::rag::{ElasticRagStore, EmbedProfile};
pub use inference::sampling::{sample_argmax, sample_temperature, sample_top_k, sample_top_p};
pub use inference::unified_generator::{UnifiedGenerateConfig, UnifiedTokenGenerator};
pub use inference::{
    GenerateConfig, GenerationState, KVCache, LayerKVCache, LogitProcessor, LogitProcessorConfig,
    ModelKVCache, PacaConfig, PacaEngine, PromptTemplateRegistry, Sampler, TemplateFormat,
    ToMeConfig, ToMeMerger, TokenGenerator, TwoPhaseConfig, TwoPhaseInference,
};
pub use model::dispatcher::{AnyModel, AnyModelConfig, ArchitectureHint, DetectedArchitecture};
pub use model::{
    BlockAttnResConfig, BlockAttnResModel, ImagePreprocessor, LMHead, ModelShard, QuantDtype,
    QuantizedBuffer, ShardManager, SimpleTokenizer, TokenEmbedding, VisionConfig, VisionEncoder,
};
pub use tensor::{GpuTensor, Tensor};
pub use training::lora::{LoraConfig, LoraLayer, LoraManager};
pub use training::{AdamOptimizer, CrossEntropyLoss, SgdOptimizer};
pub mod security;
pub mod server;
pub mod supervisor;
pub mod synthetic;
pub use security::{
    armor::ArmorConfig, armor::ArmorError, armor::ArmorFileConfig, armor::ArmorLayer,
    armor::SecurityVerdict, armor::ViolationRecord, armor::ViolationSource,
};
