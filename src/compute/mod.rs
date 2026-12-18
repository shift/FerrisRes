pub mod adapter;
pub mod async_pipeline;
pub mod buffer;
pub mod cache;
pub mod distributed;
pub mod hardware;
pub mod kernels;
pub mod memory;
pub mod params_pool;
pub mod pipeline;
pub mod profile;
pub mod transport;
pub mod turboquant;

pub use buffer::GpuBuffer;
pub use cache::{BlockCache, PipelineScheduler, PipelineStage};
pub use kernels::causal_conv1d::{CausalConv1d, CausalConv1dOp, CausalConv1dRef};
pub use kernels::causal_mask::CausalMaskOp;
pub use kernels::eda::EdaRouterOp;
pub use kernels::elementwise::ElementWiseOp;
pub use kernels::flash_decode::FlashDecodeOp;
pub use kernels::flash_decode::FlashDecodeTiledOp;
pub use kernels::fused_patch_embed::FusedPatchEmbedOp;
pub use kernels::im2col::Im2ColOp;
pub use kernels::matmul::MatMulDoubleBufferOp;
pub use kernels::matmul::MatMulOp;
pub use kernels::moe::{MoEExpertOp, MoEGatingOp, MoePackedExpertOp};
pub use kernels::rmsnorm::RmsNormOp;
pub use kernels::rope::RopeOp;
pub use kernels::softmax::SoftmaxOp;
pub use kernels::tome_merge::TomeMergeOp;
pub use memory::{
    BorrowedBufferPool, ComputeDispatcher, DeviceMemoryPhase, MemoryBudget, MemoryPool,
    TiledCompute,
};
pub use pipeline::WgpuCompute;
