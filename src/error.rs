use thiserror::Error;

#[derive(Error, Debug)]
pub enum FerrisResError {
    #[error("GPU error: {0}")]
    Gpu(String),

    #[error("Tensor shape error: {0}")]
    Shape(String),

    #[error("Device error: {0}")]
    Device(String),

    #[error("Shader compilation error: {0}")]
    Shader(String),

    #[error("Out of memory: {0}")]
    OOM(String),

    #[error("Not supported: {0}")]
    Unsupported(String),

    /// A checkpoint was trained at a different precision than the run that
    /// tries to resume it. Mixing them silently would train a different model.
    #[error("precision mismatch: {0}")]
    PrecisionMismatch(String),

    /// A checkpoint's loop/MoE/tied-head shape differs from the run that tries
    /// to resume it. Reinterpreting the weights would silently train another
    /// architecture.
    #[error("architecture mismatch: {0}")]
    ArchitectureMismatch(String),

    /// A checkpoint's loop KV mode (`kv_sharing` / `local_window`) differs from
    /// the run that tries to load it. KV sharing is learned behaviour, so
    /// decoding a per-visit model shared (or the reverse) silently evaluates a
    /// different architecture.
    #[error("kv sharing mismatch: {0}")]
    KvSharingMismatch(String),

    /// A checkpoint tensor required by an opt-in loader feature is missing or
    /// ambiguous. Refusing is safer than silently falling back to another
    /// weight format.
    #[error("checkpoint tensor error: {0}")]
    CheckpointTensor(String),

    /// Training produced a non-finite metric. This is a terminal condition:
    /// the run stops here rather than spending more compute on a model whose
    /// loss or activations already contain NaN or infinity.
    #[error("training diverged at step {step}: {metric} = {value}")]
    TrainingDiverged {
        step: u64,
        metric: String,
        value: f32,
    },
}

impl From<std::io::Error> for FerrisResError {
    fn from(e: std::io::Error) -> Self {
        FerrisResError::Device(format!("IO error: {}", e))
    }
}

impl From<String> for FerrisResError {
    fn from(e: String) -> Self {
        FerrisResError::Shape(e)
    }
}

pub type Result<T> = std::result::Result<T, FerrisResError>;
