use wgpu::{Adapter, Device, Queue, ShaderModule, ComputePipeline};
use crate::error::{FerrisResError, Result};
use crate::device::{DeviceProfile, Capability};

/// The backends that adapter enumeration and selection use.
///
/// `WgpuCompute::new()` enumerates the same set, so an index printed by
/// `ferrisres devices` always refers to the list a training run sees.
pub fn device_backends() -> wgpu::Backends {
    wgpu::Backends::VULKAN | wgpu::Backends::METAL | wgpu::Backends::DX12
}

fn new_instance() -> wgpu::Instance {
    wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: device_backends(),
        flags: wgpu::InstanceFlags::default(),
        memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
        backend_options: wgpu::BackendOptions::default(),
        display: None,
    })
}

/// One row of `ferrisres devices`.
#[derive(Debug, Clone, serde::Serialize)]
pub struct AdapterListing {
    /// Position after sorting by name; this is the value `WGPU_ADAPTER_INDEX`
    /// takes.
    pub index: usize,
    pub name: String,
    /// Discrete / Integrated / Virtual / Cpu / Other.
    pub kind: String,
    pub backend: String,
    pub max_buffer: u64,
    /// `DeviceType::Cpu`; skipped by selection unless `FERRISRES_ALLOW_SOFTWARE=1`.
    pub software: bool,
    /// PCI bus id when the backend exposes one (for example `0000:3b:00.0`).
    ///
    /// Two cards of the same model share `name`, so this is the only field that
    /// tells a run record which physical device a rank took.
    pub bus_id: Option<String>,
}

fn kind_label(kind: wgpu::DeviceType) -> &'static str {
    match kind {
        wgpu::DeviceType::DiscreteGpu => "Discrete",
        wgpu::DeviceType::IntegratedGpu => "Integrated",
        wgpu::DeviceType::VirtualGpu => "Virtual",
        wgpu::DeviceType::Cpu => "Cpu",
        wgpu::DeviceType::Other => "Other",
    }
}

/// Sort adapters by name so `WGPU_ADAPTER_INDEX` means the same thing in every
/// process and every run, whatever order the loader enumerates them in.
fn sorted_adapters(adapters: Vec<Adapter>) -> Vec<Adapter> {
    let mut entries: Vec<(String, String, Adapter)> = adapters
        .into_iter()
        .map(|adapter| {
            let info = adapter.get_info();
            (info.name.clone(), info.device_pci_bus_id.clone(), adapter)
        })
        .collect();
    // Name, then bus id: two identical cards must not swap places between
    // processes, or rank 0 and rank 1 disagree about which device they took.
    entries.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    entries.into_iter().map(|(_, _, adapter)| adapter).collect()
}

/// Enumerate every adapter on the configured backends, sorted by name.
pub async fn list_adapters() -> Result<Vec<AdapterListing>> {
    let instance = new_instance();
    let adapters = sorted_adapters(instance.enumerate_adapters(device_backends()).await);
    Ok(adapters
        .into_iter()
        .enumerate()
        .map(|(index, adapter)| {
            let info = adapter.get_info();
            let limits = adapter.limits();
            AdapterListing {
                index,
                name: info.name.clone(),
                kind: kind_label(info.device_type).to_string(),
                backend: format!("{:?}", info.backend).to_lowercase(),
                max_buffer: limits.max_buffer_size,
                software: info.device_type == wgpu::DeviceType::Cpu,
                bus_id: if info.device_pci_bus_id.trim().is_empty() {
                    None
                } else {
                    Some(info.device_pci_bus_id.trim().to_string())
                },
            }
        })
        .collect())
}

/// Choose an adapter index from a name-sorted list.
///
/// `requested` counts positions *after* software filtering, matching
/// `WGPU_ADAPTER_INDEX`. The error names the usable count and every usable
/// adapter, so an out-of-range launch is diagnosable from the log alone.
pub fn pick_adapter(
    names: &[String],
    kinds: &[wgpu::DeviceType],
    requested: usize,
    allow_software: bool,
) -> Result<usize> {
    let usable: Vec<usize> = names
        .iter()
        .zip(kinds.iter())
        .enumerate()
        .filter(|(_, (_, kind))| allow_software || **kind != wgpu::DeviceType::Cpu)
        .map(|(i, _)| i)
        .collect();

    if let Some(&index) = usable.get(requested) {
        return Ok(index);
    }

    let listed = if usable.is_empty() {
        "none".to_string()
    } else {
        usable
            .iter()
            .map(|&i| names[i].as_str())
            .collect::<Vec<_>>()
            .join(", ")
    };
    Err(FerrisResError::Device(format!(
        "WGPU_ADAPTER_INDEX={} is out of range: {} usable adapter(s) after software filtering: [{}]",
        requested,
        usable.len(),
        listed
    )))
}

fn env_flag(name: &str) -> bool {
    matches!(
        std::env::var(name).as_deref(),
        Ok("1") | Ok("true") | Ok("TRUE") | Ok("yes")
    )
}

/// Runtime compute parameters optimized for detected hardware
#[derive(Debug, Clone)]
pub struct ComputeParams {
    /// Recommended workgroup size for compute shaders
    pub workgroup_size: u32,
    /// Recommended tile size for matrix operations (height, width)
    pub tile_size: (u32, u32),
    /// Recommended batch size for inference
    pub batch_size: u32,
    /// Whether to use async compute pipelines
    pub use_async: bool,
}

impl Default for ComputeParams {
    fn default() -> Self {
        Self {
            workgroup_size: 64,
            tile_size: (16, 16),
            batch_size: 1,
            use_async: false,
        }
    }
}

pub struct WgpuCompute {
    device: Device,
    queue: Queue,
    adapter: Adapter,
    pipeline: Option<ComputePipeline>,
}

impl WgpuCompute {
    pub async fn new() -> Result<Self> {
        let instance = new_instance();

        // `WGPU_ADAPTER_INDEX` selects a specific adapter, which is how two
        // training processes share a dual-GPU host without both landing on the
        // first device. Without it, keep the historical HighPerformance request.
        let adapter = match std::env::var("WGPU_ADAPTER_INDEX") {
            Ok(raw) => {
                let requested = raw.trim().parse::<usize>().map_err(|_| {
                    FerrisResError::Device(format!(
                        "WGPU_ADAPTER_INDEX must be a non-negative integer, got {:?}",
                        raw
                    ))
                })?;
                let adapters =
                    sorted_adapters(instance.enumerate_adapters(device_backends()).await);
                let names: Vec<String> =
                    adapters.iter().map(|a| a.get_info().name).collect();
                let kinds: Vec<wgpu::DeviceType> =
                    adapters.iter().map(|a| a.get_info().device_type).collect();
                let index = pick_adapter(
                    &names,
                    &kinds,
                    requested,
                    env_flag("FERRISRES_ALLOW_SOFTWARE"),
                )?;
                adapters.into_iter().nth(index).ok_or_else(|| {
                    FerrisResError::Device(format!(
                        "WGPU_ADAPTER_INDEX={} resolved to {} but the adapter list changed",
                        requested, index
                    ))
                })?
            }
            Err(_) => instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    force_fallback_adapter: false,
                    compatible_surface: None,
                })
                .await
                .map_err(|e| {
                    FerrisResError::Device(format!("Failed to find adapter: {}", e))
                })?,
        };

        // The selected device is part of the run record: two identical cards
        // share a name, so the bus id is what proves which one this process
        // took.
        let info = adapter.get_info();
        tracing::info!(
            event = "adapter_selected",
            "Adapter: {} ({:?}, bus {})",
            info.name,
            info.backend,
            if info.device_pci_bus_id.trim().is_empty() {
                "unknown"
            } else {
                info.device_pci_bus_id.trim()
            }
        );

        let required_features = if adapter.features().contains(wgpu::Features::IMMEDIATES) {
            wgpu::Features::IMMEDIATES
        } else {
            wgpu::Features::empty()
        };

        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("FerrisRes Device"),
                    required_features,
                    required_limits: wgpu::Limits::default(),
                    memory_hints: wgpu::MemoryHints::default(),
                    trace: wgpu::Trace::Off,
                    experimental_features: wgpu::ExperimentalFeatures::disabled(),
                },
            )
            .await
            .map_err(|e| FerrisResError::Device(format!("Failed to request device: {}", e)))?;

        Ok(Self {
            device,
            queue,
            adapter,
            pipeline: None,
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn queue(&self) -> &Queue {
        &self.queue
    }

    pub fn adapter(&self) -> &Adapter {
        &self.adapter
    }

    pub fn adapter_info(&self) -> wgpu::AdapterInfo {
        self.adapter.get_info()
    }

    pub fn adapter_limits(&self) -> wgpu::Limits {
        self.adapter.limits()
    }

    pub fn detect_capability(&self) -> Capability {
        let limits = self.adapter_limits();
        let info = self.adapter_info();
        Capability::detect()
            .with_adapter_limits(&limits, &info)
    }
    
    /// Get optimized compute parameters based on detected hardware
    pub fn get_optimal_params(&self) -> ComputeParams {
        let capability = self.detect_capability();
        let profile = DeviceProfile::from_vram_and_kind(
            capability.vram_mb, 
            capability.gpu_kind
        );
        
        ComputeParams {
            workgroup_size: profile.recommended_workgroup_size(
                capability.max_compute_invocations_per_workgroup
            ),
            tile_size: profile.recommended_tile_size(),
            batch_size: profile.recommended_batch_size(),
            use_async: matches!(profile, DeviceProfile::HighEnd | DeviceProfile::MidRange),
        }
    }

    pub fn detect_profile(&self) -> DeviceProfile {
        // Priority 1: FERRIS_DEVICE_PROFILE env var override.
        if let Some(profile) = DeviceProfile::from_env() {
            return profile;
        }

        // Priority 2: Vulkan/ash capability detection.
        let cap = self.detect_capability();
        let profile = DeviceProfile::from_vram_and_kind(cap.vram_mb, cap.gpu_kind);

        // Priority 3 (implicit): DeviceProfile::Integrated is the fallback inside
        // from_vram_and_kind when no discrete GPU is found.

        // Emit startup summary log.
        let adapter_info = self.adapter_info();
        tracing::info!(event = "ferrisres_device_profile", "=== FerrisRes Device Profile ===");
        tracing::info!(event = "gpu", "  GPU: {}", adapter_info.name);
        tracing::info!(event = "profile", "  Profile: {:?}", profile);
        tracing::info!(event = "compute_mode", "  Compute mode: {:?}", profile.compute_mode());
        tracing::info!(event = "batch_size", "  Batch size: {}", profile.recommended_batch_size());
        tracing::info!(event = "cache_size_mb", "  Cache size: {} MB", profile.cache_size() / (1024 * 1024));
        tracing::info!(event = "", "================================");

        profile
    }

    pub fn create_shader_module(&self, wgsl: &str) -> Result<ShaderModule> {
        Ok(self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("FerrisRes Shader"),
            source: wgpu::ShaderSource::Wgsl(wgsl.into()),
        }))
    }

    pub fn create_compute_pipeline(
        &mut self,
        shader: &ShaderModule,
        entry_point: &str,
    ) -> Result<ComputePipeline> {
        let layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Compute Pipeline Layout"),
                bind_group_layouts: &[],
                immediate_size: 0,
            });

        let pipeline = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("Compute Pipeline"),
                layout: Some(&layout),
                module: shader,
                entry_point: Some(entry_point),
                cache: None,
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            });

        self.pipeline = Some(pipeline.clone());
        Ok(pipeline)
    }
}
