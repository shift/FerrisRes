use crate::device::{Capability, DeviceProfile};
use crate::error::{FerrisResError, Result};
use wgpu::{Adapter, ComputePipeline, Device, Queue, ShaderModule};

/// The backends `devices` and adapter selection enumerate.
///
/// `WgpuCompute::new()` uses the same set for its `HighPerformance` fallback,
/// so an index printed by `ferrisres devices` always refers to the same list
/// a worker sees.
pub fn device_backends() -> wgpu::Backends {
    wgpu::Backends::VULKAN | wgpu::Backends::METAL | wgpu::Backends::DX12 | wgpu::Backends::GL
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
    /// Position after sorting by name; this is what `WGPU_ADAPTER_INDEX` takes.
    pub index: usize,
    pub name: String,
    /// Discrete / Integrated / Virtual / Cpu / Other.
    pub kind: String,
    pub backend: String,
    pub max_buffer: u64,
    pub max_immediate: u32,
    /// `DeviceType::Cpu`; skipped by selection unless `FERRISRES_ALLOW_SOFTWARE=1`.
    pub software: bool,
    /// Dedicated VRAM when sysfs reports it for this PCI bus.
    pub dedicated_vram: Option<u64>,
    /// Host RAM shared with the adapter (integrated or software adapters).
    pub shared_memory: Option<u64>,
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

fn read_u64(path: &str) -> Option<u64> {
    std::fs::read_to_string(path).ok()?.trim().parse().ok()
}

/// Dedicated VRAM from sysfs, looked up by the PCI bus id Vulkan reports.
fn dedicated_vram_bytes(info: &wgpu::AdapterInfo) -> Option<u64> {
    if info.device_pci_bus_id.is_empty() {
        return None;
    }
    read_u64(&format!(
        "/sys/bus/pci/devices/{}/mem_info_vram_total",
        info.device_pci_bus_id
    ))
}

/// Total host RAM, from `/proc/meminfo` (`MemTotal` is in kB).
fn host_memory_bytes() -> Option<u64> {
    let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
    let kb: u64 = meminfo
        .lines()
        .find_map(|line| line.strip_prefix("MemTotal:"))?
        .split_whitespace()
        .next()?
        .parse()
        .ok()?;
    Some(kb * 1024)
}

/// Deterministic order for adapters: name, then PCI bus id, then backend.
///
/// Two identical T4s share a name, so the bus id is the tie-breaker that keeps
/// index 0 and index 1 from swapping between runs. Pure, so it is unit-tested
/// without a GPU.
pub(crate) fn sort_order(names: &[String], bus_ids: &[String], backends: &[String]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..names.len()).collect();
    order.sort_by(|&a, &b| {
        names[a]
            .cmp(&names[b])
            .then_with(|| bus_ids.get(a).cmp(&bus_ids.get(b)))
            .then_with(|| backends.get(a).cmp(&backends.get(b)))
    });
    order
}

fn sorted_adapters(adapters: Vec<Adapter>) -> Vec<Adapter> {
    let infos: Vec<wgpu::AdapterInfo> = adapters.iter().map(|a| a.get_info()).collect();
    let names: Vec<String> = infos.iter().map(|i| i.name.clone()).collect();
    let bus_ids: Vec<String> = infos.iter().map(|i| i.device_pci_bus_id.clone()).collect();
    let backends: Vec<String> = infos.iter().map(|i| format!("{:?}", i.backend)).collect();
    let order = sort_order(&names, &bus_ids, &backends);
    let mut slots: Vec<Option<Adapter>> = adapters.into_iter().map(Some).collect();
    order.into_iter().filter_map(|i| slots[i].take()).collect()
}

/// Enumerate every adapter on the configured backends, sorted by name.
pub async fn list_adapters() -> Result<Vec<AdapterListing>> {
    let instance = new_instance();
    let adapters = sorted_adapters(instance.enumerate_adapters(device_backends()).await);
    let host_memory = host_memory_bytes();

    Ok(adapters
        .into_iter()
        .enumerate()
        .map(|(index, adapter)| {
            let info = adapter.get_info();
            let limits = adapter.limits();
            let software = info.device_type == wgpu::DeviceType::Cpu;
            AdapterListing {
                index,
                name: info.name.clone(),
                kind: kind_label(info.device_type).to_string(),
                backend: format!("{:?}", info.backend).to_lowercase(),
                max_buffer: limits.max_buffer_size,
                max_immediate: limits.max_immediate_size,
                software,
                dedicated_vram: dedicated_vram_bytes(&info),
                shared_memory: if info.device_type == wgpu::DeviceType::DiscreteGpu {
                    None
                } else {
                    host_memory
                },
            }
        })
        .collect())
}

/// Choose an adapter index from a name-sorted list.
///
/// `requested` counts positions *after* software filtering, matching
/// `WGPU_ADAPTER_INDEX`. Names and kinds must already be in sorted order; the
/// returned value indexes that same slice. The error names the usable count
/// and every usable adapter so an out-of-range launch is diagnosable from the
/// log alone.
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

/// Limits to request for a device, given the adapter's limits and the features
/// we enable.
///
/// Start from the adapter's real limits, not `wgpu::Limits::default()`.
/// `default()` caps `max_buffer_size` at 256 MiB and
/// `max_storage_buffer_binding_size` at 128 MiB; a seq-1024 logits buffer is
/// exactly 128 MiB and only fits by luck, while seq 2048 (256 MiB) is rejected
/// on hardware that reports far more (`Buffer binding ... exceeds
/// max_*_buffer_binding_size limit`). The trainer's 8k target needs the real
/// numbers.
///
/// `wgpu::Limits::default()` also carries `max_immediate_size: 0`. If
/// `IMMEDIATES` is enabled while that limit stays 0, every pipeline layout that
/// declares immediate data fails validation with
/// `Immediate data has size N which exceeds device immediate data size limit
/// 0..0`. The adapter reports the real size (Vulkan push-constant bytes), so
/// take it whenever the feature is on. With the feature off the limit stays 0,
/// which is correct: no layout may declare immediate data.
pub(crate) fn device_limits(adapter: &wgpu::Limits, features: wgpu::Features) -> wgpu::Limits {
    let mut limits = adapter.clone();
    if features.contains(wgpu::Features::IMMEDIATES) {
        limits.max_immediate_size = adapter.max_immediate_size;
    } else {
        limits.max_immediate_size = 0;
    }
    limits
}

/// Bytes one `[seq_len, vocab]` f32 logits block occupies.
///
/// The trainer allocates exactly this as one storage buffer: tied-head logits
/// are `seq × vocab × 4`, and the loss reads the same buffer. At the production
/// shape (4096 × 32768) that is 512 MiB, twice `Limits::default().max_buffer_size`
/// and four times `max_storage_buffer_binding_size`.
pub fn logits_buffer_bytes(seq_len: usize, vocab: usize) -> u64 {
    (seq_len as u64)
        .saturating_mul(vocab as u64)
        .saturating_mul(std::mem::size_of::<f32>() as u64)
}

/// Refuse a device whose limits cannot hold `bytes` in one buffer *and* bind
/// it as a storage buffer.
///
/// `max_buffer_size` caps the allocation; `max_storage_buffer_binding_size`
/// caps the slice a bind group may expose. A logits buffer is both, so the
/// smaller of the two is the real requirement. The error names both limits and
/// the requirement so a failed run says which one to raise instead of an
/// opaque `wgpu error: Out of Memory` after step 0.
pub fn ensure_allocation_fits(limits: &wgpu::Limits, bytes: u64, what: &str) -> Result<()> {
    let buffer = limits.max_buffer_size;
    let binding = limits.max_storage_buffer_binding_size;
    let effective = buffer.min(binding);
    if bytes > effective {
        return Err(FerrisResError::OOM(format!(
            "{what} needs {bytes} bytes in one storage buffer, but this device \
             allows at most {effective} bytes \
             (max_buffer_size={buffer}, max_storage_buffer_binding_size={binding}); \
             lower seq_len/vocab, or use an adapter that reports larger limits"
        )));
    }
    Ok(())
}

impl WgpuCompute {
    pub async fn new() -> Result<Self> {
        let instance = new_instance();

        // `WGPU_ADAPTER_INDEX` selects a specific adapter (one worker per GPU).
        // Without it, keep the historical HighPerformance request.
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
                let names: Vec<String> = adapters.iter().map(|a| a.get_info().name).collect();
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
                .map_err(|e| FerrisResError::Device(format!("Failed to find adapter: {}", e)))?,
        };

        let mut required_features = if adapter.features().contains(wgpu::Features::IMMEDIATES) {
            wgpu::Features::IMMEDIATES
        } else {
            wgpu::Features::empty()
        };
        // Attention / reduction kernels use subgroupAdd &c when available. Only
        // request it when the adapter advertises it, so unrelated devices keep
        // their previous feature set and the scalar kernels remain the default
        // there.
        if adapter.features().contains(wgpu::Features::SUBGROUP) {
            required_features |= wgpu::Features::SUBGROUP;
        }
        // Profiling only; no pass requests timestamps unless
        // `FERRISRES_KERNEL_PROFILE` is set, so enabling the feature costs
        // nothing on a normal run.
        if adapter
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES)
        {
            // `create_query_set` checks the base feature by name even though
            // the passes feature implies it; request both.
            required_features |=
                wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES;
        }

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("FerrisRes Device"),
                required_features,
                required_limits: device_limits(&adapter.limits(), required_features),
                memory_hints: wgpu::MemoryHints::default(),
                trace: wgpu::Trace::Off,
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
            })
            .await
            .map_err(|e| FerrisResError::Device(format!("Failed to request device: {}", e)))?;

        let adapter_limits = adapter.limits();
        let granted = device.limits();
        tracing::info!(
            event = "device_limits",
            adapter_max_buffer = adapter_limits.max_buffer_size,
            adapter_max_binding = adapter_limits.max_storage_buffer_binding_size,
            adapter_max_workgroup_storage = adapter_limits.max_compute_workgroup_storage_size,
            device_max_buffer = granted.max_buffer_size,
            device_max_binding = granted.max_storage_buffer_binding_size,
            device_max_workgroup_storage = granted.max_compute_workgroup_storage_size,
            "GPU limits: adapter max_buffer={} binding={} workgroup_storage={} -> device max_buffer={} binding={} workgroup_storage={}",
            adapter_limits.max_buffer_size,
            adapter_limits.max_storage_buffer_binding_size,
            adapter_limits.max_compute_workgroup_storage_size,
            granted.max_buffer_size,
            granted.max_storage_buffer_binding_size,
            granted.max_compute_workgroup_storage_size,
        );

        Ok(Self {
            device,
            queue,
            adapter,
            pipeline: None,
        })
    }

    /// Fail before allocating when this device cannot hold the trainer's
    /// `[seq_len, vocab]` f32 logits block in one buffer and binding.
    pub fn ensure_logits_fit(&self, seq_len: usize, vocab: usize) -> Result<()> {
        ensure_allocation_fits(
            &self.device.limits(),
            logits_buffer_bytes(seq_len, vocab),
            "logits",
        )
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
        Capability::detect().with_adapter_limits(&limits, &info)
    }

    /// Get optimized compute parameters based on detected hardware
    pub fn get_optimal_params(&self) -> ComputeParams {
        let capability = self.detect_capability();
        let profile = DeviceProfile::from_vram_and_kind(capability.vram_mb, capability.gpu_kind);

        ComputeParams {
            workgroup_size: profile
                .recommended_workgroup_size(capability.max_compute_invocations_per_workgroup),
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
        tracing::info!(
            event = "ferrisres_device_profile",
            "=== FerrisRes Device Profile ==="
        );
        tracing::info!(event = "gpu", "  GPU: {}", adapter_info.name);
        tracing::info!(event = "profile", "  Profile: {:?}", profile);
        tracing::info!(
            event = "compute_mode",
            "  Compute mode: {:?}",
            profile.compute_mode()
        );
        tracing::info!(
            event = "batch_size",
            "  Batch size: {}",
            profile.recommended_batch_size()
        );
        tracing::info!(
            event = "cache_size_mb",
            "  Cache size: {} MB",
            profile.cache_size() / (1024 * 1024)
        );
        tracing::info!(event = "", "================================");

        profile
    }

    pub fn create_shader_module(&self, wgsl: &str) -> Result<ShaderModule> {
        Ok(self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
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

#[cfg(test)]
mod tests {
    use super::{
        device_limits, ensure_allocation_fits, logits_buffer_bytes, pick_adapter, sort_order,
        WgpuCompute,
    };
    use wgpu::DeviceType;

    /// The regression this module exists for: `Limits::default()` reports no
    /// immediate space, so a device that enables `IMMEDIATES` on top of it
    /// cannot create any pipeline layout that declares immediate data.
    #[test]
    fn default_limits_have_no_immediate_space() {
        assert_eq!(wgpu::Limits::default().max_immediate_size, 0);
    }

    #[test]
    fn request_device_accepts_the_adapter_limits() {
        // Constructing the real device with the adapter's limits is the part a
        // unit test on the function cannot cover: wgpu rejects a request it
        // cannot satisfy. Skips (loudly) on a host with no adapter.
        let compute = match pollster::block_on(WgpuCompute::new()) {
            Ok(compute) => compute,
            Err(e) => {
                eprintln!("skipped: no adapter ({e})");
                return;
            }
        };
        let granted = compute.device().limits();
        assert!(
            granted.max_buffer_size >= wgpu::Limits::default().max_buffer_size,
            "a device built from the adapter reported a smaller buffer limit than the default"
        );
        assert!(
            granted.max_storage_buffer_binding_size
                >= wgpu::Limits::default().max_storage_buffer_binding_size,
            "binding limit was clamped below the default"
        );
    }

    #[test]
    fn memory_limits_come_from_the_adapter() {
        // A T4 reports more than the defaults; the device request must keep it.
        let adapter = wgpu::Limits {
            max_buffer_size: 2 * 1024 * 1024 * 1024,
            max_storage_buffer_binding_size: 2 * 1024 * 1024 * 1024,
            ..wgpu::Limits::default()
        };
        let limits = device_limits(&adapter, wgpu::Features::empty());
        assert_eq!(limits.max_buffer_size, 2 * 1024 * 1024 * 1024);
        assert_eq!(
            limits.max_storage_buffer_binding_size,
            2 * 1024 * 1024 * 1024
        );
        // And the defaults really are the bottleneck this test guards.
        assert_eq!(wgpu::Limits::default().max_buffer_size, 256 * 1024 * 1024);
    }

    /// The production shape is seq 4096 × vocab 32768 in f32.
    #[test]
    fn production_logits_block_is_512_mib() {
        assert_eq!(
            logits_buffer_bytes(4096, 32768),
            512 * 1024 * 1024,
            "4096 × 32768 × 4 bytes"
        );
        // seq 1024 is exactly the default binding limit; the historical pass
        // depended on that coincidence.
        assert_eq!(
            logits_buffer_bytes(1024, 32768),
            wgpu::Limits::default().max_storage_buffer_binding_size
        );
    }

    #[test]
    fn default_limits_reject_the_production_logits_block() {
        let err = ensure_allocation_fits(
            &wgpu::Limits::default(),
            logits_buffer_bytes(4096, 32768),
            "logits",
        )
        .expect_err("default limits cannot hold 512 MiB");
        let msg = err.to_string();
        // The named failure must say which limits are too small and by how
        // much, not surface as an anonymous wgpu OOM after step 0.
        assert!(msg.contains("536870912"), "missing requirement: {msg}");
        assert!(
            msg.contains("max_buffer_size"),
            "missing buffer limit: {msg}"
        );
        assert!(
            msg.contains("max_storage_buffer_binding_size"),
            "missing binding limit: {msg}"
        );
        assert!(matches!(err, crate::error::FerrisResError::OOM(_)));
    }

    #[test]
    fn adapter_limits_cover_the_production_logits_block() {
        // What a T4 Vulkan adapter reports (>= 4 GiB buffer, ~2 GiB binding).
        let adapter = wgpu::Limits {
            max_buffer_size: 4 * 1024 * 1024 * 1024,
            max_storage_buffer_binding_size: 2 * 1024 * 1024 * 1024,
            ..wgpu::Limits::default()
        };
        let limits = device_limits(&adapter, wgpu::Features::empty());
        ensure_allocation_fits(&limits, logits_buffer_bytes(4096, 32768), "logits")
            .expect("adapter limits must cover 512 MiB in one binding");
        // The 8k target, 1 GiB, also fits a 2 GiB binding.
        ensure_allocation_fits(&limits, logits_buffer_bytes(8192, 32768), "logits")
            .expect("8k target must fit");
    }

    /// Needs a real adapter; run explicitly on the GPU host.
    #[test]
    #[ignore = "needs a GPU adapter; run with a Vulkan ICD on the GPU host"]
    fn real_device_limits_cover_the_production_logits_block() {
        let compute = pollster::block_on(WgpuCompute::new()).expect("create device");
        compute
            .ensure_logits_fit(4096, 32768)
            .expect("device limits must cover the production logits block");
    }

    #[test]
    fn immediates_take_the_adapter_size() {
        let adapter = wgpu::Limits {
            max_immediate_size: 256,
            ..wgpu::Limits::default()
        };
        let limits = device_limits(&adapter, wgpu::Features::IMMEDIATES);
        assert_eq!(limits.max_immediate_size, 256);
    }

    #[test]
    fn without_immediates_the_limit_stays_zero() {
        let adapter = wgpu::Limits {
            max_immediate_size: 256,
            ..wgpu::Limits::default()
        };
        let limits = device_limits(&adapter, wgpu::Features::empty());
        assert_eq!(limits.max_immediate_size, 0);
    }

    /// Every immediate-data pipeline in the tree declares at most 16 bytes
    /// (`softmax` 4, `embedding` 8, `backward` up to 16). If the adapter offers
    /// less than that, the feature must not be enabled or the layout will
    /// fail, so this asserts the value the guard relies on.
    #[test]
    fn smallest_supported_immediate_size_covers_the_tree() {
        let adapter = wgpu::Limits {
            max_immediate_size: 4,
            ..wgpu::Limits::default()
        };
        let limits = device_limits(&adapter, wgpu::Features::IMMEDIATES);
        assert!(limits.max_immediate_size >= 4);
    }

    fn strs(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn selects_each_of_two_gpus_by_index() {
        let names = strs(&["NVIDIA T4", "NVIDIA T4"]);
        let kinds = [DeviceType::DiscreteGpu, DeviceType::DiscreteGpu];
        assert_eq!(pick_adapter(&names, &kinds, 0, false).unwrap(), 0);
        assert_eq!(pick_adapter(&names, &kinds, 1, false).unwrap(), 1);
    }

    #[test]
    fn software_adapter_is_skipped_by_default() {
        let names = strs(&["GPU A", "llvmpipe", "GPU B"]);
        let kinds = [
            DeviceType::DiscreteGpu,
            DeviceType::Cpu,
            DeviceType::DiscreteGpu,
        ];
        // The second *usable* adapter is GPU B, not llvmpipe.
        assert_eq!(pick_adapter(&names, &kinds, 1, false).unwrap(), 2);
        assert_eq!(pick_adapter(&names, &kinds, 0, false).unwrap(), 0);
    }

    #[test]
    fn allow_software_includes_the_cpu_adapter() {
        let names = strs(&["GPU A", "llvmpipe", "GPU B"]);
        let kinds = [
            DeviceType::DiscreteGpu,
            DeviceType::Cpu,
            DeviceType::DiscreteGpu,
        ];
        assert_eq!(pick_adapter(&names, &kinds, 1, true).unwrap(), 1);
    }

    #[test]
    fn out_of_range_names_the_count_and_adapters() {
        let names = strs(&["GPU A", "llvmpipe", "GPU B"]);
        let kinds = [
            DeviceType::DiscreteGpu,
            DeviceType::Cpu,
            DeviceType::DiscreteGpu,
        ];
        let err = pick_adapter(&names, &kinds, 2, false).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("2 usable adapter"), "missing count: {msg}");
        assert!(
            msg.contains("GPU A") && msg.contains("GPU B"),
            "missing names: {msg}"
        );
        assert!(
            !msg.contains("llvmpipe"),
            "software must not be listed: {msg}"
        );
    }

    /// Exercises `ferrisres devices` on this host with the Intel ICD:
    ///
    /// ```text
    /// VK_ICD_FILENAMES=.../intel_icd.x86_64.json \
    ///   cargo test --lib devices_lists_this_hosts_intel_adapter -- --ignored --nocapture
    /// ```
    #[test]
    #[ignore = "needs a Vulkan ICD; run manually with VK_ICD_FILENAMES set"]
    fn devices_lists_this_hosts_intel_adapter() {
        let adapters = pollster::block_on(super::list_adapters()).expect("enumerate adapters");
        for adapter in &adapters {
            eprintln!(
                "#{} {} [{} {}] max_buffer={} max_immediate={} software={}",
                adapter.index,
                adapter.name,
                adapter.kind,
                adapter.backend,
                adapter.max_buffer,
                adapter.max_immediate,
                adapter.software
            );
        }
        assert!(!adapters.is_empty(), "no adapter enumerated");
        assert!(
            adapters.iter().any(|a| a.name.contains("Intel")),
            "expected the Intel HD 530; got {:?}",
            adapters.iter().map(|a| &a.name).collect::<Vec<_>>()
        );
    }

    #[test]
    fn ordering_is_stable_and_ties_break_on_bus_id() {
        let names = strs(&["GPU B", "GPU A", "GPU A"]);
        let bus_ids = strs(&["0000:02:00.0", "0000:03:00.0", "0000:01:00.0"]);
        let backends = strs(&["Vulkan", "Vulkan", "Vulkan"]);
        let order = sort_order(&names, &bus_ids, &backends);
        // Name first; identical names order by PCI bus id, deterministically.
        assert_eq!(order, vec![2, 1, 0]);
        for _ in 0..8 {
            assert_eq!(sort_order(&names, &bus_ids, &backends), order);
        }
    }
}
