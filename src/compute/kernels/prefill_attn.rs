use crate::compute::GpuBuffer;
use crate::error::Result;
use std::sync::Arc;
use wgpu::{
    BindGroupLayoutEntry, BindingType, BufferBindingType, BufferDescriptor, BufferUsages, Device,
    ShaderStages,
};

/// Prefill multi-head self-attention kernel.
///
/// Inputs Q, K, V all have layout `[seq_len, num_heads, head_dim]` (token-major).
/// Output has the same layout `[seq_len, num_heads, head_dim]`.
///
/// Each invocation handles one (query_pos, head) pair.
/// The kernel applies causal masking (positions after the query get -inf),
/// online softmax (numerically stable), and produces the weighted V sum.
const PREFILL_ATTN_WGSL: &str = r#"
    struct Params {
        seq_len:  u32,
        num_heads: u32,
        head_dim:  u32,
        _pad:      u32,
    }

    @group(0) @binding(0) var<storage, read>       q:      array<f32>;
    @group(0) @binding(1) var<storage, read>       k:      array<f32>;
    @group(0) @binding(2) var<storage, read>       v:      array<f32>;
    @group(0) @binding(3) var<storage, read_write> output: array<f32>;
    @group(0) @binding(4) var<uniform>             params: Params;

    // Each thread handles one (query_pos, head) pair.
    // gid.x = q_pos, gid.y = head index
    @compute @workgroup_size(16, 16)
    fn prefill_attn_main(
        @builtin(global_invocation_id) gid: vec3<u32>,
    ) {
        let q_pos     = gid.x;
        let h         = gid.y;
        let seq_len   = params.seq_len;
        let num_heads = params.num_heads;
        let head_dim  = params.head_dim;

        if (q_pos >= seq_len || h >= num_heads) {
            return;
        }

        let scale = 1.0 / sqrt(f32(head_dim));

        // Base offset of Q[q_pos, h, :]
        let q_base = q_pos * num_heads * head_dim + h * head_dim;

        // --- Online softmax: one pass for max, one pass for weighted sum ---

        var max_score: f32 = -3.402823466e+38;

        for (var k_pos: u32 = 0u; k_pos <= q_pos; k_pos = k_pos + 1u) {
            // K[k_pos, h, :]
            let k_base = k_pos * num_heads * head_dim + h * head_dim;
            var dot: f32 = 0.0;
            for (var d: u32 = 0u; d < head_dim; d = d + 1u) {
                dot += q[q_base + d] * k[k_base + d];
            }
            let score = dot * scale;
            if (score > max_score) {
                max_score = score;
            }
        }

        var sum_exp: f32 = 0.0;

        // Initialise output slice to zero
        let out_base = q_pos * num_heads * head_dim + h * head_dim;
        for (var d: u32 = 0u; d < head_dim; d = d + 1u) {
            output[out_base + d] = 0.0;
        }

        for (var k_pos: u32 = 0u; k_pos <= q_pos; k_pos = k_pos + 1u) {
            let k_base = k_pos * num_heads * head_dim + h * head_dim;
            var dot: f32 = 0.0;
            for (var d: u32 = 0u; d < head_dim; d = d + 1u) {
                dot += q[q_base + d] * k[k_base + d];
            }
            let weight = exp(dot * scale - max_score);
            sum_exp += weight;

            // V[k_pos, h, :]
            let v_base = k_pos * num_heads * head_dim + h * head_dim;
            for (var d: u32 = 0u; d < head_dim; d = d + 1u) {
                output[out_base + d] += weight * v[v_base + d];
            }
        }

        let inv_sum = 1.0 / sum_exp;
        for (var d: u32 = 0u; d < head_dim; d = d + 1u) {
            output[out_base + d] *= inv_sum;
        }
    }
"#;

/// Tiled, one-pass prefill attention.
///
/// One workgroup handles one head and 16 query positions. K and V are staged
/// into workgroup memory 8 keys at a time, so a key row is read once per query
/// tile instead of once per query, and the online softmax removes the separate
/// max pass (the old kernel computes every dot product twice).
///
/// `head_dim <= 128` is required by the private accumulator; the caller falls
/// back to the untiled kernel otherwise.
const TILED_PREFILL_ATTN_WGSL: &str = r#"
    const K_TILE: u32 = 8u;
    const MAX_HEAD_DIM: u32 = 128u;
    const Q_TILE: u32 = 16u;

    struct Params {
        seq_len:  u32,
        num_heads: u32,
        head_dim:  u32,
        _pad:      u32,
    }

    @group(0) @binding(0) var<storage, read>       q:      array<f32>;
    @group(0) @binding(1) var<storage, read>       k:      array<f32>;
    @group(0) @binding(2) var<storage, read>       v:      array<f32>;
    @group(0) @binding(3) var<storage, read_write> output: array<f32>;
    @group(0) @binding(4) var<uniform>             params: Params;

    var<workgroup> k_tile: array<f32, 1024>;  // K_TILE * MAX_HEAD_DIM
    var<workgroup> v_tile: array<f32, 1024>;

    @compute @workgroup_size(16)
    fn prefill_attn_tiled(
        @builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>,
    ) {
        let seq      = params.seq_len;
        let nh       = params.num_heads;
        let hd       = params.head_dim;
        let h        = wg.y;
        let q_pos    = wg.x * Q_TILE + lid.x;
        let live     = q_pos < seq;
        let scale    = 1.0 / sqrt(f32(hd));
        let q_base   = (q_pos * nh + h) * hd;

        var acc: array<f32, 128>;  // MAX_HEAD_DIM
        for (var d: u32 = 0u; d < hd; d = d + 1u) {
            acc[d] = 0.0;
        }
        var max_score: f32 = -3.402823466e+38;
        var sum_exp: f32 = 0.0;

        let n_tiles = (seq + K_TILE - 1u) / K_TILE;
        for (var t: u32 = 0u; t < n_tiles; t = t + 1u) {
            let k0 = t * K_TILE;
            let total = K_TILE * hd;
            for (var i: u32 = lid.x; i < total; i = i + Q_TILE) {
                let kk = i / hd;
                let dd = i % hd;
                let kp = k0 + kk;
                let dst = kk * MAX_HEAD_DIM + dd;
                if (kp < seq) {
                    let src = (kp * nh + h) * hd + dd;
                    k_tile[dst] = k[src];
                    v_tile[dst] = v[src];
                } else {
                    k_tile[dst] = 0.0;
                    v_tile[dst] = 0.0;
                }
            }
            workgroupBarrier();

            if (live) {
                // The last tile is the only one that needs causal masking.
                let k_max = min(k0 + K_TILE - 1u, q_pos);
                for (var kp: u32 = k0; kp <= k_max; kp = kp + 1u) {
                    let row = (kp - k0) * MAX_HEAD_DIM;
                    var dot: f32 = 0.0;
                    for (var d: u32 = 0u; d < hd; d = d + 1u) {
                        dot += q[q_base + d] * k_tile[row + d];
                    }
                    let s = dot * scale;
                    let m_new = max(max_score, s);
                    let alpha = exp(max_score - m_new);
                    let p = exp(s - m_new);
                    sum_exp = sum_exp * alpha + p;
                    for (var d: u32 = 0u; d < hd; d = d + 1u) {
                        acc[d] = acc[d] * alpha + p * v_tile[row + d];
                    }
                    max_score = m_new;
                }
            }
            workgroupBarrier();
        }

        if (live && sum_exp > 0.0) {
            let inv = 1.0 / sum_exp;
            for (var d: u32 = 0u; d < hd; d = d + 1u) {
                output[q_base + d] = acc[d] * inv;
            }
        }
    }
"#;

pub struct PrefillAttnOp {
    pipeline: wgpu::ComputePipeline,
    tiled_pipeline: Option<wgpu::ComputePipeline>,
    bgl: wgpu::BindGroupLayout,
    device: Arc<Device>,
}

impl PrefillAttnOp {
    pub fn new(device: &Arc<Device>) -> Result<Self> {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Prefill Attn Shader"),
            source: wgpu::ShaderSource::Wgsl(PREFILL_ATTN_WGSL.into()),
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Prefill Attn BGL"),
            entries: &[
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 2,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 3,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 4,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Prefill Attn Pipeline Layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Prefill Attn Pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("prefill_attn_main"),
            cache: None,
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        });

        // Same bindings, tiled entry point. Only used when head_dim fits the
        // private accumulator; the untiled pipeline remains the fallback.
        let tiled_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Prefill Attn Tiled Shader"),
            source: wgpu::ShaderSource::Wgsl(TILED_PREFILL_ATTN_WGSL.into()),
        });
        let tiled_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Prefill Attn Tiled Pipeline"),
            layout: Some(&pipeline_layout),
            module: &tiled_shader,
            entry_point: Some("prefill_attn_tiled"),
            cache: None,
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        });

        Ok(Self {
            pipeline,
            tiled_pipeline: Some(tiled_pipeline),
            bgl,
            device: Arc::clone(device),
        })
    }

    /// Dispatch prefill attention for a full sequence.
    ///
    /// `q`, `k`, `v` all have layout `[seq_len, num_heads, head_dim]`.
    /// `output` has the same layout and must be pre-allocated with
    /// `seq_len * num_heads * head_dim * sizeof(f32)` bytes.
    pub fn dispatch(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        q: &GpuBuffer,
        k: &GpuBuffer,
        v: &GpuBuffer,
        output: &GpuBuffer,
        seq_len: u32,
        num_heads: u32,
        head_dim: u32,
    ) -> Result<()> {
        self.dispatch_with(
            encoder, q, k, v, output, seq_len, num_heads, head_dim, false,
        )
    }

    /// `untiled` forces the original two-pass kernel; tests use it to compare
    /// the two paths on one device.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dispatch_with(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        q: &GpuBuffer,
        k: &GpuBuffer,
        v: &GpuBuffer,
        output: &GpuBuffer,
        seq_len: u32,
        num_heads: u32,
        head_dim: u32,
        untiled: bool,
    ) -> Result<()> {
        if seq_len == 0 || num_heads == 0 || head_dim == 0 {
            return Ok(());
        }

        let params_data: [u32; 4] = [seq_len, num_heads, head_dim, 0];
        let params_buffer = self.device.create_buffer(&BufferDescriptor {
            label: Some("Prefill Attn Params"),
            size: 16,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: true,
        });
        params_buffer
            .slice(..)
            .get_mapped_range_mut()
            .copy_from_slice(bytemuck::cast_slice(&params_data));
        params_buffer.unmap();

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Prefill Attn Bind Group"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: q.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: k.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: v.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: output.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: params_buffer.as_entire_binding(),
                },
            ],
        });

        // The tiled kernel needs one workgroup per head and `head_dim` values
        // in a private accumulator. The untiled kernel keeps the (seq, head)
        // 16x16 mapping and handles every head_dim.
        let tiled = !untiled && self.tiled_pipeline.is_some() && head_dim <= 128 && seq_len >= 32;
        let (wg_x, wg_y) = if tiled {
            ((seq_len + 15) / 16, num_heads)
        } else {
            ((seq_len + 15) / 16, (num_heads + 15) / 16)
        };

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Prefill Attn Compute Pass"),
            timestamp_writes: None,
        });

        pass.set_pipeline(if tiled {
            self.tiled_pipeline.as_ref().expect("tiled pipeline")
        } else {
            &self.pipeline
        });
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(wg_x, wg_y, 1);

        drop(pass);

        tracing::debug!(
            "PrefillAttnOp dispatched: seq_len={} num_heads={} head_dim={}",
            seq_len,
            num_heads,
            head_dim
        );

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compute::pipeline::WgpuCompute;

    /// Deterministic values in `[-1, 1)`; no RNG dependency.
    fn values(n: usize, seed: u32) -> Vec<f32> {
        let mut state = seed;
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((state >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
            })
            .collect()
    }

    fn cpu_attention(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        seq: usize,
        heads: usize,
        hd: usize,
    ) -> Vec<f32> {
        let scale = 1.0 / (hd as f32).sqrt();
        let mut out = vec![0.0f32; seq * heads * hd];
        for pos in 0..seq {
            for h in 0..heads {
                let mut scores = vec![0.0f32; pos + 1];
                let mut max = f32::NEG_INFINITY;
                for (kp, score) in scores.iter_mut().enumerate() {
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot += q[(pos * heads + h) * hd + d] * k[(kp * heads + h) * hd + d];
                    }
                    *score = dot * scale;
                    max = max.max(*score);
                }
                let mut sum = 0.0f32;
                for score in scores.iter_mut() {
                    *score = (*score - max).exp();
                    sum += *score;
                }
                for d in 0..hd {
                    let mut acc = 0.0f32;
                    for (kp, score) in scores.iter().enumerate() {
                        acc += score * v[(kp * heads + h) * hd + d];
                    }
                    out[(pos * heads + h) * hd + d] = acc / sum;
                }
            }
        }
        out
    }

    fn max_abs(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    /// The tiled one-pass kernel must agree with the untiled two-pass kernel
    /// and with a CPU softmax reference. Needs a Vulkan/WGPU device:
    ///
    /// ```text
    /// VK_ICD_FILENAMES=<mesa>/share/vulkan/icd.d/lvp_icd.x86_64.json \
    ///   cargo test --release --lib prefill_attn_tiled -- --ignored --nocapture
    /// ```
    #[test]
    #[ignore = "needs a Vulkan/WGPU device; run with VK_ICD_FILENAMES set"]
    fn prefill_attn_tiled_matches_untiled_and_cpu() {
        let compute = pollster::block_on(WgpuCompute::new()).expect("GPU device");
        let device = Arc::new(compute.device().clone());
        let queue = Arc::new(compute.queue().clone());
        let op = PrefillAttnOp::new(&device).expect("attention op");

        for (seq, heads, hd) in [(64usize, 4usize, 96usize), (37, 3, 128), (1, 2, 8)] {
            let n = seq * heads * hd;
            let q = values(n, 0x1234_5678);
            let k = values(n, 0x9abc_def0);
            let v = values(n, 0x0fed_cba9);
            let qb =
                GpuBuffer::new_device_local(&device, &queue, bytemuck::cast_slice(&q), Some("q"))
                    .expect("q");
            let kb =
                GpuBuffer::new_device_local(&device, &queue, bytemuck::cast_slice(&k), Some("k"))
                    .expect("k");
            let vb =
                GpuBuffer::new_device_local(&device, &queue, bytemuck::cast_slice(&v), Some("v"))
                    .expect("v");
            let tiled_buf =
                GpuBuffer::zeros(&device, &queue, n * 4, Some("out_tiled")).expect("out");
            let old_buf = GpuBuffer::zeros(&device, &queue, n * 4, Some("out_old")).expect("out");

            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            op.dispatch_with(
                &mut enc,
                &qb,
                &kb,
                &vb,
                &tiled_buf,
                seq as u32,
                heads as u32,
                hd as u32,
                false,
            )
            .expect("tiled dispatch");
            queue.submit(std::iter::once(enc.finish()));

            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            op.dispatch_with(
                &mut enc,
                &qb,
                &kb,
                &vb,
                &old_buf,
                seq as u32,
                heads as u32,
                hd as u32,
                true,
            )
            .expect("untiled dispatch");
            queue.submit(std::iter::once(enc.finish()));

            let mut bytes = vec![0u8; n * 4];
            tiled_buf
                .read(&device, &queue, &mut bytes)
                .expect("read tiled");
            let tiled: Vec<f32> = bytemuck::cast_slice(&bytes).to_vec();
            let mut bytes = vec![0u8; n * 4];
            old_buf.read(&device, &queue, &mut bytes).expect("read old");
            let old: Vec<f32> = bytemuck::cast_slice(&bytes).to_vec();
            let reference = cpu_attention(&q, &k, &v, seq, heads, hd);

            let tiled_vs_cpu = max_abs(&tiled, &reference);
            let old_vs_cpu = max_abs(&old, &reference);
            let tiled_vs_old = max_abs(&tiled, &old);
            eprintln!(
                "seq={seq} heads={heads} hd={hd}: tiled-vs-cpu={tiled_vs_cpu:.3e} \
                 untiled-vs-cpu={old_vs_cpu:.3e} tiled-vs-untiled={tiled_vs_old:.3e}"
            );
            assert!(tiled_vs_cpu <= 2e-4, "tiled vs cpu {tiled_vs_cpu}");
            assert!(old_vs_cpu <= 2e-4, "untiled vs cpu {old_vs_cpu}");
            assert!(tiled_vs_old <= 2e-4, "tiled vs untiled {tiled_vs_old}");
        }
    }
}
