//! Focused tests for the causal depthwise/grouped conv1d mixer: CPU reference,
//! WGSL parity for prefill and token-by-token decode, state carry, and the
//! optional Block AttnRes Q/K integration flag.

use ferrisres::compute::kernels::causal_conv1d::{
    causal_conv1d_decode_ref, causal_conv1d_ref, causal_conv1d_state_shift_ref,
    causal_conv1d_state_tail_ref, identity_weights, CausalConv1d, CausalConv1dRef,
};
use ferrisres::compute::{GpuBuffer, WgpuCompute};
use ferrisres::inference::kv_cache::LayerKVCache;
use ferrisres::model::{BlockAttnResConfig, BlockAttnResLayer, Conv1dMixerConfig};
use std::sync::Arc;

async fn gpu() -> (WgpuCompute, Arc<wgpu::Device>, Arc<wgpu::Queue>) {
    let compute = WgpuCompute::new()
        .await
        .expect("requires a GPU adapter for the causal_conv1d tests");
    let device = Arc::new(compute.device().clone());
    let queue = Arc::new(compute.queue().clone());
    (compute, device, queue)
}

fn upload(device: &wgpu::Device, queue: &wgpu::Queue, data: &[f32], label: &str) -> GpuBuffer {
    let bytes = data.len() * std::mem::size_of::<f32>();
    let buf = GpuBuffer::zeros(device, queue, bytes, Some(label)).unwrap();
    queue.write_buffer(buf.buffer(), 0, bytemuck::cast_slice(data));
    buf
}

fn read(device: &wgpu::Device, queue: &wgpu::Queue, buf: &GpuBuffer) -> Vec<f32> {
    let mut bytes = vec![0u8; buf.size()];
    buf.read(device, queue, &mut bytes).unwrap();
    bytemuck::cast_slice(&bytes).to_vec()
}

fn weights(channels: usize, groups: usize, k: usize, seed: u64) -> Vec<f32> {
    let cpg = channels / groups;
    (0..channels * cpg * k)
        .map(|i| {
            let x = (i as u64 * 1103515245 + seed * 12345) % 1000;
            (x as f32 / 1000.0 - 0.5) * 0.2
        })
        .collect()
}

fn approx_eq(a: &[f32], b: &[f32], tol: f32, what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: length mismatch");
    for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
        assert!(
            (x - y).abs() <= tol,
            "{what}: mismatch at {i}: gpu={x} cpu={y} (tol {tol})"
        );
    }
}

// ---------------------------------------------------------------------------
// CPU reference only (no adapter required)
// ---------------------------------------------------------------------------

#[test]
fn cpu_reference_kernel2_is_causal_and_zero_padded() {
    let channels = 4;
    let groups = 4;
    let k = 2;
    // tap 0 reads the previous row, tap 1 the current row.
    let w: Vec<f32> = (0..channels * 2).map(|i| (i as f32 + 1.0) * 0.1).collect();
    let input: Vec<f32> = (0..3 * channels).map(|i| i as f32 + 1.0).collect();
    let out = causal_conv1d_ref(&w, &input, 3, channels, groups, k).unwrap();

    // First position has no history: only the newest tap contributes.
    for c in 0..channels {
        let expect = input[c] * w[c * 2 + 1];
        assert!((out[c] - expect).abs() < 1e-6);
    }
    // Later positions mix t-1 and t.
    for t in 1..3 {
        for c in 0..channels {
            let expect =
                input[(t - 1) * channels + c] * w[c * 2] + input[t * channels + c] * w[c * 2 + 1];
            assert!((out[t * channels + c] - expect).abs() < 1e-6);
        }
    }
}

#[test]
fn cpu_reference_grouped_shape_and_no_cross_group_leak() {
    let channels = 8;
    let groups = 2; // 4 channels per group
    let k = 2;
    let mut w = vec![0.0f32; channels * 4 * k];
    // Group 0 only sees channels 0..3, group 1 only 4..7.
    for c in 0..channels {
        let j = c % 4;
        // tap 0 is the previous row; only the same absolute channel passes.
        w[c * 4 * k + j * k] = 1.0;
    }
    let mut input = vec![0.0f32; 2 * channels];
    input[0] = 7.0; // channel 0, group 0
    input[4] = 9.0; // channel 4, group 1
    let out = causal_conv1d_ref(&w, &input, 2, channels, groups, k).unwrap();
    assert!((out[channels] - 7.0).abs() < 1e-6, "channel 0");
    assert!((out[channels + 4] - 9.0).abs() < 1e-6, "channel 4");
    for c in [1usize, 2, 3, 5, 6, 7] {
        assert!(out[channels + c].abs() < 1e-6, "leak into channel {c}");
    }
}

#[test]
fn cpu_reference_prefill_state_then_decode_matches_full_sequence() {
    let channels = 5;
    let groups = 5;
    let k = 2;
    let w = weights(channels, groups, k, 3);
    let seq = 7;
    let input: Vec<f32> = (0..seq * channels)
        .map(|i| ((i * 31 % 17) as f32) * 0.05 - 0.4)
        .collect();

    let full = causal_conv1d_ref(&w, &input, seq, channels, groups, k).unwrap();

    // Prefill 3, then decode the rest one token at a time.
    let mut r = CausalConv1dRef::new(channels, groups, k, w.clone()).unwrap();
    let mut got = r.prefill(&input[..3 * channels], 3).unwrap();
    for t in 3..seq {
        got.extend(r.decode(&input[t * channels..(t + 1) * channels]).unwrap());
    }
    approx_eq(&got, &full, 1e-6, "prefill+decode");
}

#[test]
fn cpu_reference_state_ops_match_phase_semantics() {
    let channels = 3;
    let k = 3; // history = 2 rows
    let input: Vec<f32> = (0..4 * channels).map(|i| i as f32).collect();

    // Short prefill: rows before the chunk start are zero.
    let tail = causal_conv1d_state_tail_ref(&input[..channels], 1, channels, k).unwrap();
    assert_eq!(tail.len(), 2 * channels);
    assert!(tail[..channels].iter().all(|v| *v == 0.0));
    assert_eq!(&tail[channels..], &input[..channels]);

    // Shift: drop the oldest row, append the new one.
    let shifted =
        causal_conv1d_state_shift_ref(&tail, &input[channels..2 * channels], channels, k).unwrap();
    assert_eq!(&shifted[..channels], &input[..channels]);
    assert_eq!(&shifted[channels..], &input[channels..2 * channels]);
}

// ---------------------------------------------------------------------------
// WGSL vs CPU reference
// ---------------------------------------------------------------------------

#[tokio::test]
async fn wgsl_prefill_matches_cpu_grouped_kernel2() {
    let (_c, device, queue) = gpu().await;
    let (channels, groups, k, seq) = (8usize, 2usize, 2usize, 5usize);
    let w = weights(channels, groups, k, 11);
    let input: Vec<f32> = (0..seq * channels)
        .map(|i| ((i * 13 % 19) as f32) * 0.07 - 0.5)
        .collect();

    let input_buf = upload(&device, &queue, &input, "conv_input");
    let out_buf = GpuBuffer::zeros(
        &device,
        &queue,
        input.len() * std::mem::size_of::<f32>(),
        Some("conv_out"),
    )
    .unwrap();
    let conv =
        CausalConv1d::new(Arc::clone(&device), Arc::clone(&queue), channels, groups, k).unwrap();
    conv.set_weights(&w).unwrap();

    let mut enc = device.create_command_encoder(&Default::default());
    conv.prefill(&mut enc, &input_buf, &out_buf, seq as u32)
        .unwrap();
    queue.submit(std::iter::once(enc.finish()));

    let got = read(&device, &queue, &out_buf);
    let want = causal_conv1d_ref(&w, &input, seq, channels, groups, k).unwrap();
    approx_eq(&got, &want, 1e-6, "grouped prefill");

    let want_state = causal_conv1d_state_tail_ref(&input, seq, channels, k).unwrap();
    approx_eq(
        &conv.read_state().unwrap(),
        &want_state,
        1e-6,
        "prefill state",
    );
}

#[tokio::test]
async fn wgsl_prefill_matches_cpu_depthwise_kernel2() {
    let (_c, device, queue) = gpu().await;
    let (channels, groups, k, seq) = (6usize, 6usize, 2usize, 4usize);
    let w = weights(channels, groups, k, 23);
    let input: Vec<f32> = (0..seq * channels)
        .map(|i| ((i * 7 % 11) as f32) * 0.1 - 0.4)
        .collect();

    let input_buf = upload(&device, &queue, &input, "dw_input");
    let out_buf = GpuBuffer::zeros(
        &device,
        &queue,
        input.len() * std::mem::size_of::<f32>(),
        Some("dw_out"),
    )
    .unwrap();
    let conv =
        CausalConv1d::new(Arc::clone(&device), Arc::clone(&queue), channels, groups, k).unwrap();
    conv.set_weights(&w).unwrap();

    let mut enc = device.create_command_encoder(&Default::default());
    conv.prefill(&mut enc, &input_buf, &out_buf, seq as u32)
        .unwrap();
    queue.submit(std::iter::once(enc.finish()));

    let got = read(&device, &queue, &out_buf);
    let want = causal_conv1d_ref(&w, &input, seq, channels, groups, k).unwrap();
    approx_eq(&got, &want, 1e-6, "depthwise prefill");
}

#[tokio::test]
async fn wgsl_decode_matches_prefill_token_by_token_and_carries_state() {
    let (_c, device, queue) = gpu().await;
    let (channels, groups, k, seq, prefill) = (4usize, 2usize, 2usize, 6usize, 2usize);
    let w = weights(channels, groups, k, 37);
    let input: Vec<f32> = (0..seq * channels)
        .map(|i| ((i * 29 % 23) as f32) * 0.04 - 0.3)
        .collect();

    // Reference: whole sequence in one pass.
    let full = causal_conv1d_ref(&w, &input, seq, channels, groups, k).unwrap();

    // GPU: prefill the prefix, then decode one token at a time.
    let conv =
        CausalConv1d::new(Arc::clone(&device), Arc::clone(&queue), channels, groups, k).unwrap();
    conv.set_weights(&w).unwrap();
    let prefix = upload(&device, &queue, &input[..prefill * channels], "dec_prefix");
    let mut enc = device.create_command_encoder(&Default::default());
    let mut got = Vec::new();
    let out = GpuBuffer::zeros(
        &device,
        &queue,
        prefill * channels * std::mem::size_of::<f32>(),
        Some("dec_prefix_out"),
    )
    .unwrap();
    conv.prefill(&mut enc, &prefix, &out, prefill as u32)
        .unwrap();
    queue.submit(std::iter::once(enc.finish()));
    got.extend(read(&device, &queue, &out));

    let mut expected_state =
        causal_conv1d_state_tail_ref(&input[..prefill * channels], prefill, channels, k).unwrap();
    approx_eq(
        &conv.read_state().unwrap(),
        &expected_state,
        1e-6,
        "state after prefix",
    );

    for t in prefill..seq {
        let row = &input[t * channels..(t + 1) * channels];
        let row_buf = upload(&device, &queue, row, "dec_row");
        let out_buf = GpuBuffer::zeros(
            &device,
            &queue,
            channels * std::mem::size_of::<f32>(),
            Some("dec_row_out"),
        )
        .unwrap();
        let mut enc = device.create_command_encoder(&Default::default());
        conv.decode(&mut enc, &row_buf, &out_buf).unwrap();
        queue.submit(std::iter::once(enc.finish()));
        got.extend(read(&device, &queue, &out_buf));

        // State must advance exactly as the CPU reference says.
        let step = causal_conv1d_decode_ref(&w, &expected_state, row, channels, groups, k).unwrap();
        approx_eq(
            &got[got.len() - channels..],
            &step,
            1e-6,
            &format!("decode step {t}"),
        );
        expected_state = causal_conv1d_state_shift_ref(&expected_state, row, channels, k).unwrap();
        approx_eq(
            &conv.read_state().unwrap(),
            &expected_state,
            1e-6,
            &format!("state after step {t}"),
        );
    }

    approx_eq(&got, &full, 1e-6, "decode vs prefill");
}

#[tokio::test]
async fn wgsl_decode_from_zero_state_is_boundary_safe() {
    let (_c, device, queue) = gpu().await;
    let (channels, k) = (4usize, 2usize);
    let groups = channels;
    let w = weights(channels, groups, k, 41);
    let row: Vec<f32> = (0..channels).map(|i| i as f32 + 0.5).collect();

    let conv =
        CausalConv1d::new(Arc::clone(&device), Arc::clone(&queue), channels, groups, k).unwrap();
    conv.set_weights(&w).unwrap();
    conv.reset_state();

    let row_buf = upload(&device, &queue, &row, "b_row");
    let out_buf = GpuBuffer::zeros(
        &device,
        &queue,
        channels * std::mem::size_of::<f32>(),
        Some("b_out"),
    )
    .unwrap();
    let mut enc = device.create_command_encoder(&Default::default());
    conv.decode(&mut enc, &row_buf, &out_buf).unwrap();
    queue.submit(std::iter::once(enc.finish()));

    let got = read(&device, &queue, &out_buf);
    let want =
        causal_conv1d_decode_ref(&w, &vec![0.0; channels], &row, channels, groups, k).unwrap();
    approx_eq(&got, &want, 1e-6, "fresh decode");

    // After the step the state holds exactly the row.
    approx_eq(
        &conv.read_state().unwrap(),
        &row,
        1e-6,
        "state after fresh decode",
    );

    // reset_state must clear it again, so the same call cannot read history.
    conv.reset_state();
    assert!(conv.read_state().unwrap().iter().all(|v| *v == 0.0));
}

#[tokio::test]
async fn wgsl_kernel3_grouped_state_carry_across_prefill_chunks() {
    let (_c, device, queue) = gpu().await;
    let (channels, groups, k, seq) = (6usize, 3usize, 3usize, 7usize);
    let w = weights(channels, groups, k, 53);
    let input: Vec<f32> = (0..seq * channels)
        .map(|i| ((i * 19 % 29) as f32) * 0.03 - 0.2)
        .collect();

    let full = causal_conv1d_ref(&w, &input, seq, channels, groups, k).unwrap();

    let conv =
        CausalConv1d::new(Arc::clone(&device), Arc::clone(&queue), channels, groups, k).unwrap();
    conv.set_weights(&w).unwrap();

    // Prefill 2 (less than history), then decode 5; the short-chunk tail must
    // zero-pad the missing row rather than read outside the buffer.
    let prefix = upload(&device, &queue, &input[..2 * channels], "k3_prefix");
    let out_buf = GpuBuffer::zeros(
        &device,
        &queue,
        2 * channels * std::mem::size_of::<f32>(),
        Some("k3_prefix_out"),
    )
    .unwrap();
    let mut enc = device.create_command_encoder(&Default::default());
    conv.prefill(&mut enc, &prefix, &out_buf, 2).unwrap();
    queue.submit(std::iter::once(enc.finish()));
    let mut got = read(&device, &queue, &out_buf);

    let want_tail = causal_conv1d_state_tail_ref(&input[..2 * channels], 2, channels, k).unwrap();
    approx_eq(&conv.read_state().unwrap(), &want_tail, 1e-6, "k3 tail");

    for t in 2..seq {
        let row_buf = upload(
            &device,
            &queue,
            &input[t * channels..(t + 1) * channels],
            "k3_row",
        );
        let out = GpuBuffer::zeros(
            &device,
            &queue,
            channels * std::mem::size_of::<f32>(),
            Some("k3_row_out"),
        )
        .unwrap();
        let mut enc = device.create_command_encoder(&Default::default());
        conv.decode(&mut enc, &row_buf, &out).unwrap();
        queue.submit(std::iter::once(enc.finish()));
        got.extend(read(&device, &queue, &out));
    }
    approx_eq(&got, &full, 1e-6, "kernel3 carry");
}

#[tokio::test]
async fn wgsl_identity_weights_are_a_no_op() {
    let (_c, device, queue) = gpu().await;
    let (channels, groups, k, seq) = (8usize, 2usize, 2usize, 4usize);
    let input: Vec<f32> = (0..seq * channels).map(|i| i as f32 * 1.5).collect();
    let w = identity_weights(channels, groups, k);

    let input_buf = upload(&device, &queue, &input, "id_in");
    let out_buf = GpuBuffer::zeros(
        &device,
        &queue,
        input.len() * std::mem::size_of::<f32>(),
        Some("id_out"),
    )
    .unwrap();
    let conv =
        CausalConv1d::new(Arc::clone(&device), Arc::clone(&queue), channels, groups, k).unwrap();
    conv.set_weights(&w).unwrap();
    let mut enc = device.create_command_encoder(&Default::default());
    conv.prefill(&mut enc, &input_buf, &out_buf, seq as u32)
        .unwrap();
    queue.submit(std::iter::once(enc.finish()));
    approx_eq(&read(&device, &queue, &out_buf), &input, 1e-6, "identity");
}

// ---------------------------------------------------------------------------
// Block AttnRes integration
// ---------------------------------------------------------------------------

fn layer_config(mixer: Option<Conv1dMixerConfig>) -> BlockAttnResConfig {
    let mut cfg = BlockAttnResConfig::new(16);
    cfg.num_blocks = 1;
    cfg.block_size = 1;
    cfg.num_layers = 1;
    cfg.attention_heads = 2; // head_dim 8, q_dim 16, kv_dim 8
    cfg.intermediate_dim = 32;
    cfg.use_moe = false;
    cfg.qk_conv_mixer = mixer;
    cfg
}

fn make_layer(
    device: &Arc<wgpu::Device>,
    queue: &Arc<wgpu::Queue>,
    mixer: Option<Conv1dMixerConfig>,
) -> BlockAttnResLayer {
    BlockAttnResLayer::new(
        Arc::clone(device),
        Arc::clone(queue),
        &layer_config(mixer),
        0,
    )
    .unwrap()
}

fn deterministic(n: usize, seed: u64) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let x = (i as u64 * 2654435761 + seed) % 997;
            (x as f32 / 997.0 - 0.5) * 0.4
        })
        .collect()
}

/// Give every Linear in the layer the same deterministic weights so two layers
/// can be compared bit-for-bit.
fn fill_layer_weights(layer: &BlockAttnResLayer, queue: &wgpu::Queue) {
    let q = layer.q_proj_accessor();
    q.set_weight(queue, &deterministic(q.in_features() * q.out_features(), 1));
    let k = layer.k_proj_accessor();
    k.set_weight(queue, &deterministic(k.in_features() * k.out_features(), 2));
    let v = layer.v_proj_accessor();
    v.set_weight(queue, &deterministic(v.in_features() * v.out_features(), 3));
    let o = layer.out_proj_accessor();
    o.set_weight(queue, &deterministic(o.in_features() * o.out_features(), 4));
    if let Some(g) = layer.ffn_gate_accessor() {
        g.set_weight(queue, &deterministic(g.in_features() * g.out_features(), 5));
    }
    if let Some(u) = layer.ffn_up_accessor() {
        u.set_weight(queue, &deterministic(u.in_features() * u.out_features(), 6));
    }
    if let Some(d) = layer.ffn_down_accessor() {
        d.set_weight(queue, &deterministic(d.in_features() * d.out_features(), 7));
    }
}

fn kv_cache(device: &Arc<wgpu::Device>, queue: &Arc<wgpu::Queue>, max_seq: u32) -> LayerKVCache {
    LayerKVCache::new(Arc::clone(device), Arc::clone(queue), max_seq, 1, 8).unwrap()
}

#[tokio::test]
async fn integration_flag_defaults_off() {
    let (_c, device, queue) = gpu().await;
    let layer = make_layer(&device, &queue, None);
    assert!(layer.q_conv_mixer().is_none());
    assert!(layer.k_conv_mixer().is_none());
    assert!(BlockAttnResConfig::new(16).qk_conv_mixer.is_none());
}

#[tokio::test]
async fn integration_identity_mixer_matches_flag_off() {
    let (_c, device, queue) = gpu().await;
    let seq = 4u32;
    let hidden = 16usize;
    let input: Vec<f32> = (0..seq as usize * hidden)
        .map(|i| ((i * 17 % 23) as f32) * 0.05 - 0.4)
        .collect();
    let input_buf = upload(&device, &queue, &input, "int_in");

    let baseline = make_layer(&device, &queue, None);
    fill_layer_weights(&baseline, &queue);
    let baseline_cache = kv_cache(&device, &queue, 8);
    let out_off = GpuBuffer::zeros(
        &device,
        &queue,
        input.len() * std::mem::size_of::<f32>(),
        Some("off_out"),
    )
    .unwrap();
    let mut enc = device.create_command_encoder(&Default::default());
    baseline
        .forward_prefill(&mut enc, &input_buf, &baseline_cache, seq)
        .unwrap();
    queue.submit(std::iter::once(enc.finish()));
    let off = read(&device, &queue, &out_off);

    let with_conv = make_layer(&device, &queue, Some(Conv1dMixerConfig::default()));
    fill_layer_weights(&with_conv, &queue);
    assert!(with_conv.q_conv_mixer().is_some());
    assert!(with_conv.k_conv_mixer().is_some());
    let conv_cache = kv_cache(&device, &queue, 8);
    let out_on = GpuBuffer::zeros(
        &device,
        &queue,
        input.len() * std::mem::size_of::<f32>(),
        Some("on_out"),
    )
    .unwrap();
    let mut enc = device.create_command_encoder(&Default::default());
    with_conv
        .forward_prefill(&mut enc, &input_buf, &conv_cache, seq)
        .unwrap();
    queue.submit(std::iter::once(enc.finish()));
    let on = read(&device, &queue, &out_on);

    approx_eq(&on, &off, 1e-5, "identity mixer vs flag off");
}

#[tokio::test]
async fn integration_flag_on_advances_state_in_prefill_and_decode() {
    let (_c, device, queue) = gpu().await;
    // Depthwise on Q and K: q_dim = 16, kv_dim = 4, both divisible by groups.
    let mixer = Conv1dMixerConfig {
        groups: 4,
        kernel_size: 2,
        apply_q: true,
        apply_k: true,
    };
    let layer = make_layer(&device, &queue, Some(mixer));
    fill_layer_weights(&layer, &queue);
    let q_conv = layer.q_conv_mixer().expect("q mixer");
    let k_conv = layer.k_conv_mixer().expect("k mixer");
    assert_eq!(q_conv.channels(), 16);
    assert_eq!(k_conv.channels(), 8);

    let seq = 3u32;
    let hidden = 16usize;
    let input: Vec<f32> = (0..seq as usize * hidden)
        .map(|i| ((i * 11 % 31) as f32) * 0.03 - 0.3)
        .collect();
    let input_buf = upload(&device, &queue, &input, "state_in");
    let cache = kv_cache(&device, &queue, 8);

    let mut enc = device.create_command_encoder(&Default::default());
    layer
        .forward_prefill(&mut enc, &input_buf, &cache, seq)
        .unwrap();
    queue.submit(std::iter::once(enc.finish()));

    let q_state_after_prefill = q_conv.read_state().unwrap();
    let k_state_after_prefill = k_conv.read_state().unwrap();
    assert_eq!(q_state_after_prefill.len(), 16);
    assert_eq!(k_state_after_prefill.len(), 8);
    assert!(
        q_state_after_prefill.iter().any(|v| v.abs() > 1e-6),
        "Q history should hold the last projected row"
    );

    // Decode one token; both histories must move to the new projected row.
    let token: Vec<f32> = (0..hidden).map(|i| (i as f32) * 0.02 + 0.1).collect();
    let token_buf = upload(&device, &queue, &token, "state_token");
    let mut enc = device.create_command_encoder(&Default::default());
    let decoded = layer
        .forward_decode_token_direct(&mut enc, &token_buf, &cache, None)
        .unwrap();
    queue.submit(std::iter::once(enc.finish()));
    assert_eq!(decoded.size(), hidden * std::mem::size_of::<f32>());

    let q_state_after_decode = q_conv.read_state().unwrap();
    assert_ne!(
        q_state_after_prefill, q_state_after_decode,
        "state must advance on decode"
    );
    let k_state_after_decode = k_conv.read_state().unwrap();
    assert_ne!(k_state_after_prefill, k_state_after_decode);

    // Reset returns both histories to zero.
    layer.reset_conv_state();
    assert!(q_conv.read_state().unwrap().iter().all(|v| *v == 0.0));
    assert!(k_conv.read_state().unwrap().iter().all(|v| *v == 0.0));
}

#[tokio::test]
async fn integration_rejects_groups_that_do_not_divide_q_or_k() {
    let (_c, device, queue) = gpu().await;
    // q_dim 16 and kv_dim 4: 5 does not divide 4.
    let mixer = Conv1dMixerConfig {
        groups: 5,
        kernel_size: 2,
        apply_q: false,
        apply_k: true,
    };
    let err = BlockAttnResLayer::new(
        Arc::clone(&device),
        Arc::clone(&queue),
        &layer_config(Some(mixer)),
        0,
    );
    assert!(err.is_err(), "invalid group count must be rejected");
}
