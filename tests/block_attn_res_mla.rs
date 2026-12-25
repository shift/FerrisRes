//! GPU tests for the MLA latent path in `BlockAttnResLayer`.
//!
//! Ignored by default because they need a wgpu adapter; run with
//! `cargo test --test block_attn_res_mla -- --ignored` on a GPU host.

use ferrisres::compute::{GpuBuffer, WgpuCompute};
use ferrisres::inference::kv_cache::LayerKVCache;
use ferrisres::model::{BlockAttnResConfig, BlockAttnResLayer, BlockAttnResModel};
use std::sync::Arc;

async fn gpu() -> (WgpuCompute, Arc<wgpu::Device>, Arc<wgpu::Queue>) {
    let compute = WgpuCompute::new()
        .await
        .expect("requires a GPU adapter for the block_attn_res_mla tests");
    let device = Arc::new(compute.device().clone());
    let queue = Arc::new(compute.queue().clone());
    (compute, device, queue)
}

fn latent_config(hidden: usize) -> BlockAttnResConfig {
    let mut config = BlockAttnResConfig::new(hidden);
    config.num_blocks = 1;
    config.block_size = 2;
    config.num_layers = 2;
    config.attention_heads = 2;
    config.intermediate_dim = 2 * hidden;
    config.use_moe = false;
    config.value_residual = true;
    config.latent_dim = Some(hidden / 2);
    config
}

fn deterministic(n: usize, seed: u64) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let x = (i as u64 * 2654435761 + seed) % 997;
            (x as f32 / 997.0 - 0.5) * 0.4
        })
        .collect()
}

fn upload(device: &wgpu::Device, queue: &wgpu::Queue, data: &[f32], label: &str) -> GpuBuffer {
    let buf = GpuBuffer::zeros(
        device,
        queue,
        data.len() * std::mem::size_of::<f32>(),
        Some(label),
    )
    .unwrap();
    queue.write_buffer(buf.buffer(), 0, bytemuck::cast_slice(data));
    buf
}

fn fill_layer_weights(layer: &BlockAttnResLayer, queue: &wgpu::Queue) {
    let mut seed = 1u64;
    let mut fill = |linear: &ferrisres::model::Linear| {
        linear.set_weight(
            queue,
            &deterministic(linear.in_features() * linear.out_features(), seed),
        );
        seed += 1;
    };
    fill(layer.q_proj_accessor());
    fill(layer.k_proj_accessor());
    fill(layer.v_proj_accessor());
    fill(layer.out_proj_accessor());
    fill(layer.q_latent().unwrap());
    fill(layer.k_latent().unwrap());
    fill(layer.v_latent().unwrap());
    fill(layer.out_latent().unwrap());
    if let Some(proj) = layer.value_residual_proj_accessor() {
        fill(proj);
    }
    if let Some(g) = layer.ffn_gate_accessor() {
        fill(g);
    }
    if let Some(u) = layer.ffn_up_accessor() {
        fill(u);
    }
    if let Some(d) = layer.ffn_down_accessor() {
        fill(d);
    }
}

#[tokio::test]
#[ignore = "requires a GPU adapter; run with --ignored on a GPU host"]
async fn latent_layer_prefill_and_decode() {
    let (_c, device, queue) = gpu().await;
    let hidden = 16usize;
    let config = latent_config(hidden);
    let layer =
        BlockAttnResLayer::new(Arc::clone(&device), Arc::clone(&queue), &config, 0).unwrap();

    assert_eq!(layer.latent_dim(), hidden / 2);
    assert!(layer.q_latent().is_some());
    assert!(layer.k_latent().is_some());
    assert!(layer.v_latent().is_some());
    assert!(layer.out_latent().is_some());
    assert_eq!(layer.q_latent().unwrap().in_features(), hidden);
    assert_eq!(layer.q_latent().unwrap().out_features(), hidden / 2);

    fill_layer_weights(&layer, &queue);

    // num_heads=2, latent head dim = (hidden/2)/2 = hidden/4.
    let cache = LayerKVCache::new(
        Arc::clone(&device),
        Arc::clone(&queue),
        8,
        2,
        (hidden / 4) as u32,
    )
    .unwrap();

    let seq = 3u32;
    let input = upload(
        &device,
        &queue,
        &deterministic(seq as usize * hidden, 11),
        "mla_prefill_in",
    );
    let mut enc = device.create_command_encoder(&Default::default());
    let prefill_out = layer
        .forward_prefill(&mut enc, &input, &cache, seq)
        .unwrap();
    queue.submit(std::iter::once(enc.finish()));
    assert_eq!(
        prefill_out.size(),
        seq as usize * hidden * std::mem::size_of::<f32>()
    );

    let token = upload(&device, &queue, &deterministic(hidden, 12), "mla_decode_in");
    let mut enc = device.create_command_encoder(&Default::default());
    let decode_out = layer
        .forward_decode_token_direct(&mut enc, &token, &cache, None)
        .unwrap();
    queue.submit(std::iter::once(enc.finish()));
    assert_eq!(decode_out.size(), hidden * std::mem::size_of::<f32>());
    assert_eq!(cache.current_len(), seq + 1);
}

#[tokio::test]
#[ignore = "requires a GPU adapter; run with --ignored on a GPU host"]
async fn latent_model_forward_and_inter_block() {
    let (_c, device, queue) = gpu().await;
    let hidden = 16usize;
    let config = latent_config(hidden);
    let model =
        BlockAttnResModel::new(Arc::clone(&device), Arc::clone(&queue), config, 100).unwrap();

    for layer in model.layers() {
        fill_layer_weights(layer, &queue);
    }

    let batch = 4u32;
    let input = upload(
        &device,
        &queue,
        &deterministic(batch as usize * hidden, 21),
        "mla_model_in",
    );
    let output = GpuBuffer::new(
        &device,
        batch as usize * hidden * std::mem::size_of::<f32>(),
        Some("mla_model_out"),
    )
    .unwrap();
    model.forward(&input, &output, batch).unwrap();

    // Inter-block attention in latent space: [entries, batch, hidden] keys,
    // [batch, hidden] query and output.
    let layer = &model.layers()[0];
    let entries = 2u32;
    let block_reps = upload(
        &device,
        &queue,
        &deterministic(entries as usize * batch as usize * hidden, 31),
        "mla_block_reps",
    );
    let query = upload(
        &device,
        &queue,
        &deterministic(batch as usize * hidden, 32),
        "mla_query",
    );
    let attn_out = GpuBuffer::zeros(
        &device,
        &queue,
        batch as usize * hidden * std::mem::size_of::<f32>(),
        Some("mla_inter_out"),
    )
    .unwrap();
    let mut enc = device.create_command_encoder(&Default::default());
    layer
        .forward_inter_block(&mut enc, &block_reps, &query, &attn_out, entries, batch)
        .unwrap();
    queue.submit(std::iter::once(enc.finish()));
}
