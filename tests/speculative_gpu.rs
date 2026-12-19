//! GPU speculative-decoding parity smoke test.
//!
//! Runs the tiny zero-weight `BlockAttnResModel` through `TokenGenerator` with
//! greedy speculative ngram-mod decoding enabled and checks that the output is
//! identical to the non-speculative greedy path. Prints `skipped: no adapter`
//! on hosts without a wgpu adapter instead of passing silently.

use std::sync::Arc;

use ferrisres::compute::{GpuBuffer, WgpuCompute};
use ferrisres::inference::generator::{GenerateConfig, TokenGenerator};
use ferrisres::inference::speculative::{NgramModConfig, SpeculativeConfig};
use ferrisres::inference::LogitProcessorConfig;
use ferrisres::model::embedding::TokenEmbedding;
use ferrisres::model::lm_head::LMHead;
use ferrisres::model::{BlockAttnResConfig, BlockAttnResModel};

fn spec_config() -> SpeculativeConfig {
    let ngram_mod = NgramModConfig {
        table_bits: 10,
        n_match: 2,
        n_min: 1,
        n_max: 4,
        shared_pool: false,
    };
    SpeculativeConfig {
        draft_length: 4,
        ngram_mod,
        ..Default::default()
    }
}

fn setup() -> Option<(Arc<wgpu::Device>, Arc<wgpu::Queue>)> {
    match pollster::block_on(WgpuCompute::new()) {
        Ok(compute) => Some((
            Arc::new(compute.device().clone()),
            Arc::new(compute.queue().clone()),
        )),
        Err(e) => {
            eprintln!("skipped: no adapter ({e})");
            None
        }
    }
}

#[test]
fn gpu_speculative_greedy_matches_non_speculative() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let vocab = 16usize;
    let hidden_dim = 16usize;
    let mut model_cfg = BlockAttnResConfig::new(hidden_dim);
    model_cfg.num_blocks = 1;
    model_cfg.block_size = 1;
    model_cfg.num_layers = 1;
    // The dense GPU layer stores one KV head; keep attention_heads == 1 so the
    // ModelKVCache geometry matches the layer's KV projection.
    model_cfg.attention_heads = 1;
    model_cfg.intermediate_dim = hidden_dim * 2;

    let make_gen = || {
        let model = BlockAttnResModel::new(
            Arc::clone(&device),
            Arc::clone(&queue),
            model_cfg.clone(),
            vocab,
        )
        .expect("model");
        let embedding = TokenEmbedding::new(
            Arc::clone(&device),
            Arc::clone(&queue),
            hidden_dim,
            vocab,
        )
        .expect("embedding");
        let lm_head =
            LMHead::new(Arc::clone(&device), Arc::clone(&queue), hidden_dim, vocab)
                .expect("lm_head");
        TokenGenerator::new(
            Arc::new(model),
            lm_head,
            embedding,
            Arc::clone(&device),
            Arc::clone(&queue),
            64,
        )
        .expect("generator")
    };

    let prompt = vec![0u32; 8];
    let base_cfg = GenerateConfig {
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        repetition_penalty: 1.0,
        frequency_penalty: 0.0,
        presence_penalty: 0.0,
        max_tokens: 12,
        eos_token: None,
        ..Default::default()
    };
    assert!(base_cfg.speculative.is_none());
    let base_gen = make_gen();
    let baseline = base_gen.generate(&prompt, &base_cfg).expect("baseline");
    assert_eq!(baseline.len(), 12);

    let spec_gen = make_gen();
    let spec_cfg = GenerateConfig {
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        repetition_penalty: 1.0,
        frequency_penalty: 0.0,
        presence_penalty: 0.0,
        max_tokens: 12,
        eos_token: None,
        speculative: Some(spec_config()),
        ..Default::default()
    };
    let got = spec_gen
        .generate(&prompt, &spec_cfg)
        .expect("speculative generation");
    assert_eq!(got, baseline, "GPU speculative greedy output diverged");
    let stats = spec_gen
        .last_speculative_stats()
        .expect("speculative stats recorded");
    assert!(stats.calls > 0);
    assert!(stats.draft_tokens_proposed > 0);
    assert!(stats.draft_tokens_accepted > 0);

    // Sampling + speculative must be refused by name before any forward.
    let bad_cfg = GenerateConfig {
        temperature: 0.7,
        top_k: 0,
        top_p: 1.0,
        repetition_penalty: 1.0,
        frequency_penalty: 0.0,
        presence_penalty: 0.0,
        max_tokens: 12,
        eos_token: None,
        speculative: Some(spec_config()),
        ..Default::default()
    };
    let err = spec_gen
        .generate(&prompt, &bad_cfg)
        .expect_err("sampling must be refused")
        .to_string();
    assert!(err.contains("spec_sampling_unsupported"), "{err}");

    // Keep imports exercised on hosts with adapters.
    let _ = LogitProcessorConfig::greedy();
    let _ = GpuBuffer::new(&device, 16, Some("spec_gpu_noop"));
}
