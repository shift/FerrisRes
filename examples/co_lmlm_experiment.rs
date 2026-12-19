//! Toy Co-LMLM experiment: continuous-query retrieval interleaved with
//! next-token prediction on a synthetic copy task.
//!
//! Mechanism from *Co-LMLM: Continuous-Query Limited Memory Language Models*
//! (Feldman et al., arXiv 2607.07707). This is a CPU demonstration, not a
//! reproduction of the paper: see `docs/research/co-lmlm-experiment.md`.
//!
//! The knowledge base holds one entry per fact `(name, value)`:
//!
//! ```text
//! key = normalize(code[name] + code[value])  ->  tokens [name, IS, value]
//! ```
//!
//! A query context is `[name, value]`; the model must form a continuous query
//! that retrieves the matching fact and copy its first token (`name`). Keys
//! are sums of fixed per-token code vectors, so a query head that learns the
//! linear rule `W · emb[t] ≈ 2 · code[t]` generalises to held-out pairs.
//!
//! ```bash
//! cargo run --release --example co_lmlm_experiment
//! ```

use anyhow::Result;
use ferrisres::training::co_lmlm::{CoLmlmConfig, CoLmlmModel, KnowledgeBase, XorShift64};

const N_NAMES: usize = 8;
const N_VALUES: usize = 8;
const IS_TOKEN: u32 = (N_NAMES + N_VALUES) as u32;
const VOCAB: usize = N_NAMES + N_VALUES + 1;
const QUERY_DIM: usize = 8;
const HIDDEN_DIM: usize = 16;
const TOP_K: usize = 2;
const STEPS: usize = 300;
const LOG_EVERY: usize = 50;
const SEED: u64 = 0x00C0_1A1B;

fn main() -> Result<()> {
    let mut rng = XorShift64::new(SEED);

    // Fixed per-token code vectors. KB keys are sums of these, so retrieval
    // is compositional rather than a per-fact lookup table.
    let mut codes = vec![vec![0.0f32; QUERY_DIM]; VOCAB];
    for code in &mut codes {
        for x in code {
            *x = rng.uniform(-1.0, 1.0);
        }
    }

    // One KB entry per fact, keyed by the composed code of the two entities.
    let mut kb = KnowledgeBase::new();
    let mut facts: Vec<(u32, u32)> = Vec::new();
    for a in 0..N_NAMES {
        for b in 0..N_VALUES {
            let name = a as u32;
            let value = (N_NAMES + b) as u32;
            let mut key = vec![0.0f32; QUERY_DIM];
            for j in 0..QUERY_DIM {
                key[j] = codes[name as usize][j] + codes[value as usize][j];
            }
            normalize(&mut key);
            kb.insert(key, vec![name, IS_TOKEN, value])?;
            facts.push((name, value));
        }
    }

    // Deterministic 80/20 split: every 5th pair is held out. All names and
    // values still occur in training, so only the *combination* is unseen.
    let mut train: Vec<(u32, u32)> = Vec::new();
    let mut held_out: Vec<(u32, u32)> = Vec::new();
    for (i, &pair) in facts.iter().enumerate() {
        if i % 5 == 0 {
            held_out.push(pair);
        } else {
            train.push(pair);
        }
    }

    let config = CoLmlmConfig {
        hidden_dim: HIDDEN_DIM,
        query_dim: QUERY_DIM,
        vocab_size: VOCAB,
        top_k: TOP_K,
        copy_weight: 0.3,
        retrieval_temperature: 0.1,
        learning_rate: 0.2,
    };
    let mut model = CoLmlmModel::with_seed(config, SEED)?;

    println!("Co-LMLM toy experiment (arXiv 2607.07707)");
    println!(
        "kb facts: {} | top_k: {} | hidden: {} | query: {} | train pairs: {} | held-out: {}",
        kb.len(),
        TOP_K,
        HIDDEN_DIM,
        QUERY_DIM,
        train.len(),
        held_out.len()
    );

    let mut order = XorShift64::new(SEED ^ 0xA5A5_5A5A);
    for block in 0..=(STEPS / LOG_EVERY) {
        println!(
            "step {:>3}: loss {:.4}",
            block * LOG_EVERY,
            average_loss(&model, &train, &kb)?
        );
        if block == STEPS / LOG_EVERY {
            break;
        }
        for _ in 0..LOG_EVERY {
            let (name, value) = train[(order.next_u64() as usize) % train.len()];
            model.train_step(&[name, value], name, &kb)?;
        }
    }

    // Held-out queries: unseen (name, value) combinations of seen tokens.
    let mut first_token_ok = 0usize;
    let mut exact_fact_ok = 0usize;
    let mut copy_ok = 0usize;
    for &(name, value) in &held_out {
        let out = model.forward(&[name, value], &kb)?;
        if let Some(top) = out.retrieved.first() {
            if top.tokens.first() == Some(&name) {
                first_token_ok += 1;
            }
            if top.tokens.as_slice() == [name, IS_TOKEN, value].as_slice() {
                exact_fact_ok += 1;
            }
        }
        let argmax = out
            .logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as u32);
        if argmax == Some(name) {
            copy_ok += 1;
        }
    }
    let n = held_out.len() as f32;
    println!("held-out queries: {}", held_out.len());
    println!(
        "factual precision (first retrieved token): {:.2}",
        first_token_ok as f32 / n
    );
    println!(
        "factual precision (exact top-1 fact):      {:.2}",
        exact_fact_ok as f32 / n
    );
    println!(
        "copy accuracy (logit argmax):              {:.2}",
        copy_ok as f32 / n
    );

    Ok(())
}

fn average_loss(model: &CoLmlmModel, pairs: &[(u32, u32)], kb: &KnowledgeBase) -> Result<f32> {
    let mut sum = 0.0f32;
    for &(name, value) in pairs {
        sum += model.loss(&[name, value], name, kb)?;
    }
    Ok(sum / pairs.len() as f32)
}

fn normalize(v: &mut [f32]) {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        for x in v {
            *x /= norm;
        }
    }
}
