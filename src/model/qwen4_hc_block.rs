//! Hyper-connection block composition for Qwen4-Exp.
//!
//! Qwen4-Exp replaces the usual `x + block(x)` residual with four parallel
//! streams. One trunk block is:
//!
//! ```text
//! mixed, inject = hc_mix(res, hc_attn_*)      # [n_embd, T], [hc, T]
//! attn          = token_mixer(mixed)          # SSM or full attention
//! res           = hc_combine(res, attn, inject)
//! mixed, inject = hc_mix(res, hc_ffn_*)
//! ffn           = moe_shared(mixed)
//! res           = hc_combine(res, ffn, inject)
//! ```
//!
//! and the final output mixer is a single HC mix with no inject. This module
//! wires those pieces around caller-supplied token-mixer/FFN closures, so the
//! model assembly can plug in the SSM, full-attention and MoE implementations
//! without duplicating the HC routing.
//!
//! Layout follows ggml: `res[(t * hc + s) * n_embd + c]`.

use crate::error::{FerrisResError, Result};
use crate::model::hyper_connection::{self, HcMix, HyperConnection};

/// Borrowed weights for one HC mixer (the merged down+inject layout).
#[derive(Debug, Clone, Copy)]
pub struct HcModuleWeights<'a> {
    /// `hc_*_norm.weight`, `[n_embd, hc]`.
    pub norm: &'a [f32],
    /// `hc_*_down_inject.weight`, `[hc_dim, low_rank + hc]`.
    pub down_inject: &'a [f32],
    /// `hc_*_up.weight`, `[hc_dim, low_rank]` in GGUF layout.
    pub up: &'a [f32],
}

impl<'a> HcModuleWeights<'a> {
    pub fn validate(&self, hc: &HyperConnection) -> Result<()> {
        let checks = [
            ("hc norm", self.norm.len(), hc.hc_dim()),
            (
                "hc down_inject",
                self.down_inject.len(),
                hc.hc_dim() * hc.down_inject_rows(),
            ),
            ("hc up", self.up.len(), hc.hc_dim() * hc.low_rank),
        ];
        for (name, got, want) in checks {
            if got != want {
                return Err(FerrisResError::Shape(format!(
                    "{} has {} values, expected {}",
                    name, got, want
                )));
            }
        }
        Ok(())
    }
}

/// Both HC mixers of one trunk block.
#[derive(Debug, Clone, Copy)]
pub struct HcBlockWeights<'a> {
    pub attn: HcModuleWeights<'a>,
    pub ffn: HcModuleWeights<'a>,
}

/// Weights for the final `output_hc_*` mixer (no inject half).
#[derive(Debug, Clone, Copy)]
pub struct HcHeadWeights<'a> {
    pub norm: &'a [f32],
    pub down: &'a [f32],
    pub up: &'a [f32],
}

impl<'a> HcHeadWeights<'a> {
    pub fn validate(&self, hc: &HyperConnection) -> Result<()> {
        let checks = [
            ("output_hc_norm", self.norm.len(), hc.hc_dim()),
            ("output_hc_down", self.down.len(), hc.hc_dim() * hc.low_rank),
            ("output_hc_up", self.up.len(), hc.hc_dim() * hc.low_rank),
        ];
        for (name, got, want) in checks {
            if got != want {
                return Err(FerrisResError::Shape(format!(
                    "{} has {} values, expected {}",
                    name, got, want
                )));
            }
        }
        Ok(())
    }
}

/// Intermediate tensors of one block, useful for golden dumps and diagnostics.
#[derive(Debug, Clone, PartialEq)]
pub struct HcBlockOutput {
    /// `[n_embd, hc, T]` after the block.
    pub res: Vec<f32>,
    pub attn_mixed: Vec<f32>,
    pub attn_inject: Vec<f32>,
    pub attn_out: Vec<f32>,
    pub ffn_mixed: Vec<f32>,
    pub ffn_inject: Vec<f32>,
    pub ffn_out: Vec<f32>,
}

/// Broadcast the `[T, n_embd]` embedding into `hc` identical residual streams
/// (`[n_embd, hc, T]`).
pub fn init_streams(
    embedding: &[f32],
    n_embd: usize,
    hc: usize,
    n_tokens: usize,
) -> Result<Vec<f32>> {
    if embedding.len() != n_tokens * n_embd {
        return Err(FerrisResError::Shape(format!(
            "embedding has {} values, expected {} ({} tokens x {})",
            embedding.len(),
            n_tokens * n_embd,
            n_tokens,
            n_embd
        )));
    }
    if n_embd == 0 || hc == 0 {
        return Err(FerrisResError::Shape(
            "embedding width and stream count must be greater than zero".into(),
        ));
    }
    let mut out = vec![0.0f32; n_tokens * hc * n_embd];
    for t in 0..n_tokens {
        for s in 0..hc {
            let dst = (t * hc + s) * n_embd;
            out[dst..dst + n_embd].copy_from_slice(&embedding[t * n_embd..(t + 1) * n_embd]);
        }
    }
    Ok(out)
}

fn check_block_out(name: &str, out: &[f32], n_embd: usize, n_tokens: usize) -> Result<()> {
    if out.len() != n_embd * n_tokens {
        return Err(FerrisResError::Shape(format!(
            "{} returned {} values, expected {} ({} tokens x {})",
            name,
            out.len(),
            n_embd * n_tokens,
            n_tokens,
            n_embd
        )));
    }
    Ok(())
}

/// Run one HC block around a token-mixer closure and an FFN closure.
///
/// Both closures receive the mixed `[n_embd, T]` stream and must return a
/// `[n_embd, T]` block output. The SSM/full-attention and MoE layers plug in
/// here.
pub fn block<M, F>(
    hc: HyperConnection,
    weights: &HcBlockWeights<'_>,
    res: &[f32],
    n_tokens: usize,
    eps: f32,
    mut token_mixer: M,
    mut ffn: F,
) -> Result<HcBlockOutput>
where
    M: FnMut(&[f32]) -> Result<Vec<f32>>,
    F: FnMut(&[f32]) -> Result<Vec<f32>>,
{
    if res.len() != hc.hc_dim() * n_tokens {
        return Err(FerrisResError::Shape(format!(
            "HC block residual has {} values, expected {} ({} tokens x {})",
            res.len(),
            hc.hc_dim() * n_tokens,
            n_tokens,
            hc.hc_dim()
        )));
    }
    weights.attn.validate(&hc)?;
    weights.ffn.validate(&hc)?;

    let HcMix {
        mixed: attn_mixed,
        inject: attn_inject,
    } = hyper_connection::mix(
        hc,
        res,
        weights.attn.norm,
        weights.attn.down_inject,
        weights.attn.up,
        n_tokens,
        eps,
    )?;
    let attn_out = token_mixer(&attn_mixed)?;
    check_block_out("token mixer", &attn_out, hc.n_embd, n_tokens)?;

    let after_attn =
        hyper_connection::combine(res, &attn_out, &attn_inject, hc.n_embd, hc.hc, n_tokens)?;

    let HcMix {
        mixed: ffn_mixed,
        inject: ffn_inject,
    } = hyper_connection::mix(
        hc,
        &after_attn,
        weights.ffn.norm,
        weights.ffn.down_inject,
        weights.ffn.up,
        n_tokens,
        eps,
    )?;
    let ffn_out = ffn(&ffn_mixed)?;
    check_block_out("FFN", &ffn_out, hc.n_embd, n_tokens)?;

    let final_res = hyper_connection::combine(
        &after_attn,
        &ffn_out,
        &ffn_inject,
        hc.n_embd,
        hc.hc,
        n_tokens,
    )?;

    Ok(HcBlockOutput {
        res: final_res,
        attn_mixed,
        attn_inject,
        attn_out,
        ffn_mixed,
        ffn_inject,
        ffn_out,
    })
}

/// Final `output_hc_*` mixer: `[n_embd, hc, T]` → `[n_embd, T]` (the logits
/// input; qwen4exp has no separate output norm).
pub fn head_mix(
    hc: HyperConnection,
    weights: &HcHeadWeights<'_>,
    res: &[f32],
    n_tokens: usize,
    eps: f32,
) -> Result<Vec<f32>> {
    if res.len() != hc.hc_dim() * n_tokens {
        return Err(FerrisResError::Shape(format!(
            "HC head residual has {} values, expected {} ({} tokens x {})",
            res.len(),
            hc.hc_dim() * n_tokens,
            n_tokens,
            hc.hc_dim()
        )));
    }
    weights.validate(&hc)?;
    hyper_connection::mix_final(
        hc,
        res,
        weights.norm,
        weights.down,
        weights.up,
        n_tokens,
        eps,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hc() -> HyperConnection {
        HyperConnection::new(2, 2, 2).unwrap()
    }

    struct W {
        an: Vec<f32>,
        adi: Vec<f32>,
        au: Vec<f32>,
        fnn: Vec<f32>,
        fdi: Vec<f32>,
        fu: Vec<f32>,
        hn: Vec<f32>,
        hd: Vec<f32>,
        hu: Vec<f32>,
    }

    fn weights() -> W {
        W {
            an: vec![1.1, 0.9, 1.05, 0.95],
            adi: vec![
                0.1, -0.2, 0.3, 0.05, //
                -0.3, 0.2, 0.1, 0.4, //
                0.2, 0.05, -0.1, 0.25, //
                -0.15, 0.3, 0.5, -0.2,
            ],
            au: vec![0.3, -0.2, -0.1, 0.5, 0.2, 0.1, 0.4, -0.3],
            fnn: vec![0.85, 1.15, 1.0, 1.1],
            fdi: vec![
                0.25, 0.1, -0.2, 0.05, //
                -0.1, 0.3, 0.4, -0.25, //
                0.05, -0.15, 0.2, 0.35, //
                0.3, 0.2, -0.1, 0.15,
            ],
            fu: vec![0.4, -0.2, 0.1, 0.3, -0.3, 0.2, 0.3, 0.1],
            hn: vec![0.9, 1.2, 1.05, 0.8],
            hd: vec![0.2, -0.1, 0.3, 0.4, -0.2, 0.5, 0.1, 0.25],
            hu: vec![0.5, -0.1, -0.2, 0.4, 0.3, 0.2, 0.1, -0.3],
        }
    }

    fn block_weights(w: &W) -> HcBlockWeights<'_> {
        HcBlockWeights {
            attn: HcModuleWeights {
                norm: &w.an,
                down_inject: &w.adi,
                up: &w.au,
            },
            ffn: HcModuleWeights {
                norm: &w.fnn,
                down_inject: &w.fdi,
                up: &w.fu,
            },
        }
    }

    fn head_weights(w: &W) -> HcHeadWeights<'_> {
        HcHeadWeights {
            norm: &w.hn,
            down: &w.hd,
            up: &w.hu,
        }
    }

    const EMB: [[f32; 2]; 2] = [[0.5, -1.0], [1.5, 0.25]];

    // Python mirror of the reference HC mix/combine, f32 at every step.
    const ATTN_MIXED: [[f32; 2]; 2] = [[0.34663403, -0.58617973], [0.76575017, 0.10866757]];
    const ATTN_INJECT: [[f32; 2]; 2] = [[-0.14230236, 0.06324550], [0.11305079, 0.26039460]];
    const ATTN_OUT: [[f32; 2]; 2] = [[0.94326806, -0.92235947], [1.78150034, 0.46733513]];
    const FFN_MIXED: [[f32; 2]; 2] = [[0.39195150, -0.63745558], [0.63947368, 0.17390898]];
    const FFN_INJECT: [[f32; 2]; 2] = [[-0.01619217, -0.15901214], [0.20009582, 0.16722396]];
    const FFN_OUT: [[f32; 2]; 2] = [[-0.80402422, -1.31872773], [-0.68026316, -0.91304553]];
    const RES: [[[f32; 2]; 2]; 2] = [
        [[0.57875156, -3.16489458], [0.73285306, -3.16561842]],
        [[2.63399720, -0.26036698], [2.77513599, -0.21137023]],
    ];
    const HEAD: [[f32; 2]; 2] = [[0.13901207, -0.68517685], [0.71248710, -0.06234490]];

    fn assert_close(got: &[f32], want: &[f32]) {
        assert_eq!(got.len(), want.len());
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!(
                (g - w).abs() <= 3e-6,
                "index {}: got {:.8}, want {:.8}",
                i,
                g,
                w
            );
        }
    }

    #[test]
    fn embedding_broadcast_matches_layout() {
        let emb: Vec<f32> = EMB.iter().flatten().copied().collect();
        let out = init_streams(&emb, 2, 2, 2).unwrap();
        // token 0 stream 0 = [0.5,-1.0], stream 1 same; token 1 = [1.5,0.25].
        assert_eq!(out, vec![0.5, -1.0, 0.5, -1.0, 1.5, 0.25, 1.5, 0.25]);
    }

    #[test]
    fn block_and_head_match_reference() {
        let h = hc();
        let w = weights();
        let bw = block_weights(&w);
        let emb: Vec<f32> = EMB.iter().flatten().copied().collect();
        let res = init_streams(&emb, 2, 2, 2).unwrap();

        let out = block(
            h,
            &bw,
            &res,
            2,
            1e-6,
            |mixed| {
                let mut v = mixed.to_vec();
                for x in &mut v {
                    *x = *x * 2.0 + 0.25;
                }
                Ok(v)
            },
            |mixed| {
                let mut v = mixed.to_vec();
                for x in &mut v {
                    *x = *x * 0.5 - 1.0;
                }
                Ok(v)
            },
        )
        .unwrap();

        assert_close(&out.attn_mixed, &ATTN_MIXED.concat());
        assert_close(&out.attn_inject, &ATTN_INJECT.concat());
        assert_close(&out.attn_out, &ATTN_OUT.concat());
        assert_close(&out.ffn_mixed, &FFN_MIXED.concat());
        assert_close(&out.ffn_inject, &FFN_INJECT.concat());
        assert_close(&out.ffn_out, &FFN_OUT.concat());
        assert_close(&out.res, &RES.concat().concat());

        let head = head_mix(h, &head_weights(&w), &out.res, 2, 1e-6).unwrap();
        // head is [n_embd, T]: token-major expected.
        assert_close(&head, &HEAD.concat());
    }

    #[test]
    fn callbacks_execute_once_per_block_and_shape_is_checked() {
        let h = hc();
        let w = weights();
        let bw = block_weights(&w);
        let emb: Vec<f32> = EMB.iter().flatten().copied().collect();
        let res = init_streams(&emb, 2, 2, 2).unwrap();
        let mut attn_calls = 0;
        let mut ffn_calls = 0;
        block(
            h,
            &bw,
            &res,
            2,
            1e-6,
            |m| {
                attn_calls += 1;
                Ok(m.to_vec())
            },
            |m| {
                ffn_calls += 1;
                Ok(m.to_vec())
            },
        )
        .unwrap();
        assert_eq!((attn_calls, ffn_calls), (1, 1));

        let err = block(
            h,
            &bw,
            &res,
            2,
            1e-6,
            |_| Ok(vec![0.0; 3]),
            |m| Ok(m.to_vec()),
        )
        .unwrap_err();
        assert!(format!("{}", err).contains("token mixer"));
    }

    #[test]
    fn rejects_bad_shapes() {
        let h = hc();
        let w = weights();
        let mut bw = block_weights(&w);
        assert!(init_streams(&[1.0, 2.0], 2, 2, 2).is_err());
        bw.attn.up = &w.au[..3];
        assert!(bw.attn.validate(&h).is_err());

        let mut hw = head_weights(&w);
        hw.down = &w.hd[..3];
        assert!(hw.validate(&h).is_err());

        let res = vec![0.0; 8];
        assert!(head_mix(h, &head_weights(&w), &res[..4], 2, 1e-6).is_err());
    }
}
