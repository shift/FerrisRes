//! QSA (query-sparse attention) indexer and persistent pooled-key cache.
//!
//! Qwen4-Exp full-attention layers do not attend to every cached cell. A small
//! indexer (4 heads × 128) scores blocks of `compress_ratio = 4` consecutive
//! cells, keeps the best `indexer_top_k / compress_ratio = 512` blocks plus the
//! incomplete tail, and the attention layer sees only those cells.
//!
//! This module implements the cache and selection half:
//!
//! * each cached cell stores `[raw key | pooled key]` (`indexer_kpool_row = 2`);
//! * complete blocks are pooled once, in sequence/cache order, by mean → RMS
//!   norm (`indexer.k_norm`) → M-RoPE at the **first** member's position;
//! * the pooled key lives in the block's last member's row and persists across
//!   decode steps (an append never recomputes an unchanged block);
//! * a token scores all blocks that end at or before it, keeps
//!   `sum_h max(q_h · k_pool, 0) / sqrt(head_dim)`, top-k by score, then expands
//!   the selected blocks to their member cells and appends the incomplete tail.
//!
//! Reference: `build_qsa_sel` in `src/models/qwen4exp.cpp`,
//! `llama_memory_hybrid_idx_context::{kpool_layout_update,kpool_build_state,
//! set_input_kpool}` and the CPU `lightning_indexer` op.

use std::collections::BTreeMap;

use crate::error::{FerrisResError, Result};
use crate::model::qwen4_exp::Qwen4ExpConfig;
use crate::model::qwen4_rope::{apply as apply_rope, apply_head, MRopeConfig, MRopePosition};

/// Indexer shape and selection constants.
#[derive(Debug, Clone, PartialEq)]
pub struct QsaConfig {
    pub n_heads: usize,
    pub head_dim: usize,
    pub kpool: usize,
    pub top_k: usize,
    pub eps: f32,
    pub rope: MRopeConfig,
}

impl QsaConfig {
    pub fn qwen4exp() -> Self {
        Self {
            n_heads: 4,
            head_dim: 128,
            kpool: 4,
            top_k: 2048,
            eps: 1e-6,
            rope: MRopeConfig::qwen4exp(),
        }
    }

    /// Derive from validated model metadata.
    pub fn from_model(cfg: &Qwen4ExpConfig) -> Result<Self> {
        if cfg.indexer_kpool == 0 {
            return Err(FerrisResError::Unsupported(
                "qwen4exp config has no QSA compress ratio".into(),
            ));
        }
        let qsa = Self {
            n_heads: cfg.indexer_n_head,
            head_dim: cfg.indexer_head_size,
            kpool: cfg.indexer_kpool as usize,
            top_k: cfg.indexer_top_k,
            eps: cfg.norm_rms_eps,
            rope: MRopeConfig {
                n_dims: cfg.rope_dimension_count,
                sections: cfg.rope_sections,
                freq_base: cfg.rope_freq_base,
            },
        };
        qsa.validate()?;
        Ok(qsa)
    }

    pub fn validate(&self) -> Result<()> {
        if self.n_heads == 0 || self.head_dim == 0 {
            return Err(FerrisResError::Shape(
                "QSA indexer heads and key length must be greater than zero".into(),
            ));
        }
        if self.kpool <= 1 {
            return Err(FerrisResError::Shape(format!(
                "QSA compress ratio must be greater than one, got {}",
                self.kpool
            )));
        }
        if self.top_k == 0 || self.top_k % self.kpool != 0 {
            return Err(FerrisResError::Shape(format!(
                "QSA top_k {} is not a positive multiple of compress ratio {}",
                self.top_k, self.kpool
            )));
        }
        if !(self.eps.is_finite() && self.eps > 0.0) {
            return Err(FerrisResError::Shape(format!(
                "QSA norm epsilon must be positive and finite, got {}",
                self.eps
            )));
        }
        self.rope.validate(self.head_dim)?;
        Ok(())
    }

    /// Number of complete blocks retained by top-k (`top_k / kpool`).
    pub fn n_top_blocks(&self) -> usize {
        self.top_k / self.kpool
    }
}

/// One appended token, addressed by its global cell and rank within its sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QsaToken {
    pub seq: u32,
    pub cell: usize,
    pub rank: usize,
}

#[derive(Debug, Clone)]
struct QsaCell {
    pos: MRopePosition,
    raw: Vec<f32>,
    pooled: Vec<f32>,
}

#[derive(Debug, Clone)]
struct QsaPool {
    members: Vec<usize>,
    rep: usize,
    first_pos: MRopePosition,
}

#[derive(Debug, Default)]
struct SeqState {
    cells: Vec<usize>,
    pools: Vec<usize>,
}

/// The per-token result of QSA selection.
#[derive(Debug, Clone, PartialEq)]
pub struct QsaSelection {
    /// Selected complete blocks, ascending by pool index.
    pub pool_indices: Vec<usize>,
    /// Selected cache cells: block members in pool order, then the incomplete
    /// tail in rank order.
    pub cells: Vec<usize>,
    /// Tail cells of the token's current incomplete block (0..kpool-1 cells).
    pub tail_cells: Vec<usize>,
    /// Scores of every visible complete block, before top-k (pool order).
    pub scores: Vec<f32>,
}

impl QsaSelection {
    /// Dense attention mask over `n_cells` cache cells: `0.0` for retained
    /// cells, `-inf` elsewhere. Matches the reference's `indexer_sel`.
    pub fn mask(&self, n_cells: usize) -> Vec<f32> {
        let mut mask = vec![f32::NEG_INFINITY; n_cells];
        for &c in &self.cells {
            if c < n_cells {
                mask[c] = 0.0;
            }
        }
        mask
    }
}

/// Persistent raw/pooled indexer cache for one or more sequences.
pub struct QsaCache {
    cfg: QsaConfig,
    cells: Vec<QsaCell>,
    pools: Vec<QsaPool>,
    seqs: BTreeMap<u32, SeqState>,
    /// Number of complete blocks pooled so far; a persistence probe for tests.
    pooled_builds: usize,
}

impl QsaCache {
    pub fn new(cfg: QsaConfig) -> Result<Self> {
        cfg.validate()?;
        Ok(Self {
            cfg,
            cells: Vec::new(),
            pools: Vec::new(),
            seqs: BTreeMap::new(),
            pooled_builds: 0,
        })
    }

    pub fn config(&self) -> &QsaConfig {
        &self.cfg
    }

    pub fn n_cells(&self) -> usize {
        self.cells.len()
    }

    pub fn n_pools(&self) -> usize {
        self.pools.len()
    }

    pub fn pooled_builds(&self) -> usize {
        self.pooled_builds
    }

    pub fn seq_pool_count(&self, seq: u32) -> usize {
        self.seqs.get(&seq).map_or(0, |s| s.pools.len())
    }

    pub fn raw_key(&self, cell: usize) -> Option<&[f32]> {
        self.cells.get(cell).map(|c| c.raw.as_slice())
    }

    pub fn cell_position(&self, cell: usize) -> Option<MRopePosition> {
        self.cells.get(cell).map(|c| c.pos)
    }

    /// Pooled key for a complete block (already RMS-normalised and rotated).
    pub fn pooled_key(&self, pool: usize) -> Option<&[f32]> {
        let p = self.pools.get(pool)?;
        Some(self.cells[p.rep].pooled.as_slice())
    }

    pub fn pool_members(&self, pool: usize) -> Option<&[usize]> {
        self.pools.get(pool).map(|p| p.members.as_slice())
    }

    /// The cell whose row holds the pooled key (the block's last member).
    pub fn pool_rep_cell(&self, pool: usize) -> Option<usize> {
        self.pools.get(pool).map(|p| p.rep)
    }

    pub fn pool_first_position(&self, pool: usize) -> Option<MRopePosition> {
        self.pools.get(pool).map(|p| p.first_pos)
    }

    /// Append one token's raw indexer key. Complete blocks are pooled
    /// immediately; existing blocks are never recomputed.
    pub fn append(
        &mut self,
        seq: u32,
        pos: MRopePosition,
        raw_key: &[f32],
        k_norm: &[f32],
    ) -> Result<QsaToken> {
        if raw_key.len() != self.cfg.head_dim {
            return Err(FerrisResError::Shape(format!(
                "QSA raw key has {} values, expected head_dim {}",
                raw_key.len(),
                self.cfg.head_dim
            )));
        }
        if k_norm.len() != self.cfg.head_dim {
            return Err(FerrisResError::Shape(format!(
                "QSA k_norm has {} values, expected head_dim {}",
                k_norm.len(),
                self.cfg.head_dim
            )));
        }

        let state = self.seqs.entry(seq).or_default();
        let rank = state.cells.len();
        let cell = self.cells.len();
        self.cells.push(QsaCell {
            pos,
            raw: raw_key.to_vec(),
            pooled: vec![0.0; self.cfg.head_dim],
        });
        state.cells.push(cell);

        if (rank + 1) % self.cfg.kpool == 0 {
            let start = rank + 1 - self.cfg.kpool;
            let members: Vec<usize> = state.cells[start..rank + 1].to_vec();
            let first_pos = self.cells[members[0]].pos;
            let rep = *members.last().unwrap();

            let mut pooled = vec![0.0f32; self.cfg.head_dim];
            for &m in &members {
                for (d, v) in pooled.iter_mut().enumerate() {
                    *v += self.cells[m].raw[d];
                }
            }
            let inv = 1.0 / self.cfg.kpool as f32;
            for v in &mut pooled {
                *v *= inv;
            }
            rms_norm_in_place(&mut pooled, k_norm, self.cfg.eps);
            apply_head(&mut pooled, first_pos, &self.cfg.rope)?;
            self.cells[rep].pooled.copy_from_slice(&pooled);

            let pool = self.pools.len();
            self.pools.push(QsaPool {
                members,
                rep,
                first_pos,
            });
            self.seqs
                .get_mut(&seq)
                .expect("sequence exists")
                .pools
                .push(pool);
            self.pooled_builds += 1;
        }

        Ok(QsaToken { seq, cell, rank })
    }

    /// Score visible blocks and expand the top-k selection for one token.
    ///
    /// `q` is `[n_heads, head_dim]`, already projected, RMS-normalised with
    /// `indexer.q_norm` and rotated (see [`prepare_query`]).
    pub fn select(&self, token: QsaToken, q: &[f32]) -> Result<QsaSelection> {
        let expected = self.cfg.n_heads * self.cfg.head_dim;
        if q.len() != expected {
            return Err(FerrisResError::Shape(format!(
                "QSA query has {} values, expected {} ({} heads x {})",
                q.len(),
                expected,
                self.cfg.n_heads,
                self.cfg.head_dim
            )));
        }
        let state = self.seqs.get(&token.seq).ok_or_else(|| {
            FerrisResError::Shape(format!("QSA sequence {} is not in the cache", token.seq))
        })?;
        if token.rank >= state.cells.len() || state.cells[token.rank] != token.cell {
            return Err(FerrisResError::Shape(
                "QSA token handle does not match the cache".into(),
            ));
        }

        // Blocks ending at or before this token: the current incomplete block is
        // never scored and is carried as the tail instead.
        let visible = ((token.rank + 1) / self.cfg.kpool).min(state.pools.len());
        let mut scores = Vec::with_capacity(visible);
        for pi in 0..visible {
            let pool = &self.pools[state.pools[pi]];
            let pooled = &self.cells[pool.rep].pooled;
            let mut score = 0.0f32;
            for h in 0..self.cfg.n_heads {
                let qh = &q[h * self.cfg.head_dim..(h + 1) * self.cfg.head_dim];
                let mut dot = 0.0f32;
                for d in 0..self.cfg.head_dim {
                    dot += qh[d] * pooled[d];
                }
                if dot > 0.0 {
                    score += dot;
                }
            }
            score *= 1.0 / (self.cfg.head_dim as f32).sqrt();
            scores.push(score);
        }

        let n_top = self.cfg.n_top_blocks().min(visible);
        let mut order: Vec<usize> = (0..visible).collect();
        order.sort_by(|&a, &b| {
            scores[b]
                .partial_cmp(&scores[a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.cmp(&b))
        });
        order.truncate(n_top);
        order.sort_unstable();

        let mut cells = Vec::new();
        for &pi in &order {
            cells.extend_from_slice(&self.pools[state.pools[pi]].members);
        }

        let n_tail = (token.rank + 1) % self.cfg.kpool;
        let tail_cells: Vec<usize> = if n_tail == 0 {
            Vec::new()
        } else {
            state.cells[token.rank + 1 - n_tail..=token.rank].to_vec()
        };
        cells.extend_from_slice(&tail_cells);

        Ok(QsaSelection {
            pool_indices: order,
            cells,
            tail_cells,
            scores,
        })
    }
}

/// RMSNorm used by `indexer.k_norm` / `indexer.q_norm`.
pub fn rms_norm_in_place(x: &mut [f32], weight: &[f32], eps: f32) {
    debug_assert_eq!(x.len(), weight.len());
    let mut sum = 0.0f32;
    for &v in x.iter() {
        sum += v * v;
    }
    let inv = 1.0 / (sum / x.len() as f32 + eps).sqrt();
    for (v, &w) in x.iter_mut().zip(weight) {
        *v = *v * inv * w;
    }
}

/// RMS-normalise every indexer query head with `q_norm`, then apply M-RoPE at
/// the token's position. `q` is `[n_heads, head_dim]` (token-major, one token).
pub fn prepare_query(
    q: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    q_norm: &[f32],
    eps: f32,
    pos: MRopePosition,
    rope: &MRopeConfig,
) -> Result<()> {
    if q.len() != n_heads * head_dim {
        return Err(FerrisResError::Shape(format!(
            "QSA query has {} values, expected {}",
            q.len(),
            n_heads * head_dim
        )));
    }
    if q_norm.len() != head_dim {
        return Err(FerrisResError::Shape(format!(
            "QSA q_norm has {} values, expected {}",
            q_norm.len(),
            head_dim
        )));
    }
    for h in 0..n_heads {
        rms_norm_in_place(&mut q[h * head_dim..(h + 1) * head_dim], q_norm, eps);
    }
    apply_rope(q, 1, n_heads, head_dim, &[pos], rope)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_cfg() -> QsaConfig {
        QsaConfig {
            n_heads: 2,
            head_dim: 4,
            kpool: 2,
            top_k: 4,
            eps: 1e-6,
            rope: MRopeConfig {
                n_dims: 4,
                sections: [1, 1, 0, 0],
                freq_base: 10_000.0,
            },
        }
    }

    fn raw_key(t: usize) -> [f32; 4] {
        let mut k = [0.0f32; 4];
        for (d, v) in k.iter_mut().enumerate() {
            *v = (((t * 7 + d * 3) % 9) as i32 - 4) as f32 * 0.15;
        }
        k
    }

    fn raw_query(t: usize) -> Vec<f32> {
        let mut q = vec![0.0f32; 8];
        for h in 0..2 {
            for d in 0..4 {
                let i = h * 4 + d;
                q[i] = (((t * 5 + h * 8 + d * 2) % 11) as i32 - 5) as f32 * 0.11;
            }
        }
        q
    }

    const K_NORM: [f32; 4] = [1.05, 0.95, 1.15, 0.85];
    const Q_NORM: [f32; 4] = [0.8, 1.1, 0.9, 1.2];

    // Python mirror of the C++ path, f32 at every operation.
    const POOLED: [[f32; 4]; 4] = [
        [-0.44771433, -1.62029934, 0.98070747, -0.36243543],
        [1.47882450, 1.34322751, 0.67679524, 0.02686813],
        [1.19175816, -0.82399517, -1.62089765, 0.32974818],
        [0.29241437, -0.42008582, -2.00139380, 0.65598071],
    ];

    const Q0: [[f32; 4]; 2] = [
        [-1.33332729, -1.09999502, -0.29999861, 0.39999816],
        [0.65319532, 1.49690592, -0.97979295, -0.65319526],
    ];
    const Q7: [[f32; 4]; 2] = [
        [-1.07359600, -0.60333103, -0.40170893, 1.57160592],
        [1.25165236, -1.30860913, 0.37891442, -0.09175254],
    ];

    const TOPS: [&[usize]; 8] = [&[], &[0], &[0], &[0, 1], &[0, 1], &[0, 1], &[1, 2], &[0, 2]];
    const CELLS: [&[usize]; 8] = [
        &[0],
        &[0, 1],
        &[0, 1, 2],
        &[0, 1, 2, 3],
        &[0, 1, 2, 3, 4],
        &[0, 1, 2, 3],
        &[2, 3, 4, 5, 6],
        &[0, 1, 4, 5],
    ];
    const SCORES: [&[f32]; 8] = [
        &[],
        &[0.26365459],
        &[1.71041942],
        &[0.19859964, 0.30393720],
        &[1.47702575, 0.89955622],
        &[1.59585726, 0.62704277, 0.0],
        &[0.13733244, 1.96228123, 0.39649993],
        &[1.22974539, 0.17359832, 1.15627813, 0.93581063],
    ];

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

    fn prepared_query(t: usize) -> Vec<f32> {
        let mut q = raw_query(t);
        prepare_query(
            &mut q,
            2,
            4,
            &Q_NORM,
            1e-6,
            MRopePosition::text(t as i64),
            &test_cfg().rope,
        )
        .unwrap();
        q
    }

    #[test]
    fn pooling_and_query_rope_match_reference() {
        let cfg = test_cfg();
        let mut cache = QsaCache::new(cfg.clone()).unwrap();
        for t in 0..8 {
            cache
                .append(0, MRopePosition::text(t as i64), &raw_key(t), &K_NORM)
                .unwrap();
        }
        assert_eq!(cache.n_pools(), 4);
        assert_eq!(cache.pooled_builds(), 4);
        for (pi, want) in POOLED.iter().enumerate() {
            assert_close(cache.pooled_key(pi).unwrap(), want);
        }
        assert_close(&prepared_query(0), &Q0.concat());
        assert_close(&prepared_query(7), &Q7.concat());
    }

    #[test]
    fn topk_tail_and_mask_match_reference() {
        let mut cache = QsaCache::new(test_cfg()).unwrap();
        let mut tokens = Vec::new();
        for t in 0..8 {
            tokens.push(
                cache
                    .append(0, MRopePosition::text(t as i64), &raw_key(t), &K_NORM)
                    .unwrap(),
            );
        }
        for (t, token) in tokens.iter().enumerate() {
            let sel = cache.select(*token, &prepared_query(t)).unwrap();
            assert_eq!(sel.pool_indices, TOPS[t], "top pools token {}", t);
            assert_eq!(sel.cells, CELLS[t], "cells token {}", t);
            assert_close(&sel.scores, SCORES[t]);
        }
        // Tail retention: token 4 has one cell of the next block; token 7 has none.
        assert_eq!(
            cache
                .select(tokens[4], &prepared_query(4))
                .unwrap()
                .tail_cells,
            vec![4]
        );
        assert!(cache
            .select(tokens[7], &prepared_query(7))
            .unwrap()
            .tail_cells
            .is_empty());
        // Dense mask over the eight cached cells for the last token.
        let mask = cache.select(tokens[7], &prepared_query(7)).unwrap().mask(8);
        assert_eq!(
            mask,
            vec![
                0.0,
                0.0,
                f32::NEG_INFINITY,
                f32::NEG_INFINITY,
                0.0,
                0.0,
                f32::NEG_INFINITY,
                f32::NEG_INFINITY
            ]
        );
    }

    #[test]
    fn pools_persist_and_are_not_recomputed() {
        let mut cache = QsaCache::new(test_cfg()).unwrap();
        for t in 0..4 {
            cache
                .append(0, MRopePosition::text(t as i64), &raw_key(t), &K_NORM)
                .unwrap();
        }
        assert_eq!(cache.pooled_builds(), 2);
        let first: Vec<Vec<f32>> = (0..2)
            .map(|pi| cache.pooled_key(pi).unwrap().to_vec())
            .collect();
        for t in 4..8 {
            cache
                .append(0, MRopePosition::text(t as i64), &raw_key(t), &K_NORM)
                .unwrap();
        }
        assert_eq!(cache.pooled_builds(), 4);
        for (pi, want) in first.iter().enumerate() {
            assert_eq!(cache.pooled_key(pi).unwrap(), &want[..]);
        }
    }

    #[test]
    fn prefill_and_one_step_selections_agree() {
        // One-step cache: append and select after each token.
        let mut stepped = QsaCache::new(test_cfg()).unwrap();
        let mut step_results = Vec::new();
        for t in 0..8 {
            let token = stepped
                .append(0, MRopePosition::text(t as i64), &raw_key(t), &K_NORM)
                .unwrap();
            step_results.push(stepped.select(token, &prepared_query(t)).unwrap());
        }

        // Prefill cache: append everything first, then select by the stored handles.
        let mut prefilled = QsaCache::new(test_cfg()).unwrap();
        let mut handles = Vec::new();
        for t in 0..8 {
            handles.push(
                prefilled
                    .append(0, MRopePosition::text(t as i64), &raw_key(t), &K_NORM)
                    .unwrap(),
            );
        }
        for (t, token) in handles.iter().enumerate() {
            let sel = prefilled.select(*token, &prepared_query(t)).unwrap();
            assert_eq!(sel, step_results[t], "token {}", t);
        }
    }

    #[test]
    fn sequences_are_isolated() {
        let mut cache = QsaCache::new(test_cfg()).unwrap();
        let mut a = Vec::new();
        let mut b = Vec::new();
        for t in 0..3 {
            a.push(
                cache
                    .append(10, MRopePosition::text(t as i64), &raw_key(t), &K_NORM)
                    .unwrap(),
            );
            b.push(
                cache
                    .append(
                        20,
                        MRopePosition::text(100 + t as i64),
                        &raw_key(t + 3),
                        &K_NORM,
                    )
                    .unwrap(),
            );
        }
        assert_eq!(cache.seq_pool_count(10), 1);
        assert_eq!(cache.seq_pool_count(20), 1);
        let sel_a = cache.select(a[0], &prepared_query(0)).unwrap();
        let a_cells: std::collections::HashSet<usize> = a.iter().map(|t| t.cell).collect();
        assert!(sel_a.cells.iter().all(|c| a_cells.contains(c)));
        let sel_b = cache.select(b[2], &prepared_query(2)).unwrap();
        let b_cells: std::collections::HashSet<usize> = b.iter().map(|t| t.cell).collect();
        assert!(sel_b.cells.iter().all(|c| b_cells.contains(c)));
    }

    #[test]
    fn qwen4exp_shape_is_consistent() {
        let cfg = QsaConfig::qwen4exp();
        cfg.validate().unwrap();
        assert_eq!(cfg.n_heads, 4);
        assert_eq!(cfg.head_dim, 128);
        assert_eq!(cfg.kpool, 4);
        assert_eq!(cfg.n_top_blocks(), 512);
        assert_eq!(cfg.rope.n_dims, 64);
    }

    #[test]
    fn rejects_bad_shapes() {
        let mut cache = QsaCache::new(test_cfg()).unwrap();
        assert!(cache
            .append(0, MRopePosition::text(0), &[0.0; 3], &K_NORM)
            .is_err());
        let token = cache
            .append(0, MRopePosition::text(0), &raw_key(0), &K_NORM)
            .unwrap();
        assert!(cache.select(token, &[0.0; 7]).is_err());

        let mut cfg = test_cfg();
        cfg.kpool = 1;
        assert!(cfg.validate().is_err());
        cfg = test_cfg();
        cfg.top_k = 5;
        assert!(cfg.validate().is_err());
    }
}
