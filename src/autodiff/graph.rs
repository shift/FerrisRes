use crate::compute::GpuBuffer;
use crate::error::Result;
use std::collections::HashMap;
use std::sync::Arc;
use wgpu::{Device, Queue};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NodeId(pub usize);

#[derive(Debug, Clone)]
pub enum NodeKind {
    MatMul {
        m: u32,
        k: u32,
        n: u32,
    },
    Add {
        numel: u32,
    },
    Scale {
        scale: f32,
        numel: u32,
    },
    RmsNorm {
        hidden_dim: u32,
        eps: f32,
    },
    Softmax {
        rows: u32,
        cols: u32,
    },
    ReLU {
        numel: u32,
    },
    Linear {
        in_features: u32,
        out_features: u32,
        has_bias: bool,
    },
    Embedding {
        vocab_size: u32,
        hidden_dim: u32,
    },
    Loss {
        batch_size: u32,
        vocab_size: u32,
        /// Multiplier applied to the gradient the loss backward produces. The
        /// main loss uses 1.0 (bit-identical to a pre-scale path); the MTP
        /// auxiliary loss passes its `loss_weight`.
        scale: f32,
    },
    /// `out = [a; b]` row-wise, laid out `[rows, 2 * half]`. The MTP head
    /// feeds `[h_t, emb(t+1)]` through this; the backward accumulates the
    /// output gradient back into both inputs.
    Concat {
        rows: u32,
        half: u32,
    },
    /// Block Summary cross-attention: compresses block of tokens into summary.
    /// Forward: Q=queries×W_q, K=tokens×W_k, V=tokens×W_v, attn=softmax(QK^T/√d)V, out=attn×W_o.
    /// Backward: propagates gradients to queries, W_q, W_k, W_v, W_o, and bridge_weight.
    BlockSummaryCrossAttn {
        num_queries: u32,
        hidden_dim: u32,
        block_size: u32,
    },
    /// Per-row RMSNorm without a learned weight, over `rows` contiguous vectors
    /// of width `dim`. The weighted form is this op followed by
    /// `MulBroadcast`, so the weight gets a gradient of its own.
    RmsNormNoScale {
        rows: u32,
        dim: u32,
        eps: f32,
    },
    /// `out[r, c] = a[r, c] * weight[c]`, with `weight` of length `cols`.
    /// Used for the learned RMSNorm scale and nothing else.
    MulBroadcast {
        rows: u32,
        cols: u32,
    },
    /// SwiGLU activation: `out = silu(gate) * up`.
    SiluMul {
        numel: u32,
    },
    /// Rotary position embedding, half-split layout:
    /// pairs `(d, d + head_dim/2)` rotate by `pos * theta^(-2d/head_dim)`.
    Rope {
        seq: u32,
        heads: u32,
        head_dim: u32,
        theta: f32,
        offset: u32,
    },
    /// RiRoPE rotation: per-token reindexed positions instead of the absolute
    /// token index. `pos_mode` 0 = query `(t/B)*S + t%B`, 1 = key `t%B`.
    RopeReindexed {
        seq: u32,
        heads: u32,
        head_dim: u32,
        theta: f32,
        block_size: u32,
        anchor_stride: u32,
        pos_mode: u32,
    },
    /// Expand grouped-query KV (`num_kv_heads < num_heads`) by repeating each
    /// KV head for its query group. Backward sums over the group.
    GqaExpand {
        seq: u32,
        heads: u32,
        kv_heads: u32,
        head_dim: u32,
    },
    /// Causal multi-head attention over K/V.
    ///
    /// The causal mask is folded into the softmax as an additive bias, so
    /// masked positions get probability zero and their gradient is zero by
    /// construction. Scaling is a parameter because the reference model uses
    /// `scale = 1` (its per-head Q/K RMSNorm fixes the score scale).
    ///
    /// `kv_heads` is the number of KV heads in the K/V input. When it is less
    /// than `heads`, K/V are in direct GQA layout `[seq, kv_heads, head_dim]`
    /// and head `h` reads KV head `h / (heads / kv_heads)`; otherwise K/V are
    /// pre-expanded to `[seq, heads, head_dim]`.
    Attention {
        seq: u32,
        heads: u32,
        kv_heads: u32,
        head_dim: u32,
        scale: f32,
        /// 0 = plain causal; >0 = block-local (RiRoPE): query `t` only sees
        /// keys in its own block of `block_size` tokens.
        block_size: u32,
    },
    /// Embedding lookup with the table as an input, so the scatter-add
    /// backward accumulates into the table's gradient.
    EmbeddingGather {
        vocab: u32,
        hidden: u32,
    },
    /// `out = x * scalar`, with `scalar` a one-element input. Backward gives
    /// the scalar `sum(dout * x)`; the reference model's `layer_scalar` is a
    /// trainable parameter, not a constant.
    LayerScale {
        numel: u32,
    },
    /// `out[r, c] = in[indices[r], c]`. Forward selects a row subset (the
    /// tokens routed to one MoE expert); backward scatters the gradient back
    /// with `+=`, so the selected rows receive exactly their own gradient.
    RowGather {
        rows: u32,
        cols: u32,
        indices: Vec<u32>,
    },
    /// `out[indices[r], c] = a[r, c] * scale[r]`, with every other output row
    /// zero. `a` is one expert's output `[rows, cols]` and `scale` is the
    /// router probability for those rows. Backward returns `d_a` (scaled) and
    /// `d_scale` (the dot of the expert output with the scattered gradient),
    /// which is the path that trains the router.
    RowScatterScale {
        rows: u32,
        cols: u32,
        indices: Vec<u32>,
    },
    /// Top-1 router for one MoE layer. Forward writes the selected softmax
    /// probability per token. Backward maps `d_gate` into the router logits
    /// with `ds * p_s * (onehot(s) - p)`; `probs` is the full softmax row the
    /// forward pass used, so the gradient is over the same probabilities.
    /// Host-side variant, kept for the parity tests and the
    /// `FERRISRES_HOST_ROUTING=1` fallback.
    RouterTop1 {
        rows: u32,
        experts: u32,
        selected: Vec<u32>,
        probs: Vec<f32>,
        /// Per-site coefficient of the MoE load-balance auxiliary loss. Zero
        /// keeps the historical router gradient bit-identical.
        balance_weight: f32,
        /// Routed token fraction per expert for that auxiliary loss.
        balance_fractions: Vec<f32>,
    },
    /// GPU top-1 router: the selection and probabilities never leave the
    /// device. Inputs are `[logits, probs, selected]`; `gate` is the output
    /// probability of the selected expert.
    RouterTop1Gpu {
        rows: u32,
        experts: u32,
    },
    /// Per-expert gate mask from a GPU routing result: `mask[t] = gate[t]` if
    /// `selected[t] == expert`, else zero. Inputs are `[gate, selected]`.
    RouterMask {
        rows: u32,
        expert: u32,
    },
    /// `logits = h @ embed^T` with `embed` stored `[vocab, hidden]`. The
    /// embedding parameter is the same node the token gather uses, so its
    /// gradient accumulates from both uses when the head is tied.
    TiedHead {
        m: u32,
        k: u32,
        n: u32,
    },

    Parameter {
        name: String,
        numel: usize,
    },
    Input {
        name: String,
        numel: usize,
    },
}

pub struct TapeEntry {
    op: NodeKind,
    inputs: Vec<NodeId>,
    output_id: NodeId,
}

impl TapeEntry {
    pub fn output_id(&self) -> NodeId {
        self.output_id
    }

    pub fn op(&self) -> &NodeKind {
        &self.op
    }

    pub fn inputs(&self) -> &[NodeId] {
        &self.inputs
    }
}

pub struct Node {
    pub id: NodeId,
    pub kind: NodeKind,
    pub buf: GpuBuffer,
    pub grad: GpuBuffer,
    pub is_leaf: bool,
    pub requires_grad: bool,
}

impl Node {
    pub fn id(&self) -> NodeId {
        self.id
    }

    pub fn buf(&self) -> &GpuBuffer {
        &self.buf
    }

    pub fn grad(&self) -> &GpuBuffer {
        &self.grad
    }
}

pub struct ComputationGraph {
    nodes: HashMap<NodeId, Node>,
    tape: Vec<TapeEntry>,
    next_id: usize,
    device: Arc<Device>,
    queue: Arc<Queue>,
    /// Packed ternary views of parameter tensors, keyed by the parameter node
    /// the forward matmul recorded as its weight input. The backward pass
    /// reads this to compute dA from the packed words instead of the f32
    /// forward copy. The buffers are clones of the trainer's allocations, so a
    /// refresh writes through to the same memory.
    packed_weights: HashMap<NodeId, PackedWeight>,
    /// Lazily sized device zero buffer reused by `zero_all_grads`, so clearing
    /// gradients does not upload a host zero buffer per node.
    zero_source: Option<GpuBuffer>,
    /// Per-row loss statistics for one recorded loss node. The forward pass
    /// computes `[row_max, 1/sum(exp)]` while it has the logits in hand; the
    /// backward pass reads them here instead of scanning the logit block again.
    /// Keyed by loss node so the main and MTP losses can each cache their own.
    loss_stats: HashMap<NodeId, GpuBuffer>,
    /// Forward logsumexp for one recorded Attention node, present only when
    /// the tiled forward kernel ran. The backward pass reads it here to skip
    /// recomputing the row max/denominator.
    attention_lse: HashMap<NodeId, GpuBuffer>,
}

/// A parameter's packed ternary weights and scales, for the backward dA path.
#[derive(Clone)]
pub struct PackedWeight {
    pub packed: GpuBuffer,
    pub scales: GpuBuffer,
    /// Stored tensor shape, which is `[in, out]` for every training linear.
    pub rows: u32,
    pub cols: u32,
    pub group_size: u32,
}

impl ComputationGraph {
    pub fn new(device: Arc<Device>, queue: Arc<Queue>) -> Self {
        tracing::info!(
            event = "creating_computationgraph",
            "Creating ComputationGraph"
        );
        Self {
            nodes: HashMap::new(),
            tape: Vec::new(),
            next_id: 0,
            device,
            queue,
            packed_weights: HashMap::new(),
            zero_source: None,
            loss_stats: HashMap::new(),
            attention_lse: HashMap::new(),
        }
    }

    fn alloc_id(&mut self) -> NodeId {
        let id = NodeId(self.next_id);
        self.next_id += 1;
        id
    }

    pub fn add_parameter(&mut self, name: &str, buf: GpuBuffer) -> Result<NodeId> {
        let numel = buf.size() / std::mem::size_of::<f32>();
        let id = self.alloc_id();
        let grad = GpuBuffer::new(
            &self.device,
            buf.size(),
            Some(&format!("grad_param_{}", name)),
        )?;

        let kind = NodeKind::Parameter {
            name: name.to_string(),
            numel,
        };

        tracing::debug!(
            event = "graph_added_parameter_id_numel",
            "Graph: added parameter '{}' id={:?} numel={}",
            name,
            id,
            numel
        );

        self.nodes.insert(
            id,
            Node {
                id,
                kind,
                buf,
                grad,
                is_leaf: true,
                requires_grad: true,
            },
        );

        Ok(id)
    }

    pub fn add_input(&mut self, name: &str, buf: GpuBuffer) -> Result<NodeId> {
        let numel = buf.size() / std::mem::size_of::<f32>();
        let id = self.alloc_id();
        let grad = GpuBuffer::new(
            &self.device,
            buf.size(),
            Some(&format!("grad_input_{}", name)),
        )?;

        let kind = NodeKind::Input {
            name: name.to_string(),
            numel,
        };

        tracing::debug!(
            event = "graph_added_input_id_numel",
            "Graph: added input '{}' id={:?} numel={}",
            name,
            id,
            numel
        );

        self.nodes.insert(
            id,
            Node {
                id,
                kind,
                buf,
                grad,
                is_leaf: true,
                requires_grad: false,
            },
        );

        Ok(id)
    }

    /// Register the packed view of a parameter so the backward MatMul arm can
    /// use it for dA. Registering twice replaces the entry, which is what a
    /// re-built model does.
    pub fn register_packed_weight(&mut self, param: NodeId, weight: PackedWeight) {
        self.packed_weights.insert(param, weight);
    }

    pub fn packed_weight(&self, param: NodeId) -> Option<&PackedWeight> {
        self.packed_weights.get(&param)
    }

    pub fn record_matmul(
        &mut self,
        a_id: NodeId,
        b_id: NodeId,
        output_buf: GpuBuffer,
        m: u32,
        k: u32,
        n: u32,
    ) -> Result<NodeId> {
        let id = self.alloc_id();
        let grad = GpuBuffer::new(&self.device, output_buf.size(), Some("grad_uninit"))?;

        let op = NodeKind::MatMul { m, k, n };
        tracing::debug!(
            event = "graph_record_matmul_id_m_k",
            "Graph: record matmul id={:?} M={} K={} N={}",
            id,
            m,
            k,
            n
        );

        self.nodes.insert(
            id,
            Node {
                id,
                kind: op.clone(),
                buf: output_buf,
                grad,
                is_leaf: false,
                requires_grad: true,
            },
        );

        self.tape.push(TapeEntry {
            op,
            inputs: vec![a_id, b_id],
            output_id: id,
        });

        Ok(id)
    }

    pub fn record_add(
        &mut self,
        a_id: NodeId,
        b_id: NodeId,
        output_buf: GpuBuffer,
        numel: u32,
    ) -> Result<NodeId> {
        let id = self.alloc_id();
        let grad = GpuBuffer::new(&self.device, output_buf.size(), Some("grad_uninit"))?;

        let op = NodeKind::Add { numel };
        tracing::debug!(
            event = "graph_record_add_id_numel",
            "Graph: record add id={:?} numel={}",
            id,
            numel
        );

        self.nodes.insert(
            id,
            Node {
                id,
                kind: op.clone(),
                buf: output_buf,
                grad,
                is_leaf: false,
                requires_grad: true,
            },
        );

        self.tape.push(TapeEntry {
            op,
            inputs: vec![a_id, b_id],
            output_id: id,
        });

        Ok(id)
    }

    pub fn record_scale(
        &mut self,
        input_id: NodeId,
        output_buf: GpuBuffer,
        scale: f32,
        numel: u32,
    ) -> Result<NodeId> {
        let id = self.alloc_id();
        let grad = GpuBuffer::new(&self.device, output_buf.size(), Some("grad_uninit"))?;

        let op = NodeKind::Scale { scale, numel };
        tracing::debug!(
            event = "graph_record_scale_id_scale_numel",
            "Graph: record scale id={:?} scale={} numel={}",
            id,
            scale,
            numel
        );

        self.nodes.insert(
            id,
            Node {
                id,
                kind: op.clone(),
                buf: output_buf,
                grad,
                is_leaf: false,
                requires_grad: true,
            },
        );

        self.tape.push(TapeEntry {
            op,
            inputs: vec![input_id],
            output_id: id,
        });

        Ok(id)
    }

    pub fn record_relu(
        &mut self,
        input_id: NodeId,
        output_buf: GpuBuffer,
        numel: u32,
    ) -> Result<NodeId> {
        let id = self.alloc_id();
        let grad = GpuBuffer::new(&self.device, output_buf.size(), Some("grad_uninit"))?;

        let op = NodeKind::ReLU { numel };
        tracing::debug!(
            event = "graph_record_relu_id_numel",
            "Graph: record relu id={:?} numel={}",
            id,
            numel
        );

        self.nodes.insert(
            id,
            Node {
                id,
                kind: op.clone(),
                buf: output_buf,
                grad,
                is_leaf: false,
                requires_grad: true,
            },
        );

        self.tape.push(TapeEntry {
            op,
            inputs: vec![input_id],
            output_id: id,
        });

        Ok(id)
    }

    pub fn record_rmsnorm(
        &mut self,
        input_id: NodeId,
        output_buf: GpuBuffer,
        hidden_dim: u32,
        eps: f32,
    ) -> Result<NodeId> {
        let id = self.alloc_id();
        let grad = GpuBuffer::new(&self.device, output_buf.size(), Some("grad_uninit"))?;

        let op = NodeKind::RmsNorm { hidden_dim, eps };
        tracing::debug!(
            event = "graph_record_rmsnorm_id_hidden_dim",
            "Graph: record rmsnorm id={:?} hidden_dim={} eps={}",
            id,
            hidden_dim,
            eps
        );

        self.nodes.insert(
            id,
            Node {
                id,
                kind: op.clone(),
                buf: output_buf,
                grad,
                is_leaf: false,
                requires_grad: true,
            },
        );

        self.tape.push(TapeEntry {
            op,
            inputs: vec![input_id],
            output_id: id,
        });

        Ok(id)
    }

    pub fn record_softmax(
        &mut self,
        input_id: NodeId,
        output_buf: GpuBuffer,
        rows: u32,
        cols: u32,
    ) -> Result<NodeId> {
        let id = self.alloc_id();
        let grad = GpuBuffer::new(&self.device, output_buf.size(), Some("grad_uninit"))?;

        let op = NodeKind::Softmax { rows, cols };
        tracing::debug!(
            event = "graph_record_softmax_id_rows_cols",
            "Graph: record softmax id={:?} rows={} cols={}",
            id,
            rows,
            cols
        );

        self.nodes.insert(
            id,
            Node {
                id,
                kind: op.clone(),
                buf: output_buf,
                grad,
                is_leaf: false,
                requires_grad: true,
            },
        );

        self.tape.push(TapeEntry {
            op,
            inputs: vec![input_id],
            output_id: id,
        });

        Ok(id)
    }

    pub fn record_linear(
        &mut self,
        input_id: NodeId,
        weight_id: NodeId,
        bias_id: Option<NodeId>,
        output_buf: GpuBuffer,
        in_features: u32,
        out_features: u32,
    ) -> Result<NodeId> {
        let id = self.alloc_id();
        let grad = GpuBuffer::new(&self.device, output_buf.size(), Some("grad_uninit"))?;

        let mut inputs = vec![input_id, weight_id];
        if let Some(bid) = bias_id {
            inputs.push(bid);
        }

        let has_bias = bias_id.is_some();
        let op = NodeKind::Linear {
            in_features,
            out_features,
            has_bias,
        };
        tracing::debug!(
            event = "graph_record_linear_id_in_out",
            "Graph: record linear id={:?} in={} out={} has_bias={}",
            id,
            in_features,
            out_features,
            has_bias
        );

        self.nodes.insert(
            id,
            Node {
                id,
                kind: op.clone(),
                buf: output_buf,
                grad,
                is_leaf: false,
                requires_grad: true,
            },
        );

        self.tape.push(TapeEntry {
            op,
            inputs,
            output_id: id,
        });

        Ok(id)
    }

    pub fn record_embedding(
        &mut self,
        token_ids_id: NodeId,
        output_buf: GpuBuffer,
        vocab_size: u32,
        hidden_dim: u32,
    ) -> Result<NodeId> {
        let id = self.alloc_id();
        let grad = GpuBuffer::new(&self.device, output_buf.size(), Some("grad_uninit"))?;

        let op = NodeKind::Embedding {
            vocab_size,
            hidden_dim,
        };
        tracing::debug!(
            event = "graph_record_embedding_id_vocab_dim",
            "Graph: record embedding id={:?} vocab={} dim={}",
            id,
            vocab_size,
            hidden_dim
        );

        self.nodes.insert(
            id,
            Node {
                id,
                kind: op.clone(),
                buf: output_buf,
                grad,
                is_leaf: false,
                requires_grad: true,
            },
        );

        self.tape.push(TapeEntry {
            op,
            inputs: vec![token_ids_id],
            output_id: id,
        });

        Ok(id)
    }

    pub fn record_loss(
        &mut self,
        logits_id: NodeId,
        targets_id: NodeId,
        output_buf: GpuBuffer,
        batch_size: u32,
        vocab_size: u32,
    ) -> Result<NodeId> {
        self.record_loss_weighted(
            logits_id, targets_id, output_buf, batch_size, vocab_size, 1.0,
        )
    }

    /// Like [`Self::record_loss`], but scales the gradient the loss backward
    /// produces by `scale`. The MTP auxiliary loss passes its `loss_weight`
    /// here; the main loss passes 1.0 and is bit-identical to before.
    #[allow(clippy::too_many_arguments)]
    pub fn record_loss_weighted(
        &mut self,
        logits_id: NodeId,
        targets_id: NodeId,
        output_buf: GpuBuffer,
        batch_size: u32,
        vocab_size: u32,
        scale: f32,
    ) -> Result<NodeId> {
        let id = self.alloc_id();
        let grad = GpuBuffer::new(&self.device, output_buf.size(), Some("grad_uninit"))?;

        let op = NodeKind::Loss {
            batch_size,
            vocab_size,
            scale,
        };
        tracing::debug!(
            event = "graph_record_loss_id_batch_vocab",
            "Graph: record loss id={:?} batch={} vocab={}",
            id,
            batch_size,
            vocab_size
        );

        self.nodes.insert(
            id,
            Node {
                id,
                kind: op.clone(),
                buf: output_buf,
                grad,
                is_leaf: false,
                requires_grad: true,
            },
        );

        self.tape.push(TapeEntry {
            op,
            inputs: vec![logits_id, targets_id],
            output_id: id,
        });

        Ok(id)
    }

    /// Attach the per-row loss statistics the forward pass computed to the loss
    /// node it belongs to. The backward pass reads them instead of recomputing
    /// `max` and `sum(exp)` over the whole `[batch, vocab]` block.
    pub fn record_loss_stats(&mut self, loss_id: NodeId, stats: GpuBuffer) {
        self.loss_stats.insert(loss_id, stats);
    }

    /// Statistics recorded for this loss node, if the forward pass produced
    /// them and the activations have not been dropped since.
    pub fn loss_stats(&self, loss_id: NodeId) -> Option<&GpuBuffer> {
        self.loss_stats.get(&loss_id)
    }

    /// Record a Block Summary cross-attention operation.
    ///
    /// Takes block tokens and summary queries as input, produces
    /// compressed summary as output. During backward, computes gradients
    /// for queries, key/value projections, and bridge weight.
    ///
    /// Inputs: [0] = block_tokens [block_size × hidden_dim],
    ///         [1] = summary_queries [num_queries × hidden_dim]
    /// Output: summary [num_queries × hidden_dim]
    pub fn record_block_summary(
        &mut self,
        block_tokens_id: NodeId,
        queries_id: NodeId,
        num_queries: u32,
        hidden_dim: u32,
        block_size: u32,
    ) -> Result<NodeId> {
        let numel = num_queries as usize * hidden_dim as usize;
        let buf = GpuBuffer::zeros(
            &self.device,
            &self.queue,
            numel * std::mem::size_of::<f32>(),
            Some("block_summary_output"),
        )?;

        let id = NodeId(self.next_id);
        self.next_id += 1;

        let kind = NodeKind::BlockSummaryCrossAttn {
            num_queries,
            hidden_dim,
            block_size,
        };
        self.nodes.insert(
            id,
            Node {
                id,
                kind,
                buf,
                grad: GpuBuffer::zeros(&self.device, &self.queue, 0, Some("empty_grad"))?,
                is_leaf: false,
                requires_grad: false,
            },
        );

        self.tape.push(TapeEntry {
            op: NodeKind::BlockSummaryCrossAttn {
                num_queries,
                hidden_dim,
                block_size,
            },
            inputs: vec![block_tokens_id, queries_id],
            output_id: id,
        });

        Ok(id)
    }

    /// Shared recorder for ops whose gradient buffers are all shaped like the
    /// output. Input gradients live on the input nodes already.
    fn record_op(
        &mut self,
        op: NodeKind,
        inputs: Vec<NodeId>,
        output_buf: GpuBuffer,
    ) -> Result<NodeId> {
        let id = self.alloc_id();
        // Gradients are cleared on the device by `zero_all_grads` at the start
        // of every backward pass. Allocating them zeroed here wrote a fresh
        // host zero buffer for every activation of every step; at seq 4096 that
        // is gigabytes of PCIe traffic per forward. Leave them uninitialised.
        let grad = GpuBuffer::new(&self.device, output_buf.size(), Some("grad_op"))?;
        self.nodes.insert(
            id,
            Node {
                id,
                kind: op.clone(),
                buf: output_buf,
                grad,
                is_leaf: false,
                requires_grad: true,
            },
        );
        self.tape.push(TapeEntry {
            op,
            inputs,
            output_id: id,
        });
        Ok(id)
    }

    pub fn record_rmsnorm_no_scale(
        &mut self,
        input_id: NodeId,
        output_buf: GpuBuffer,
        rows: u32,
        dim: u32,
        eps: f32,
    ) -> Result<NodeId> {
        self.record_op(
            NodeKind::RmsNormNoScale { rows, dim, eps },
            vec![input_id],
            output_buf,
        )
    }

    pub fn record_mul_broadcast(
        &mut self,
        input_id: NodeId,
        weight_id: NodeId,
        output_buf: GpuBuffer,
        rows: u32,
        cols: u32,
    ) -> Result<NodeId> {
        self.record_op(
            NodeKind::MulBroadcast { rows, cols },
            vec![input_id, weight_id],
            output_buf,
        )
    }

    /// Record `out = [a; b]` row-wise (`[rows, 2 * half]`). The backward arm
    /// splits the output gradient back into `a` and `b`.
    pub fn record_concat(
        &mut self,
        a_id: NodeId,
        b_id: NodeId,
        output_buf: GpuBuffer,
        rows: u32,
        half: u32,
    ) -> Result<NodeId> {
        self.record_op(
            NodeKind::Concat { rows, half },
            vec![a_id, b_id],
            output_buf,
        )
    }

    pub fn record_silu_mul(
        &mut self,
        gate_id: NodeId,
        up_id: NodeId,
        output_buf: GpuBuffer,
        numel: u32,
    ) -> Result<NodeId> {
        self.record_op(
            NodeKind::SiluMul { numel },
            vec![gate_id, up_id],
            output_buf,
        )
    }

    pub fn record_rope(
        &mut self,
        input_id: NodeId,
        output_buf: GpuBuffer,
        seq: u32,
        heads: u32,
        head_dim: u32,
        theta: f32,
        offset: u32,
    ) -> Result<NodeId> {
        self.record_op(
            NodeKind::Rope {
                seq,
                heads,
                head_dim,
                theta,
                offset,
            },
            vec![input_id],
            output_buf,
        )
    }

    /// Record a RiRoPE rotation node (reindexed per-token positions).
    #[allow(clippy::too_many_arguments)]
    pub fn record_rope_reindexed(
        &mut self,
        input_id: NodeId,
        output_buf: GpuBuffer,
        seq: u32,
        heads: u32,
        head_dim: u32,
        theta: f32,
        block_size: u32,
        anchor_stride: u32,
        pos_mode: u32,
    ) -> Result<NodeId> {
        self.record_op(
            NodeKind::RopeReindexed {
                seq,
                heads,
                head_dim,
                theta,
                block_size,
                anchor_stride,
                pos_mode,
            },
            vec![input_id],
            output_buf,
        )
    }

    pub fn record_gqa_expand(
        &mut self,
        input_id: NodeId,
        output_buf: GpuBuffer,
        seq: u32,
        heads: u32,
        kv_heads: u32,
        head_dim: u32,
    ) -> Result<NodeId> {
        self.record_op(
            NodeKind::GqaExpand {
                seq,
                heads,
                kv_heads,
                head_dim,
            },
            vec![input_id],
            output_buf,
        )
    }

    pub fn record_attention(
        &mut self,
        q_id: NodeId,
        k_id: NodeId,
        v_id: NodeId,
        output_buf: GpuBuffer,
        seq: u32,
        heads: u32,
        head_dim: u32,
        scale: f32,
    ) -> Result<NodeId> {
        self.record_attention_block(q_id, k_id, v_id, output_buf, seq, heads, head_dim, scale, 0)
    }

    /// Record attention with an optional block-local mask (`block_size > 0`,
    /// RiRoPE). `block_size == 0` is plain causal attention.
    #[allow(clippy::too_many_arguments)]
    pub fn record_attention_block(
        &mut self,
        q_id: NodeId,
        k_id: NodeId,
        v_id: NodeId,
        output_buf: GpuBuffer,
        seq: u32,
        heads: u32,
        head_dim: u32,
        scale: f32,
        block_size: u32,
    ) -> Result<NodeId> {
        self.record_attention_block_kv(
            q_id, k_id, v_id, output_buf, seq, heads, heads, head_dim, scale, block_size,
        )
    }

    /// Record attention with K/V in direct GQA layout `[seq, kv_heads,
    /// head_dim]`. Backward writes expanded dK/dV scratch and reduces it to
    /// `kv_heads` before accumulating into the K/V gradient buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn record_attention_block_kv(
        &mut self,
        q_id: NodeId,
        k_id: NodeId,
        v_id: NodeId,
        output_buf: GpuBuffer,
        seq: u32,
        heads: u32,
        kv_heads: u32,
        head_dim: u32,
        scale: f32,
        block_size: u32,
    ) -> Result<NodeId> {
        self.record_op(
            NodeKind::Attention {
                seq,
                heads,
                kv_heads,
                head_dim,
                scale,
                block_size,
            },
            vec![q_id, k_id, v_id],
            output_buf,
        )
    }

    /// Attach the forward `lse` buffer to an already-recorded Attention node.
    pub fn set_attention_lse(&mut self, node_id: NodeId, lse: GpuBuffer) {
        self.attention_lse.insert(node_id, lse);
    }

    /// Forward `lse` for an Attention node, if the tiled forward ran.
    pub fn attention_lse(&self, node_id: NodeId) -> Option<&GpuBuffer> {
        self.attention_lse.get(&node_id)
    }

    pub fn record_embedding_gather(
        &mut self,
        token_ids_id: NodeId,
        weight_id: NodeId,
        output_buf: GpuBuffer,
        vocab: u32,
        hidden: u32,
    ) -> Result<NodeId> {
        self.record_op(
            NodeKind::EmbeddingGather { vocab, hidden },
            vec![token_ids_id, weight_id],
            output_buf,
        )
    }

    pub fn record_layer_scale(
        &mut self,
        input_id: NodeId,
        scalar_id: NodeId,
        output_buf: GpuBuffer,
        numel: u32,
    ) -> Result<NodeId> {
        self.record_op(
            NodeKind::LayerScale { numel },
            vec![input_id, scalar_id],
            output_buf,
        )
    }

    pub fn record_row_gather(
        &mut self,
        input_id: NodeId,
        output_buf: GpuBuffer,
        rows: u32,
        cols: u32,
        indices: Vec<u32>,
    ) -> Result<NodeId> {
        self.record_op(
            NodeKind::RowGather {
                rows,
                cols,
                indices,
            },
            vec![input_id],
            output_buf,
        )
    }

    pub fn record_row_scatter_scale(
        &mut self,
        values_id: NodeId,
        scale_id: NodeId,
        output_buf: GpuBuffer,
        rows: u32,
        cols: u32,
        indices: Vec<u32>,
    ) -> Result<NodeId> {
        self.record_op(
            NodeKind::RowScatterScale {
                rows,
                cols,
                indices,
            },
            vec![values_id, scale_id],
            output_buf,
        )
    }

    pub fn record_router_top1(
        &mut self,
        logits_id: NodeId,
        output_buf: GpuBuffer,
        rows: u32,
        experts: u32,
        selected: Vec<u32>,
        probs: Vec<f32>,
        balance_weight: f32,
        balance_fractions: Vec<f32>,
    ) -> Result<NodeId> {
        self.record_op(
            NodeKind::RouterTop1 {
                rows,
                experts,
                selected,
                probs,
                balance_weight,
                balance_fractions,
            },
            vec![logits_id],
            output_buf,
        )
    }

    pub fn record_router_top1_gpu(
        &mut self,
        logits_id: NodeId,
        probs_id: NodeId,
        selected_id: NodeId,
        output_buf: GpuBuffer,
        rows: u32,
        experts: u32,
    ) -> Result<NodeId> {
        self.record_op(
            NodeKind::RouterTop1Gpu { rows, experts },
            vec![logits_id, probs_id, selected_id],
            output_buf,
        )
    }

    pub fn record_router_mask(
        &mut self,
        gate_id: NodeId,
        selected_id: NodeId,
        output_buf: GpuBuffer,
        rows: u32,
        expert: u32,
    ) -> Result<NodeId> {
        self.record_op(
            NodeKind::RouterMask { rows, expert },
            vec![gate_id, selected_id],
            output_buf,
        )
    }

    pub fn record_tied_head(
        &mut self,
        hidden_id: NodeId,
        embed_id: NodeId,
        output_buf: GpuBuffer,
        m: u32,
        k: u32,
        n: u32,
    ) -> Result<NodeId> {
        self.record_op(
            NodeKind::TiedHead { m, k, n },
            vec![hidden_id, embed_id],
            output_buf,
        )
    }

    pub fn tape(&self) -> &[TapeEntry] {
        &self.tape
    }

    pub fn get_node(&self, id: NodeId) -> Option<&Node> {
        self.nodes.get(&id)
    }

    pub fn get_node_mut(&mut self, id: NodeId) -> Option<&mut Node> {
        self.nodes.get_mut(&id)
    }

    pub fn device(&self) -> &Arc<Device> {
        &self.device
    }

    pub fn queue(&self) -> &Arc<Queue> {
        &self.queue
    }

    pub fn clear(&mut self) {
        tracing::debug!(
            event = "graph_clearing_tape_and_nodes",
            "Graph: clearing tape and nodes"
        );
        self.tape.clear();
        self.nodes.clear();
        self.attention_lse.clear();
        self.next_id = 0;
    }

    /// Drop one step's activations and inputs, keeping parameter nodes and
    /// their gradient buffers. A training step calls this before recording a
    /// new forward pass, so weights (and Adam state keyed by node id) survive.
    pub fn clear_activations(&mut self) {
        self.tape.clear();
        self.loss_stats.clear();
        self.attention_lse.clear();
        self.nodes
            .retain(|_, node| matches!(node.kind, NodeKind::Parameter { .. }));
    }

    pub fn zero_all_grads(&mut self, encoder: &mut wgpu::CommandEncoder) -> Result<()> {
        let max_size = self
            .nodes
            .values()
            .filter(|node| node.requires_grad)
            .map(|node| node.grad.size())
            .max()
            .unwrap_or(0);
        if max_size == 0 {
            return Ok(());
        }
        // One device zero buffer, reused for every node. The old code created
        // and uploaded a fresh host zero buffer of each gradient's size for
        // every node on every backward step.
        let need_new = self
            .zero_source
            .as_ref()
            .map(|buf| buf.size() < max_size)
            .unwrap_or(true);
        if need_new {
            self.zero_source = Some(GpuBuffer::zeros(
                &self.device,
                &self.queue,
                max_size,
                Some("zero_source"),
            )?);
        }
        let zero = self.zero_source.as_ref().expect("zero source");
        for (_id, node) in &self.nodes {
            if node.requires_grad && node.grad.size() > 0 {
                encoder.copy_buffer_to_buffer(
                    zero.buffer(),
                    0,
                    node.grad.buffer(),
                    0,
                    node.grad.size() as u64,
                );
            }
        }
        Ok(())
    }
}
