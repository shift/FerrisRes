# FerrisRes Quick Start

Get FerrisRes running in 5 minutes.

## Prerequisites

- Linux (NixOS recommended) or macOS
- Vulkan driver (Linux) or Metal (macOS)
- [Nix](https://nixos.org/) with flakes enabled

## 1. Enter the dev shell

```bash
git clone https://github.com/shift/FerrisRes.git
cd FerrisRes
nix develop
```

This gives you Rust, Vulkan layers, and all dependencies.

## 2. Build and test

```bash
cargo build --release
cargo test --lib           # latest measured full lib suite: 2065 passed
```

## 3. Run inference

The verified dense GGUF path is MiniCPM5-1B. Other verified models and their
exact presets are in [feature-matrix.md](feature-matrix.md).

```bash
# Real model from GGUF (actual CPU inference)
cargo run --release -- infer \
  --model-path ~/models/MiniCPM5-1B-Q4_K_M.gguf \
  --model-format gguf \
  --config minicpm5-1b \
  --tokenizer gguf \
  --prompt "The capital of France is" \
  --temperature 0 --max-tokens 32

# Skeleton model (random weights, for testing the plumbing)
cargo run --release -- infer --prompt "Explain transformers" --max-tokens 64

# With a template
cargo run --release -- infer --prompt "What is attention?" --template chatml

# Multimodal
cargo run --release -- infer --prompt "Describe this" --image photo.jpg
```

## 4. Start the API server

Loopback is allowed without a token. A non-loopback bind refuses to start unless
you pass `--api-key` (or `--allow-insecure-bind` for a trusted LAN); see
[security.md](security.md).

```bash
# With a real model on loopback (serves actual generation)
cargo run --release -- serve \
  --model-path ~/models/MiniCPM5-1B-Q4_K_M.gguf \
  --model-format gguf \
  --config minicpm5-1b \
  --tokenizer /path/to/tokenizer.json \
  --host 127.0.0.1 --port 8080

# Without a model (placeholder responses)
cargo run --release -- serve --host 127.0.0.1 --port 8080
```

Then call it like OpenAI:

```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"ferrisres","messages":[{"role":"user","content":"Hello"}]}'
```

## 5. Distill a model

Convert a standard transformer (Gemma 4, LLaMA, Mistral, etc.) to Block AttnRes:

```bash
# Download a tokenizer from HuggingFace
wget -O tokenizer.json \
  https://huggingface.co/google/gemma-4-e2b-it/resolve/main/tokenizer.json

# Distill with real data and auto-convergence
cargo run --release -- distill \
  --model-path ./model.safetensors \
  --config e2b \
  --steps 1000 \
  --tokenizer ./tokenizer.json \
  --data training_data.txt \
  --converge 0.001 \
  --converge-patience 100

# Resume from checkpoint if interrupted
cargo run --release -- distill \
  --model-path ./model.safetensors \
  --config e2b \
  --steps 1000 \
  --resume distilled_model.bin.checkpoint.bin
```

## 6. Use as a library

```toml
[dependencies]
ferrisres = { git = "https://github.com/shift/FerrisRes", tag = "v0.2.3" }
```

```rust
use ferrisres::inference::sampling::sample_top_k;

let logits = vec![1.0, 2.0, 3.0, 0.5];
let token_id = sample_top_k(&logits, 2, 0.8);
println!("Generated token: {}", token_id);
```

## Next steps

- [Feature matrix](feature-matrix.md)
- [Performance on this host](performance-this-host.md)
- [Architecture deep dive](architecture.md)
- [Distillation guide](distillation.md)
- [Security defaults](security.md)
- [API reference](api-reference.md)
- [Deployment guide](deployment.md)

## Cognitive Architecture

Enable self-improving inference with `--cognitive`:

```bash
# Inference with full cognitive augmentation
cargo run -- infer --prompt "Explain transformers" --cognitive --concepts-path ./concepts
```

The cognitive architecture adds:
- **Episodic memory**: stores and retrieves past experiences
- **Tool creation**: model generates its own tools
- **Planning**: multi-step tool chaining
- **Self-improvement**: abstraction, practice, proactive behavior
- **Emergence measurement**: quantitative metrics across 6 categories
