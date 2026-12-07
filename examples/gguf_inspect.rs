//! Print a GGUF header: metadata, tensor names/shapes/types, and MoE summary.
//!
//! ```sh
//! cargo run --release --example gguf_inspect -- model.gguf
//! cargo run --release --example gguf_inspect -- model.gguf --tensors
//! ```

use std::collections::BTreeMap;

use ferrisres::model::gguf::{load_gguf, GgufValue};

fn format_value(v: &GgufValue, limit: usize) -> String {
    match v {
        GgufValue::UInt8(x) => x.to_string(),
        GgufValue::Int8(x) => x.to_string(),
        GgufValue::UInt16(x) => x.to_string(),
        GgufValue::Int16(x) => x.to_string(),
        GgufValue::UInt32(x) => x.to_string(),
        GgufValue::Int32(x) => x.to_string(),
        GgufValue::Float32(x) => x.to_string(),
        GgufValue::Bool(x) => x.to_string(),
        GgufValue::String(x) => {
            if x.chars().count() > limit {
                let prefix: String = x.chars().take(limit).collect();
                format!("{:?}... ({} chars)", prefix, x.chars().count())
            } else {
                format!("{:?}", x)
            }
        }
        GgufValue::UInt64(x) => x.to_string(),
        GgufValue::Int64(x) => x.to_string(),
        GgufValue::Float64(x) => x.to_string(),
        GgufValue::Array(items) => {
            let mut out = String::from("[");
            for (i, item) in items.iter().take(limit).enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&format_value(item, limit));
            }
            if items.len() > limit {
                out.push_str(&format!(", ... ({} items)", items.len()));
            }
            out.push(']');
            out
        }
    }
}

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let path = args
        .next()
        .ok_or_else(|| anyhow::anyhow!("usage: gguf_inspect <model.gguf> [--tensors]"))?;
    let show_tensors = args.any(|a| a == "--tensors");

    let gguf = load_gguf(std::path::Path::new(&path))?;
    println!("file: {}", path);
    println!("version: {}", gguf.version);
    println!("tensors: {}", gguf.tensor_count);
    println!("metadata_keys: {}", gguf.metadata.len());
    println!("data_offset: {}", gguf.data_offset);
    println!("alignment: {}", gguf.alignment);
    println!("architecture: {}", gguf.architecture());
    println!("name: {}", gguf.model_name());

    println!("\n== metadata ==");
    let mut keys: Vec<&String> = gguf.metadata.keys().collect();
    keys.sort();
    for key in keys {
        let value = &gguf.metadata[key];
        // Token/merge tables are huge; the counts are printed separately.
        if key == "tokenizer.ggml.tokens" || key == "tokenizer.ggml.merges" {
            if let GgufValue::Array(items) = value {
                println!("{}: <{} entries>", key, items.len());
                continue;
            }
        }
        println!("{}: {}", key, format_value(value, 16));
    }

    println!("\n== tensor types ==");
    let mut type_counts: BTreeMap<String, usize> = BTreeMap::new();
    for info in gguf.tensor_infos.values() {
        *type_counts
            .entry(format!("{:?}", info.ggml_type))
            .or_default() += 1;
    }
    for (ty, count) in type_counts {
        println!("{}: {}", ty, count);
    }

    println!("\n== tensors ==");
    let mut names: Vec<&String> = gguf.tensor_infos.keys().collect();
    names.sort();
    for name in names {
        let info = &gguf.tensor_infos[name];
        let is_moe =
            name.contains("ffn_gate_inp") || name.contains("_exps") || name.contains("shexp");
        if show_tensors || is_moe || name.starts_with("blk.0.") || !name.starts_with("blk.") {
            println!("{}: {:?} {:?}", name, info.dimensions, info.ggml_type);
        }
    }
    Ok(())
}
