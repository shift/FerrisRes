//! Tokenize text with a GGUF tokenizer and print ids plus decoded text.
//!
//! ```sh
//! cargo run --example gguf_tokenize -- model.gguf "The capital of France is"
//! cargo run --example gguf_tokenize -- model.gguf --raw "text"
//! cargo run --example gguf_tokenize -- model.gguf --json "text"
//! ```

use std::path::Path;

use ferrisres::model::gguf_tokenizer::GgufTokenizer;

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let path = args.next().ok_or_else(|| {
        anyhow::anyhow!("usage: gguf_tokenize <model.gguf> [--raw|--json] <text>")
    })?;
    let mut text = None;
    let mut raw = false;
    let mut as_json = false;
    for arg in args {
        match arg.as_str() {
            "--raw" => raw = true,
            "--json" => as_json = true,
            _ => text = Some(arg),
        }
    }
    let text = text.ok_or_else(|| anyhow::anyhow!("missing text"))?;
    let tok = GgufTokenizer::from_path(Path::new(&path))?;
    let ids = if raw {
        tok.encode_raw(&text)
    } else {
        tok.encode(&text)
    };
    if as_json {
        println!(
            "{{\"ids\": {}, \"text\": {}}}",
            serde_json::to_string(&ids)?,
            serde_json::to_string(&tok.decode(&ids))?
        );
    } else {
        println!("{ids:?}");
        eprintln!("{}", tok.decode(&ids));
    }
    Ok(())
}
