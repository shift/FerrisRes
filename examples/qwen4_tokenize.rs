use ferrisres::model::qwen4_tokenizer::Qwen4Tokenizer;
fn main() {
    let path = std::env::args().nth(1).expect("gguf path");
    let text = std::env::args().nth(2).expect("text");
    let tok = Qwen4Tokenizer::from_gguf(std::path::Path::new(&path)).unwrap();
    let ids = tok.encode(&text);
    println!("ids={:?}", ids);
    println!("decoded={:?}", tok.decode(&ids));
    println!("eos={} pad={}", tok.eos_token_id, tok.pad_token_id);
}
