use ferrisres::model::qwen4_model::Qwen4ExpModel;
use ferrisres::model::qwen4_tokenizer::Qwen4Tokenizer;
fn main() {
    let model_path = std::env::args().nth(1).expect("gguf");
    let prompt = std::env::args().nth(2).expect("prompt");
    let tok = Qwen4Tokenizer::from_gguf(std::path::Path::new(&model_path)).unwrap();
    let ids = tok.encode(&prompt);
    eprintln!("ids={:?}", ids);
    let mut model = Qwen4ExpModel::load(std::path::Path::new(&model_path)).unwrap();
    let mut logits = Vec::new();
    for (pos, id) in ids.iter().enumerate() {
        logits = if pos == 0 {
            model.prefill(&[*id]).unwrap()
        } else {
            model.step(*id).unwrap()
        };
        let mut top: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
        top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        let tags: Vec<String> = top
            .iter()
            .take(3)
            .map(|(i, _)| format!("{}:{:?}", i, tok.decode(&[*i as u32])))
            .collect();
        println!("pos {} tok {} next {}", pos, id, tags.join(" "));
    }
}
