//! Tokenizer statistics on text, no model weights needed.
//!
//! usage: tokstats <model-or-tokenizer.gguf> <file>...
//!
//! A `.jsonl` file is one `{"text": ...}` document a line; any other file is one document.
//! Prints, per file: documents, UTF-8 bytes, words (whitespace-separated), tokens, bytes per
//! token and tokens per word (fertility). Added tokens parse as Hugging Face does by default
//! (GPT-NeoX's runs of spaces are added tokens).

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let [model, files @ ..] = a.as_slice() else {
        return Err("usage: tokstats <model-or-tokenizer.gguf> <file>...".into());
    };
    let g = rli_gguf::Gguf::open(model)?;
    let tok = rli_models::tokenizer::Tokenizer::from_gguf(&g)?;
    println!(
        "| file | docs | bytes | words | tokens | bytes/token | tokens/word |\n|---|---:|---:|---:|---:|---:|---:|"
    );
    for f in files {
        let raw = std::fs::read_to_string(f)?;
        let docs: Vec<String> = if f.ends_with(".jsonl") {
            raw.lines()
                .map(|l| {
                    let v: serde_json::Value = serde_json::from_str(l)?;
                    Ok(v["text"].as_str().ok_or("a line without text")?.to_string())
                })
                .collect::<Result<_, Box<dyn std::error::Error>>>()?
        } else {
            vec![raw]
        };
        let (mut bytes, mut words, mut tokens) = (0usize, 0usize, 0usize);
        for d in &docs {
            bytes += d.len();
            words += d.split_whitespace().count();
            tokens += tok.encode(d, false, true).len();
        }
        let name = std::path::Path::new(f)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(f);
        println!(
            "| {name} | {} | {bytes} | {words} | {tokens} | {:.3} | {:.3} |",
            docs.len(),
            bytes as f64 / tokens as f64,
            tokens as f64 / words as f64
        );
    }
    Ok(())
}
