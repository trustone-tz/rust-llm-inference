//! minimal-llm's byte-level BPE (`minigpt-hybrid`) against its own implementation,
//! `minigpt-data/src/bbpe.rs`: `fixtures/bbpe_parity.tsv` holds the ids bbpe.rs gave for each
//! case with the Qwen4-mini tokenizer (`tokenizer_q4m_p0.bbpe`), which is not in this repository,
//! so the test runs only when asked: `RLI_BBPE_TOKENIZER=<file> cargo test --release
//! -p rli-models --test bbpe -- --ignored`. A line is `hex<TAB><text in hex><TAB><ids>` or
//! `file<TAB><path from the repository root><TAB><ids>`; `RLI_BBPE_PARITY` names another such file.

use rli_gguf::writer::Writer;
use rli_gguf::{Gguf, Value};
use rli_models::tokenizer::Tokenizer;

/// A GGUF of arch `minigpt-hybrid` whose tokenizer file has the merges "th", "he", "the" and
/// three specials.
fn tiny(name: &str, eos: Option<u64>) -> Tokenizer {
    let mut f = String::from("bbpe 1 262 3 word-punct\n");
    for b in 0..=255u8 {
        f += &format!("{b:02x}\n");
    }
    f += "7468\n6865\n746865\n<|endoftext|>\n<|user|>\n<|end_of_turn|>\n";
    let mut w = Writer::new();
    w.kv(
        "general.architecture",
        Value::String("minigpt-hybrid".into()),
    )
    .kv("minigpt-hybrid.tokenizer.bbpe", Value::String(f));
    if let Some(id) = eos {
        w.kv("minigpt-hybrid.eos_token_id", Value::U32(id as u32));
    }
    let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("bbpe_{name}.gguf"));
    w.write(&path).unwrap();
    Tokenizer::from_gguf(&Gguf::open(&path).unwrap()).unwrap()
}

#[test]
fn a_hybrid_gguf_carries_its_tokenizer() {
    let t = tiny("plain", None);
    assert_eq!(t.vocab_size(), 262);
    // A text starts after an end-of-text, which also ends generation by default.
    assert_eq!((t.bos, t.eos, t.add_bos), (Some(259), Some(259), true));
    assert_eq!(t.encode("the", true, false), [259, 258]);
    assert_eq!(t.token_id("<|end_of_turn|>"), Some(261));
    assert!(t.is_control(261));
    // Specials come from text only when asked, and decode to nothing.
    let text = "<|user|>the";
    assert_eq!(t.encode(text, false, true), [260, 258]);
    assert!(t.encode(text, false, false).iter().all(|&i| i < 259));
    assert_eq!(t.decode(&[260, 258]), "the");
    assert_eq!(tiny("eos", Some(261)).eos, Some(261));
}

#[test]
#[ignore = "needs minimal-llm's tokenizer file in RLI_BBPE_TOKENIZER"]
fn encodes_as_bbpe_rs_does() {
    let tok_path = std::env::var("RLI_BBPE_TOKENIZER").expect("RLI_BBPE_TOKENIZER");
    let tok = Tokenizer::from_bbpe(
        &std::fs::read_to_string(&tok_path).expect("tokenizer"),
        None,
    )
    .expect("parse tokenizer");
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");
    let cases = std::env::var("RLI_BBPE_PARITY").unwrap_or_else(|_| {
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/bbpe_parity.tsv"
        )
        .into()
    });
    let mut n = 0;
    for line in std::fs::read_to_string(&cases).expect("cases").lines() {
        let mut f = line.split('\t');
        let (kind, what, ids) = (f.next().unwrap(), f.next().unwrap(), f.next().unwrap());
        let text = match kind {
            "hex" => {
                let b: Vec<u8> = (0..what.len())
                    .step_by(2)
                    .map(|i| u8::from_str_radix(&what[i..i + 2], 16).unwrap())
                    .collect();
                String::from_utf8(b).unwrap()
            }
            _ => std::fs::read_to_string(format!("{root}/{what}")).unwrap(),
        };
        let want: Vec<u32> = ids.split_whitespace().map(|i| i.parse().unwrap()).collect();
        let got = tok.encode(&text, false, false);
        if let Some(at) = (0..want.len().max(got.len())).find(|&i| got.get(i) != want.get(i)) {
            let near = |v: &[u32]| v[at.saturating_sub(3)..(at + 4).min(v.len())].to_vec();
            panic!(
                "{kind} {:?}: first difference at token {at}: got {:?}, bbpe.rs {:?}",
                &what[..what.len().min(60)],
                near(&got),
                near(&want)
            );
        }
        assert_eq!(tok.decode(&got), text, "round trip of {what:?}");
        n += 1;
    }
    assert!(n > 0, "no cases in {cases}");
    eprintln!("{n} cases match bbpe.rs");
}
