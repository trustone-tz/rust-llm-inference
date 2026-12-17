//! Prompts kept on disk: a new session that starts like an earlier prompt goes on from its
//! blocks and writes what it would have without them. On the CPU and, with Metal, with some
//! and all layers offloaded.

use rli_models::{Engine, GenOutput, GenParams, PromptCache, SamplerConfig, Session};
use std::path::{Path, PathBuf};

const BLOCK: usize = 8;
const PROMPT: &str = "the quick brown fox jumps over the lazy dog and then it runs away again";

fn dir(name: &str) -> PathBuf {
    let d = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("prompt_cache_{name}"));
    let _ = std::fs::remove_dir_all(&d);
    d
}

fn load(model: &str, layers: usize, dir: &Path, max_bytes: u64) -> Engine {
    let path = format!("{}/tests/fixtures/{model}.gguf", env!("CARGO_MANIFEST_DIR"));
    let mut e = Engine::load(&path).expect("load fixture");
    e.model.precise = true;
    rli_models::backend::attach(&mut e.model, layers).expect("attach");
    let c = PromptCache::open(dir, max_bytes, &e.model, &path).expect("open cache");
    e.prompt_cache = Some(c.with_block(BLOCK));
    e
}

fn generate(e: &Engine, sess: &mut Session, prompt: &[u32]) -> GenOutput {
    let params = GenParams {
        max_tokens: 12,
        sampler: SamplerConfig {
            temperature: 0.0,
            ..Default::default()
        },
        ..Default::default()
    };
    e.generate(sess, prompt, &params, || false, |_| true)
}

fn prompt(e: &Engine) -> Vec<u32> {
    let t = e.tokenizer.encode(PROMPT, e.tokenizer.add_bos, true);
    assert!(t.len() > 2 * BLOCK + 2, "{} tokens", t.len());
    t
}

/// Layers on the GPU; `usize::MAX` is every one.
fn offloads() -> &'static [usize] {
    if cfg!(all(feature = "metal", target_os = "macos")) {
        &[0, 1, 3, usize::MAX]
    } else {
        &[0]
    }
}

#[test]
fn a_new_session_goes_on_from_the_stored_blocks() {
    for model in [
        "tiny_qwen4",
        "tiny_qwen2moe",
        "tiny_deepseek_v2",
        "tiny_spark",
    ] {
        for &layers in offloads() {
            // Only the CPU runs Spark.
            if model == "tiny_spark" && layers > 0 {
                continue;
            }
            let what = format!("{model}, {layers} layers");
            let d = dir(&format!("{model}_{layers}"));
            let e = load(model, layers, &d, 1 << 30);
            let p = prompt(&e);
            let stored = (p.len() - 1) / BLOCK * BLOCK;
            let first = generate(&e, &mut e.new_session(256), &p);
            assert_eq!(first.prompt_evaluated, p.len(), "{what}");

            // The model loaded again, as another process would.
            let e = load(model, layers, &d, 1 << 30);
            let again = generate(&e, &mut e.new_session(256), &p);
            assert_eq!(again.prompt_evaluated, p.len() - stored, "{what}");
            assert_eq!(again.text, first.text, "{what}");

            // A prompt that differs from inside the second block on shares only the first.
            let mut other = p.clone();
            other[BLOCK + 3] = p[BLOCK + 4];
            assert_ne!(other, p);
            let shared = generate(&e, &mut e.new_session(256), &other);
            assert_eq!(shared.prompt_evaluated, p.len() - BLOCK, "{what}");
            let e = load(model, layers, &dir("empty"), 1 << 30);
            let plain = generate(&e, &mut e.new_session(256), &other);
            assert_eq!(plain.prompt_evaluated, p.len(), "{what}");
            assert_eq!(shared.text, plain.text, "{what}");
        }
    }
}

#[test]
fn a_damaged_block_is_dropped_and_the_prompt_evaluated() {
    for &layers in offloads() {
        let d = dir(&format!("damaged_{layers}"));
        let e = load("tiny_qwen4", layers, &d, 1 << 30);
        let p = prompt(&e);
        let want = generate(&e, &mut e.new_session(256), &p).text;
        for cut in [4, 60, 400] {
            for f in std::fs::read_dir(&d).unwrap() {
                let path = f.unwrap().path();
                let f = std::fs::File::options().write(true).open(path).unwrap();
                let len = f.metadata().unwrap().len();
                f.set_len(len.saturating_sub(cut)).unwrap();
            }
            let out = generate(&e, &mut e.new_session(256), &p);
            assert_eq!(
                out.prompt_evaluated,
                p.len(),
                "{layers} layers, {cut} bytes"
            );
            assert_eq!(out.text, want, "{layers} layers, {cut} bytes");
        }
    }
}

#[test]
fn the_cache_stays_within_its_size() {
    let d = dir("evict");
    let e = load("tiny_qwen4", 0, &d, 1);
    generate(&e, &mut e.new_session(256), &prompt(&e));
    assert_eq!(std::fs::read_dir(&d).unwrap().count(), 0);
}

/// Longer prompts in between push the prompt's own blocks out of Qwen4's checkpoints while the
/// one at its very end may stay, which is no use: its last token is always evaluated again.
#[test]
fn a_repeated_prompt_goes_on_from_the_stored_blocks() {
    for &layers in offloads() {
        let d = dir(&format!("repeated_{layers}"));
        let e = load("tiny_qwen4", layers, &d, 1 << 30);
        let p = prompt(&e);
        let stored = (p.len() - 1) / BLOCK * BLOCK;
        let want = generate(&e, &mut e.new_session(256), &p).text;
        for longer in 0..5 {
            let mut sess = e.new_session(256);
            generate(&e, &mut sess, &p);
            let mut q = p.clone();
            for _ in 0..longer {
                q.extend_from_slice(&p[1..3]);
                generate(&e, &mut sess, &q);
            }
            let again = generate(&e, &mut sess, &p);
            let what = format!("{layers} layers, {longer} longer prompts");
            assert_eq!(again.prompt_evaluated, p.len() - stored, "{what}");
            assert_eq!(again.text, want, "{what}");
        }
    }
}
