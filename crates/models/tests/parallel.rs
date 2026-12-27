//! Replies written at once, by threads that share an engine, are those it writes one at a time.

use rli_models::{Engine, GenParams, SamplerConfig};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use std::thread::{sleep, spawn};
use std::time::{Duration, Instant};

const PROMPTS: [&str; 4] = [
    "the quick brown fox jumps over the lazy dog and then it runs away again",
    "a reply",
    "one two three four five six seven eight nine ten",
    "the quick brown fox",
];

fn load(model: &str) -> Engine {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    Engine::load(dir.join(format!("{model}.gguf"))).expect("load fixture")
}

fn params(max_tokens: usize, seed: u64) -> GenParams {
    GenParams {
        max_tokens,
        sampler: SamplerConfig {
            // Half of them sampled, each from its own seed.
            temperature: if seed.is_multiple_of(2) { 0.0 } else { 0.8 },
            seed,
            ..Default::default()
        },
        ..Default::default()
    }
}

/// The tokens after a prompt and a follow-up to its reply.
fn conversation(e: &Engine, i: usize) -> Vec<u32> {
    let mut s = e.new_session(128);
    let mut prompt = e.tokenizer.encode(PROMPTS[i], e.tokenizer.add_bos, true);
    for _ in 0..2 {
        e.generate(&mut s, &prompt, &params(24, i as u64), || false, |_| true);
        prompt = [&s.tokens[..], &[5, 6, 7]].concat();
    }
    s.tokens.clone()
}

fn check(e: &Engine, what: &str) {
    let alone: Vec<_> = (0..PROMPTS.len()).map(|i| conversation(e, i)).collect();
    let together: Vec<_> = std::thread::scope(|s| {
        let threads = (0..PROMPTS.len()).map(|i| s.spawn(move || conversation(e, i)));
        let threads: Vec<_> = threads.collect();
        threads.into_iter().map(|t| t.join().unwrap()).collect()
    });
    assert_eq!(alone, together, "{what}");
}

#[test]
fn replies_written_at_once_are_those_written_alone() {
    let layers: &[usize] = if cfg!(all(feature = "metal", target_os = "macos")) {
        &[0, 1, usize::MAX]
    } else {
        &[0]
    };
    for model in [
        "tiny_qwen4",
        "tiny_qwen2moe",
        "tiny_deepseek_v2",
        "tiny_spark",
    ] {
        for &n in layers {
            let mut e = load(model);
            if n > 0 && model == "tiny_spark" {
                continue; // the CPU only
            }
            rli_models::backend::attach(&mut e.model, n).expect("attach");
            if e.model.logit_rows() > 1 {
                e.set_lookup(4).expect("several rows");
            }
            check(&e, &format!("{model}, {n} layers offloaded"));
        }
    }
}

/// A cache of a few experts, which each reply's tokens take from the others'.
#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn replies_written_at_once_share_streamed_experts() {
    for model in ["tiny_qwen4", "tiny_qwen2moe"] {
        let mut e = load(model);
        // Room for one layer's, as in `moe_reference.rs`.
        let slots = e.model.cfg.n_expert;
        rli_models::backend::attach_experts(&mut e.model, slots).expect("attach");
        check(&e, model);
    }
}

#[test]
fn a_reply_in_no_hurry_holds_up_no_other() {
    let e: &'static Engine = Box::leak(Box::new(load("tiny_mixtral")));
    static WRITTEN: AtomicUsize = AtomicUsize::new(0);
    // Its client takes 5 s over the first piece of text.
    let slow = spawn(move || {
        let on_text = |_: &str| {
            if WRITTEN.fetch_add(1, SeqCst) == 0 {
                sleep(Duration::from_secs(5));
            }
            true
        };
        let mut s = e.new_session(128);
        e.generate(&mut s, &[5, 9, 7], &params(8, 0), || false, on_text);
    });
    while WRITTEN.load(SeqCst) == 0 {
        assert!(!slow.is_finished(), "the slow reply has text");
        sleep(Duration::from_millis(1));
    }
    let start = Instant::now();
    conversation(e, 1);
    assert!(start.elapsed() < Duration::from_secs(4));
}
