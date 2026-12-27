//! Tiny random MoE models (written by scripts/make_tiny_moe.py with the reference `gguf` writer)
//! checked against logits from the independent NumPy forward pass in scripts/ref_forward.py.
//! `tiny_nvfp4` has NVFP4 attention and expert weights, each with its tensor scale (per expert
//! for the stacks). `tiny_deepseek_v2` and `_v3` have DeepSeek's latent attention with YaRN and
//! its MoE: V2 as files converted before llama.cpp split `attn_kv_b`, with softmax routing; V3
//! with low-rank queries, split `attn_k_b` / `attn_v_b`, and sigmoid routing with a bias within
//! expert groups. `tiny_spark` is dense: Spark's fused QKV, head gates, GELU FFN and an
//! 8-position window that the 24-token prompt runs past. `tiny_qwen4` has Qwen4's four residual
//! streams, three DeltaNet layers, an n-gram embedding and an attention layer whose indexer keeps
//! two key blocks of four, fewer than the prompt has.

use rli_models::{Engine, GenParams, SamplerConfig};

const PROMPT: &str = "hello moe world, routing!";

fn check(name: &str) {
    check_with(name, 0);
}

fn check_with(name: &str, gpu_layers: usize) {
    check_pass(name, gpu_layers, false);
}

/// `batched` runs the prompt as one pass, else one token at a time.
fn check_pass(name: &str, gpu_layers: usize, batched: bool) {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
    let mut engine = Engine::load(format!("{dir}/{name}.gguf")).expect("load fixture model");
    // Exact f32 activations: this test checks model math, not 8-bit activation rounding.
    engine.model.precise = true;
    rli_models::backend::attach(&mut engine.model, gpu_layers).expect("attach backend");
    let tokens = engine
        .tokenizer
        .encode(PROMPT, engine.tokenizer.add_bos, true);
    let mut sess = engine.new_session(256);
    let mut logits = None;
    if batched {
        logits = engine.model.forward_batch(&mut sess, &tokens, true);
    } else {
        for (i, &t) in tokens.iter().enumerate() {
            logits = engine.model.forward(&mut sess, t, i + 1 == tokens.len());
        }
    }
    assert_matches_reference(name, &logits.expect("non-empty prompt"));
}

fn assert_matches_reference(name: &str, got: &[f32]) {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
    let want: Vec<f32> = std::fs::read(format!("{dir}/{name}.ref.f32"))
        .expect("reference logits")
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    assert_eq!(got.len(), want.len());
    let err = got
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    assert!(err < 1e-3, "{name}: max |logit diff| = {err}");
}

#[test]
fn mixtral_style_moe_matches_reference_logits() {
    check("tiny_mixtral");
}

#[test]
fn qwen2moe_with_shared_expert_matches_reference_logits() {
    check("tiny_qwen2moe");
}

#[test]
fn nvfp4_with_tensor_scales_matches_reference_logits() {
    check("tiny_nvfp4");
}

#[test]
fn deepseek_v2_matches_reference_logits() {
    check("tiny_deepseek_v2");
    check_pass("tiny_deepseek_v2", 0, true);
}

#[test]
fn deepseek_v3_matches_reference_logits() {
    check("tiny_deepseek_v3");
    check_pass("tiny_deepseek_v3", 0, true);
}

#[test]
fn spark_matches_reference_logits() {
    check("tiny_spark");
    check_pass("tiny_spark", 0, true);
}

#[test]
fn qwen4_matches_reference_logits() {
    check("tiny_qwen4");
    check_pass("tiny_qwen4", 0, true);
}

/// A session truncated below what its recurrent state has taken in goes back to a checkpoint
/// (one is taken after each pass of several tokens) or to the start, and runs the tokens after
/// it again on the next pass; then again, from the checkpoints the replay left. On the CPU and,
/// with a GPU, with every layer and the DeltaNet layers alone offloaded (the attention layer
/// is sparse by then, so the indexer's blocks are pooled again too).
#[test]
fn qwen4_session_rewinds_its_recurrent_state() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
    let offloads: &[usize] = if cfg!(any(
        all(feature = "metal", target_os = "macos"),
        feature = "cuda"
    )) {
        &[0, 3, 4]
    } else {
        &[0]
    };
    for &layers in offloads {
        let mut engine = Engine::load(format!("{dir}/tiny_qwen4.gguf")).expect("load fixture");
        engine.model.precise = true;
        rli_models::backend::attach(&mut engine.model, layers).expect("attach");
        let tokens = engine
            .tokenizer
            .encode(PROMPT, engine.tokenizer.add_bos, true);
        let kv_dim = engine.model.cfg.kv_dim();
        // Back to the checkpoint at 16, at 12 (replaying 12..15), and past every checkpoint.
        for cut in [18, 15, 5] {
            let mut sess = engine.new_session(256);
            engine.model.forward_batch(&mut sess, &tokens[..12], false);
            engine
                .model
                .forward_batch(&mut sess, &tokens[12..16], false);
            for &t in &tokens[16..20] {
                engine.model.forward(&mut sess, t, false);
            }
            for cut in [cut, 14] {
                sess.truncate(cut, kv_dim);
                assert_eq!(sess.len(), cut);
                let logits = engine.model.forward_batch(&mut sess, &tokens[cut..], true);
                assert_matches_reference("tiny_qwen4", &logits.expect("logits"));
            }
        }
    }
}

/// Passes of guesses one after another, each partly wrong, so that each starts from the checkpoint
/// the one before went back to.
#[test]
fn qwen4_takes_back_wrong_guesses_in_a_row() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
    let offloads: &[usize] = if cfg!(any(
        all(feature = "metal", target_os = "macos"),
        feature = "cuda"
    )) {
        &[0, 3, 4]
    } else {
        &[0]
    };
    for &layers in offloads {
        let mut engine = Engine::load(format!("{dir}/tiny_qwen4.gguf")).expect("load fixture");
        engine.model.precise = true;
        rli_models::backend::attach(&mut engine.model, layers).expect("attach");
        let m = &engine.model;
        let tokens = engine
            .tokenizer
            .encode(PROMPT, engine.tokenizer.add_bos, true);
        let mut sess = engine.new_session(256);
        m.forward_batch(&mut sess, &tokens[..6], false);
        // Past the prompt's own checkpoint.
        m.forward(&mut sess, tokens[6], false);
        let mut at = 7;
        for right in [2, 1, 3, 1, 2] {
            let pass = [&tokens[at..at + right], &[9, 9, 9]].concat();
            m.forward_rows(&mut sess, &pass, 4).expect("logits");
            at += right;
            sess.truncate(at, m.cfg.kv_dim());
        }
        let rest = &tokens[at..];
        let rows = m.forward_rows(&mut sess, rest, 2).expect("logits");
        assert_matches_reference("tiny_qwen4", &rows[rows.len() / 2..]);
    }
}

/// Guessing from the text before changes nothing but speed, though a wrong guess takes Qwen4 back
/// to the checkpoint before it and has it run the tokens that stood again: the same tokens, and
/// the same again for a follow-up that goes back into the reply. Offloaded as above.
#[test]
fn qwen4_guessing_from_the_text_gives_the_same_tokens() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
    let offloads: &[usize] = if cfg!(any(
        all(feature = "metal", target_os = "macos"),
        feature = "cuda"
    )) {
        &[0, 3, 4]
    } else {
        &[0]
    };
    let params = GenParams {
        max_tokens: 90,
        sampler: SamplerConfig {
            temperature: 0.0,
            // Below 1 it favours repetition, without which a random model's text has no matches.
            repeat_penalty: 0.1,
            repeat_last_n: 16,
            ..Default::default()
        },
        ..Default::default()
    };
    for &layers in offloads {
        let mut e = Engine::load(format!("{dir}/tiny_qwen4.gguf")).expect("load fixture");
        e.model.precise = true;
        rli_models::backend::attach(&mut e.model, layers).expect("attach");
        // On by default with every layer on Metal.
        let metal = cfg!(all(feature = "metal", target_os = "macos"));
        let default = if metal && layers == 4 { 12 } else { 0 };
        assert_eq!(e.default_lookup(), default, "{layers} GPU layers");
        let (mut guessed, mut kept) = (0, 0);
        for seed in 0..6u32 {
            let vocab = e.tokenizer.vocab_size() as u32;
            let part: Vec<u32> = (0..20)
                .map(|i| 5 + (i * i + seed * 7) % (vocab - 5))
                .collect();
            let prompt = [&part[..], &part, &part[..10]].concat();
            let mut want = Vec::new();
            for n in [0, 1, 4, 12] {
                e.set_lookup(n).expect("several rows");
                let mut sess = e.new_session(512);
                let a = e.generate(&mut sess, &prompt, &params, || false, |_| true);
                let first = sess.tokens.clone();
                let next = [&first[..prompt.len() + 30], &part[..]].concat();
                let b = e.generate(&mut sess, &next, &params, || false, |_| true);
                let got = (first, sess.tokens.clone(), a.text, b.text);
                if n == 0 {
                    assert_eq!(a.guessed, 0);
                    want.push(got);
                } else {
                    assert_eq!(
                        got, want[0],
                        "{layers} GPU layers, seed {seed}, {n} guesses"
                    );
                }
                guessed += a.guessed + b.guessed;
                kept += a.guesses_kept + b.guesses_kept;
            }
        }
        println!("{layers} GPU layers: {kept} of {guessed} guesses stood");
        assert!(
            0 < kept && kept < guessed,
            "{kept} of {guessed} guesses stood"
        );
    }
}

/// Qwen4 on the GPU past the 11 tokens its attention takes whole (from there each query attends
/// to the key blocks the indexer picks): token by token, as one pass, and as passes of 10 tokens
/// (the second starts dense and turns sparse within the pass), on every layer and on the
/// DeltaNet layers alone (the CPU running the attention layer), against the reference; and
/// every prompt length token by token and as one pass against the CPU, since only the last
/// row's attention reaches the logits. With the `cuda` feature this needs an NVIDIA GPU.
#[cfg(any(all(feature = "metal", target_os = "macos"), feature = "cuda"))]
#[test]
fn qwen4_on_gpu_matches_the_cpu() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
    let load = |layers: usize| {
        let mut engine = Engine::load(format!("{dir}/tiny_qwen4.gguf")).expect("load fixture");
        engine.model.precise = true;
        rli_models::backend::attach(&mut engine.model, layers).expect("attach");
        engine
    };
    // Passes of `split` tokens; 0 is a token at a time.
    let run = |engine: &Engine, tokens: &[u32], split: usize| {
        let mut sess = engine.new_session(256);
        if split == 0 {
            let mut logits = None;
            for (i, &t) in tokens.iter().enumerate() {
                logits = engine.model.forward(&mut sess, t, i + 1 == tokens.len());
            }
            return logits.expect("logits");
        }
        let mut logits = None;
        for (i, part) in tokens.chunks(split).enumerate() {
            let last = (i + 1) * split >= tokens.len();
            logits = engine.model.forward_batch(&mut sess, part, last);
        }
        logits.expect("logits")
    };
    let cpu = load(0);
    let tokens = cpu.tokenizer.encode(PROMPT, cpu.tokenizer.add_bos, true);
    assert!(tokens.len() > 11, "the prompt must reach sparse attention");
    let (three, four) = (load(3), load(4));
    for split in [0, tokens.len(), 10] {
        assert_matches_reference("tiny_qwen4", &run(&three, &tokens, split));
        assert_matches_reference("tiny_qwen4", &run(&four, &tokens, split));
    }
    for len in 2..=tokens.len() {
        for split in [0, len] {
            let got = run(&four, &tokens[..len], split);
            let want = run(&cpu, &tokens[..len], split);
            let err = got
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(
                err < 1e-4,
                "{len} tokens, split={split}: max |diff| = {err}"
            );
        }
    }
}

/// Full and partial (1 of 2 layers) GPU offload must reproduce the same logits. With the `cuda`
/// feature this needs an NVIDIA GPU, so CI doesn't run it.
#[cfg(any(all(feature = "metal", target_os = "macos"), feature = "cuda"))]
#[test]
fn gpu_offload_matches_reference_logits() {
    for name in ["tiny_mixtral", "tiny_qwen2moe", "tiny_nvfp4"] {
        check_with(name, 2);
        check_with(name, 1);
    }
}

/// DeepSeek's latent attention and MoE on the GPU: every layer and the first only, token by
/// token and batched. V2's softmax experts route on the GPU, V3's sigmoid and groups on the CPU
/// (on CUDA a layer at a time, so its prompts run token by token).
#[cfg(any(all(feature = "metal", target_os = "macos"), feature = "cuda"))]
#[test]
fn deepseek_on_gpu_matches_reference_logits() {
    for name in ["tiny_deepseek_v2", "tiny_deepseek_v3"] {
        for (layers, batched) in [(3, false), (3, true), (1, false), (1, true)] {
            check_pass(name, layers, batched);
        }
    }
}

/// Experts streamed from the file into room for one layer's (so every layer takes the slots of
/// another's): token by token, where the GPU waits for them in a kernel, as one pass, and in
/// turns over a longer text, against the reference and the model held whole.
#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn streamed_experts_match_reference_logits() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
    let load = |name: &str, stream: bool| {
        let mut engine = Engine::load(format!("{dir}/{name}.gguf")).expect("load fixture");
        engine.model.precise = true;
        let (layers, slots) = (engine.model.cfg.n_layer, engine.model.cfg.n_expert);
        if stream {
            rli_models::backend::attach_experts(&mut engine.model, slots)
        } else {
            rli_models::backend::attach(&mut engine.model, layers)
        }
        .expect("attach");
        engine
    };
    for name in [
        "tiny_mixtral",
        "tiny_qwen2moe",
        "tiny_deepseek_v2",
        "tiny_deepseek_v3",
        "tiny_qwen4",
    ] {
        let (streamed, whole) = (load(name, true), load(name, false));
        let tokens = whole
            .tokenizer
            .encode(PROMPT, whole.tokenizer.add_bos, true);
        for batched in [true, false] {
            let mut sess = streamed.new_session(256);
            let mut logits = None;
            if batched {
                logits = streamed.model.forward_batch(&mut sess, &tokens, true);
            } else {
                for (i, &t) in tokens.iter().enumerate() {
                    logits = (streamed.model).forward(&mut sess, t, i + 1 == tokens.len());
                }
            }
            assert_matches_reference(name, &logits.expect("logits"));
        }
        let (mut a, mut b) = (streamed.new_session(256), whole.new_session(256));
        for (i, part) in tokens.repeat(5).chunks(9).enumerate() {
            if i % 2 == 0 {
                let got = streamed.model.forward_batch(&mut a, part, true);
                let want = whole.model.forward_batch(&mut b, part, true);
                assert_close(name, &got.expect("logits"), &want.expect("logits"));
                continue;
            }
            for &t in part {
                let got = streamed.model.forward(&mut a, t, true).expect("logits");
                let want = whole.model.forward(&mut b, t, true).expect("logits");
                assert_close(name, &got, &want);
            }
        }
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
fn assert_close(name: &str, got: &[f32], want: &[f32]) {
    let err = (got.iter().zip(want))
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    assert!(err < 1e-3, "{name}: max |diff| = {err}");
}

/// A traced reply has every layer of each of its tokens and none of the prompt's; tracing changes
/// no text and is off for the next reply.
#[test]
fn a_reply_can_be_traced() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
    for file in ["tiny_mixtral", "tiny_qwen2moe"] {
        let mut e = Engine::load(format!("{dir}/{file}.gguf")).expect("load fixture");
        e.set_lookup(4).expect("several rows");
        let layers = e.model.traced_layers();
        assert!(layers > 0);
        let run = |trace| {
            let params = GenParams {
                max_tokens: 20,
                sampler: SamplerConfig {
                    temperature: 0.0,
                    ..Default::default()
                },
                trace,
                ..Default::default()
            };
            let mut sess = e.new_session(128);
            let mut out = e.generate(&mut sess, &[5, 9, 7, 6, 5, 9], &params, || false, |_| true);
            let trace = std::mem::take(&mut out.trace);
            (out, trace)
        };
        let (traced, routes) = run(true);
        assert_eq!(routes.len(), traced.completion_tokens * layers, "{file}");
        let (plain, routes) = run(false);
        assert!(routes.is_empty());
        assert_eq!(plain.text, traced.text, "{file}");
    }
}

/// A recurrent state goes back only to a checkpoint. The second prompt with the same beginning
/// leaves one at that beginning's end, from where the third goes on, writing what a new session does.
#[test]
fn prompts_that_share_a_beginning_go_on_from_its_end() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
    let mut e = Engine::load(format!("{dir}/tiny_qwen4.gguf")).expect("load fixture");
    e.model.precise = true;
    let encode = |s: &str| e.tokenizer.encode(s, false, false);
    let shared = encode(&"the quick brown fox jumps over the lazy dog ".repeat(3));
    assert!(shared.len() >= 32, "{} tokens", shared.len());
    let params = rli_models::GenParams {
        max_tokens: 6,
        sampler: rli_models::SamplerConfig {
            temperature: 0.0,
            ..Default::default()
        },
        ..Default::default()
    };
    let run =
        |s: &mut rli_models::Session, p: &[u32]| e.generate(s, p, &params, || false, |_| true);
    let mut sess = e.new_session(256);
    for (i, end) in [[1, 2, 3], [4, 5, 6], [7, 8, 9]].iter().enumerate() {
        let p = [&shared[..], end].concat();
        let out = run(&mut sess, &p);
        let cached = if i < 2 { 0 } else { shared.len() };
        assert_eq!(out.prompt_evaluated, p.len() - cached, "prompt {i}");
        assert_eq!(
            out.text,
            run(&mut e.new_session(256), &p).text,
            "prompt {i}"
        );
        // Forced text, as in a tool call: short passes, which must not evict the checkpoint.
        for _ in 0..5 {
            e.model.forward_rows(&mut sess, &[3, 4], 1);
        }
    }
}
