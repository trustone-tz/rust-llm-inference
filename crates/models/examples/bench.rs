//! Fixed-length throughput benchmark, independent of EOS and sampling.
//!
//! usage: bench <model.gguf> [--pp 512] [--tg 128] [--depth 0] [--reps 3] [--gpu-layers N] [--expert-slots N]
//!        [--sessions N] [--threads N] [--precise] [--repack] [--coarse-acts] [--fp4-acts]
//!
//! `pp`: prompt processing of N tokens into an empty session (logits for the last one only).
//! `tg`: N decode steps, after `depth` prompt tokens (prefilled untimed), so decode can be
//! measured at a long context; with `--sessions N`, that many sessions share each pass
//! (`Model::forward_many`), and the speed is of all together. Each test runs once as a warm-up (page in the mapping, compile GPU
//! pipelines), then `reps` timed runs.
//!
//! The tokens are those of `bench_text.txt`, prose and code from this repository as it was on
//! 2026-12-16 (82 KB; don't update it, or numbers stop comparing), each run taking up
//! where the last ended. Decode is fed the text too, not what the model would write. One
//! paragraph repeated, as it was before, keeps an MoE model to a few experts: where the model
//! doesn't fit in memory, prompts ran at 3-4 times the speed of real ones.

use rli_models::sampler::argmax;
use rli_models::{Engine, Session};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

const TEXT: &str = include_str!("bench_text.txt");

fn stats(xs: &[f64]) -> (f64, f64) {
    let n = xs.len() as f64;
    let mean = xs.iter().sum::<f64>() / n;
    let var = xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0).max(1.0);
    (mean, var.sqrt())
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let opt = |name: &str, default: usize| {
        a.iter()
            .position(|x| x == name)
            .map_or(default, |i| a[i + 1].parse().expect("numeric flag value"))
    };
    let (pp, tg, reps) = (opt("--pp", 512), opt("--tg", 128), opt("--reps", 3));
    let depth = opt("--depth", 0);
    let sessions = opt("--sessions", 1);
    let gpu_layers = opt("--gpu-layers", 0);
    if a.iter().any(|x| x == "--threads") {
        rli_models::set_threads(opt("--threads", 0)).expect("--threads");
    }
    let mut engine = Engine::load(&a[1]).expect("load model");
    engine.model.precise = a.iter().any(|x| x == "--precise");
    engine.model.coarse_acts = a.iter().any(|x| x == "--coarse-acts");
    engine.model.fp4_acts = a.iter().any(|x| x == "--fp4-acts");
    match opt("--expert-slots", 0) {
        0 => rli_models::backend::attach(&mut engine.model, gpu_layers),
        slots => rli_models::backend::attach_experts(&mut engine.model, slots),
    }
    .expect("attach backend");
    if a.iter().any(|x| x == "--repack") {
        eprintln!("repacked: {} MiB", engine.model.repack() >> 20);
    }

    let text = engine.tokenizer.encode(TEXT, false, false);
    let start = engine.tokenizer.bos.unwrap_or(text[0]);
    // The start token and the `n` tokens of the text after those already used.
    let used = Cell::new(0);
    let next = |n: usize| -> Vec<u32> {
        let from = used.replace(used.get() + n);
        let tokens = text.iter().cycle().skip(from % text.len()).take(n);
        std::iter::once(start).chain(tokens.copied()).collect()
    };
    let ctx = pp.max(depth + tg) + 1;
    let m = &engine.model;
    let new_session = || -> Session { m.new_session(ctx) };

    let run_pp = || {
        let mut s = new_session();
        let prompt = next(pp);
        let t = Instant::now();
        m.forward_batch(&mut s, &prompt[..pp], true);
        pp as f64 / t.elapsed().as_secs_f64()
    };
    let run_shared = || {
        let tokens: Vec<_> = (0..sessions).map(|_| next(depth + tg)).collect();
        let mut open: Vec<_> = (0..sessions).map(|_| new_session()).collect();
        if depth > 0 {
            for (s, t) in open.iter_mut().zip(&tokens) {
                m.forward_batch(s, &t[..depth], false);
            }
        }
        let t = Instant::now();
        for i in depth..depth + tg {
            let lanes = open.iter_mut().zip(&tokens);
            let mut lanes: Vec<_> = lanes.map(|(s, t)| (s, &t[i..=i], 1)).collect();
            for logits in m.forward_many(&mut lanes) {
                black_box(argmax(&logits));
            }
        }
        (sessions * tg) as f64 / t.elapsed().as_secs_f64()
    };
    let run_tg = || {
        if sessions > 1 {
            return run_shared();
        }
        let mut s = new_session();
        let tokens = next(depth + tg);
        if depth > 0 {
            m.forward_batch(&mut s, &tokens[..depth], false);
        }
        let t = Instant::now();
        for &tok in &tokens[depth..depth + tg] {
            black_box(argmax(&m.forward(&mut s, tok, true).expect("logits")));
        }
        tg as f64 / t.elapsed().as_secs_f64()
    };

    let backend = m
        .accelerator()
        .map_or("cpu".to_string(), |(n, l)| format!("{n}, {l} layers"));
    let threads = rli_models::threads();
    println!(
        "model: {} | backend: {backend} | cpu threads: {threads} | precise: {}",
        engine.model_name, m.precise
    );
    let tg_name = if depth > 0 {
        format!("tg@d{depth} ")
    } else {
        "tg".into()
    };
    let tg_name = match sessions {
        1 => tg_name,
        n => format!("{n} sessions, {tg_name}"),
    };
    for (name, n, f) in [
        ("pp", pp, &run_pp as &dyn Fn() -> f64),
        (tg_name.as_str(), tg, &run_tg),
    ] {
        if n == 0 {
            continue;
        }
        f();
        let xs: Vec<f64> = (0..reps).map(|_| f()).collect();
        let (mean, sd) = stats(&xs);
        println!("{name}{n}: {mean:8.1} ± {sd:5.1} tok/s");
    }
}
