//! Scores a model the same way whatever its tokenizer, for comparing models across
//! architectures (greedy, no sampling). On the CPU, or every layer on the GPU with
//! `RLI_GPU=1` in the environment; `RLI_PRECISE=1` keeps activations in f32 (`Model::precise`).
//!
//! usage: score bpb <model.gguf> <docs.jsonl>...
//!        score mc <model.gguf> <evals-dir> <task,...> [limit]
//!        score probe <model.gguf> <probe.jsonl>
//!
//! `bpb`: bits per UTF-8 byte of each file's `{"text": ...}` documents. Each document starts
//! after an end-of-text token and is scored whole, in windows of the model's context with half
//! of it carried over as context, so tokenizers with different bytes per token compare.
//!
//! `mc`: zero-shot multiple choice with lm-evaluation-harness prompts and metrics, as
//! minimal-llm's `minigpt-pure eval` scores them: each choice by the summed log-likelihood of
//! its continuation (acc) and by that per byte (acc_norm); LAMBADA by whether greedy decoding
//! gives the last word, and its perplexity. Task directories hold pages of the Hugging Face
//! rows API. `limit` keeps the first rows of each task.
//!
//! `probe`: closed-book short answers. Each line `{"id", "category", "question", "answers"}`
//! is prompted as "Question: ...\nAnswer:" after an end-of-text token, decoded greedily to the
//! end of the line (at most 24 tokens), and passes when the reply contains an answer (case
//! ignored).

use rli_models::{Model, tokenizer::Tokenizer};
use serde_json::Value;
use std::time::Instant;

type Res<T> = Result<T, Box<dyn std::error::Error>>;

/// log p(target) for each row of `logits` (`targets.len()` rows).
fn logprobs(logits: &[f32], targets: &[u32], vocab: usize) -> Vec<f64> {
    use rayon::prelude::*;
    logits
        .par_chunks_exact(vocab)
        .zip(targets.par_iter())
        .map(|(row, &t)| {
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let z: f64 = row.iter().map(|&x| (x as f64 - max).exp()).sum();
            row[t as usize] as f64 - max - z.ln()
        })
        .collect()
}

fn argmax(row: &[f32]) -> u32 {
    (0..row.len())
        .max_by(|&a, &b| row[a].total_cmp(&row[b]))
        .unwrap_or(0) as u32
}

struct Ctx {
    m: Model,
    tok: Tokenizer,
    eos: u32,
    vocab: usize,
    window: usize,
}

impl Ctx {
    fn load(path: &str) -> Res<Ctx> {
        let g = rli_gguf::Gguf::open(path)?;
        let tok = Tokenizer::from_gguf(&g)?;
        let mut m = Model::load(g)?;
        // Before a GPU is attached, which sizes its caches by it.
        m.precise = std::env::var_os("RLI_PRECISE").is_some_and(|v| v == "1");
        if std::env::var_os("RLI_GPU").is_some_and(|v| v == "1") {
            rli_models::backend::attach(&mut m, usize::MAX).map_err(|e| e.0)?;
        }
        let eos = tok.eos.ok_or("model has no end-of-text token")?;
        let (vocab, window) = (m.n_vocab(), m.cfg.n_ctx_train.min(2048));
        Ok(Ctx {
            m,
            tok,
            eos,
            vocab,
            window,
        })
    }

    fn encode(&self, text: &str) -> Vec<u32> {
        self.tok.encode(text, false, true)
    }

    /// log p of `seq[k..]` given `seq[..k]`, in one pass (`seq` fits the window).
    fn continuation(&self, seq: &[u32], k: usize) -> (Vec<f64>, bool) {
        let mut s = self.m.new_session(seq.len());
        let rows = seq.len() - k;
        let logits = self
            .m
            .forward_rows(&mut s, &seq[..seq.len() - 1], rows)
            .expect("logits");
        let greedy = logits
            .chunks_exact(self.vocab)
            .zip(&seq[k..])
            .all(|(r, &t)| argmax(r) == t);
        (logprobs(&logits, &seq[k..], self.vocab), greedy)
    }
}

fn bpb(c: &Ctx, files: &[String]) -> Res<()> {
    println!(
        "| source | docs | bytes | tokens | bytes/token | bits/byte |\n|---|---:|---:|---:|---:|---:|"
    );
    let half = c.window / 2;
    for f in files {
        let t0 = Instant::now();
        let (mut nats, mut bytes, mut tokens, mut docs) = (0.0, 0usize, 0usize, 0usize);
        for line in std::fs::read_to_string(f)?.lines() {
            let v: Value = serde_json::from_str(line)?;
            let text = v["text"].as_str().ok_or("a line without text")?;
            let mut seq = vec![c.eos];
            seq.extend(c.encode(text));
            // Windows of at most `window` tokens; each after the first restarts `half` tokens
            // back, so every scored token has at least that much context.
            let mut next = 1;
            while next < seq.len() {
                let start = if next == 1 { 0 } else { next - half };
                let end = (start + c.window).min(seq.len());
                let (lp, _) = c.continuation(&seq[start..end], next - start);
                nats -= lp.iter().sum::<f64>();
                next = end;
            }
            bytes += text.len();
            tokens += seq.len() - 1;
            docs += 1;
        }
        let name = std::path::Path::new(f)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(f);
        println!(
            "| {name} | {docs} | {bytes} | {tokens} | {:.3} | {:.4} |",
            bytes as f64 / tokens as f64,
            nats / std::f64::consts::LN_2 / bytes as f64
        );
        eprintln!("{name}: {:.0} s", t0.elapsed().as_secs_f64());
    }
    Ok(())
}

/// HellaSwag's text cleanup (lm-eval `preprocess`): WikiHow markup out, double spaces in.
fn hs_clean(t: &str) -> String {
    let t = t.trim().replace(" [title]", ". ");
    let mut out = String::new();
    let mut depth = 0;
    for ch in t.chars() {
        match ch {
            '[' => depth += 1,
            ']' if depth > 0 => depth -= 1,
            _ if depth == 0 => out.push(ch),
            _ => {}
        }
    }
    out.replace("  ", " ")
}

fn capitalize(t: &str) -> String {
    let mut ch = t.chars();
    ch.next()
        .map(|f| f.to_uppercase().chain(ch).collect())
        .unwrap_or_default()
}

/// (context, continuation) per choice, and the right choice.
type Item = (Vec<(String, String)>, usize);

fn items(task: &str, dir: &str) -> Res<Vec<Item>> {
    let mut pages: Vec<_> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .collect();
    pages.sort();
    let mut out = Vec::new();
    for p in pages {
        let page: Value = serde_json::from_str(&std::fs::read_to_string(&p)?)?;
        for r in page["rows"].as_array().ok_or("a page without rows")? {
            let r = &r["row"];
            let s = |k: &str| r[k].as_str().ok_or_else(|| format!("{task}: no {k}"));
            let idx = |k: &str| -> Res<usize> {
                match &r[k] {
                    Value::Number(n) => Ok(n.as_u64().ok_or("bad label")? as usize),
                    Value::String(x) => Ok(x.trim().parse()?),
                    _ => Err(format!("{task}: no {k}").into()),
                }
            };
            let qa = |q: &str| format!("Question: {q}\nAnswer:");
            out.push(match task {
                "hellaswag" => {
                    let ctx = hs_clean(&format!(
                        "{}: {} {}",
                        s("activity_label")?,
                        s("ctx_a")?,
                        capitalize(s("ctx_b")?)
                    ));
                    let ends = r["endings"].as_array().ok_or("hellaswag: no endings")?;
                    let ch = ends
                        .iter()
                        .map(|e| {
                            Ok((
                                ctx.clone(),
                                format!(" {}", hs_clean(e.as_str().ok_or("ending")?)),
                            ))
                        })
                        .collect::<Res<_>>()?;
                    (ch, idx("label")?)
                }
                "arc_easy" | "arc_challenge" => {
                    let (texts, labels) = (
                        r["choices"]["text"].as_array().ok_or("arc text")?,
                        r["choices"]["label"].as_array().ok_or("arc label")?,
                    );
                    let ctx = qa(s("question")?);
                    let key = s("answerKey")?;
                    let ch = texts
                        .iter()
                        .map(|t| Ok((ctx.clone(), format!(" {}", t.as_str().ok_or("arc choice")?))))
                        .collect::<Res<_>>()?;
                    (
                        ch,
                        labels
                            .iter()
                            .position(|l| l.as_str() == Some(key))
                            .ok_or("arc: answerKey not among labels")?,
                    )
                }
                "piqa" => {
                    let ctx = qa(s("goal")?);
                    (
                        vec![
                            (ctx.clone(), format!(" {}", s("sol1")?)),
                            (ctx, format!(" {}", s("sol2")?)),
                        ],
                        idx("label")?,
                    )
                }
                "winogrande" => {
                    let sent = s("sentence")?;
                    let blank = sent.find('_').ok_or("winogrande: no blank")?;
                    let rest = format!(" {}", sent[blank + 1..].trim());
                    let ch = ["option1", "option2"]
                        .iter()
                        .map(|o| Ok((format!("{}{}", &sent[..blank], s(o)?), rest.clone())))
                        .collect::<Res<_>>()?;
                    (ch, idx("answer")? - 1)
                }
                "lambada" => {
                    let t = s("text")?;
                    let cut = t.rfind(' ').ok_or("lambada: one word")?;
                    (vec![(t[..cut].to_string(), t[cut..].to_string())], 0)
                }
                other => return Err(format!("unknown task {other}").into()),
            });
        }
    }
    Ok(out)
}

fn mc(c: &Ctx, dir: &str, tasks: &str, limit: usize) -> Res<()> {
    println!("| task | n | acc | acc_norm | other |\n|---|---:|---:|---:|---|");
    for task in tasks.split(',') {
        let t0 = Instant::now();
        let mut its = items(task, &format!("{dir}/{task}"))?;
        if limit > 0 {
            its.truncate(limit);
        }
        let (mut acc, mut norm, mut greedy, mut nll) = (0.0, 0.0, 0.0, 0.0);
        for (choices, gold) in &its {
            let mut ll = Vec::new();
            for (ctx, cont) in choices {
                // The continuation is what follows the shared prefix of tokenize(context) and
                // tokenize(context + continuation): scored as the full text tokenizes.
                let mut full = vec![c.eos];
                full.extend(c.encode(&format!("{ctx}{cont}")));
                let mut head = vec![c.eos];
                head.extend(c.encode(ctx));
                let k = full
                    .iter()
                    .zip(&head)
                    .take_while(|(a, b)| a == b)
                    .count()
                    .min(full.len() - 1);
                // Too long: drop context from the left, keeping at least one token of it.
                let drop = full.len().saturating_sub(c.window).min(k - 1);
                let (lp, g) = c.continuation(&full[drop..], k - drop);
                ll.push((lp.iter().sum::<f64>(), cont.len() as f64, g));
            }
            let best = |f: &dyn Fn(usize) -> f64| {
                (0..ll.len())
                    .max_by(|&a, &b| f(a).total_cmp(&f(b)))
                    .unwrap_or(0)
            };
            acc += f64::from(u8::from(best(&|i| ll[i].0) == *gold));
            norm += f64::from(u8::from(best(&|i| ll[i].0 / ll[i].1) == *gold));
            greedy += f64::from(u8::from(ll[0].2));
            nll -= ll[0].0;
        }
        let (n, secs) = (its.len() as f64, t0.elapsed().as_secs_f64());
        if task == "lambada" {
            println!(
                "| {task} | {n} | {:.4} | — | perplexity {:.2} ({secs:.0} s) |",
                greedy / n,
                (nll / n).exp()
            );
        } else {
            println!(
                "| {task} | {n} | {:.4} | {:.4} | ({secs:.0} s) |",
                acc / n,
                norm / n
            );
        }
    }
    Ok(())
}

fn probe(c: &Ctx, path: &str) -> Res<()> {
    let (mut pass, mut n) = (0, 0);
    let mut by_cat: Vec<(String, usize, usize)> = Vec::new();
    for line in std::fs::read_to_string(path)?.lines() {
        let v: Value = serde_json::from_str(line)?;
        let q = v["question"].as_str().ok_or("no question")?;
        let cat = v["category"].as_str().unwrap_or("").to_string();
        let answers: Vec<String> = v["answers"]
            .as_array()
            .ok_or("no answers")?
            .iter()
            .filter_map(|a| a.as_str())
            .map(str::to_lowercase)
            .collect();
        let prompt = format!("Question: {q}\nAnswer:");
        let mut s = c.m.new_session(c.window);
        // After an end-of-text token, as `bpb` and `mc` start, and minimal-llm's references.
        let mut ids = vec![c.eos];
        ids.extend(c.encode(&prompt));
        let mut logits = c.m.forward_rows(&mut s, &ids, 1).expect("logits");
        let start = ids.len();
        let mut reply = String::new();
        for _ in 0..24 {
            let t = argmax(&logits);
            if t == c.eos {
                break;
            }
            ids.push(t);
            reply = c.tok.decode(&ids[start..]);
            if reply.contains('\n') {
                break;
            }
            logits = c.m.forward_rows(&mut s, &[t], 1).expect("logits");
        }
        let reply = reply.lines().next().unwrap_or("").trim().to_string();
        let ok = answers.iter().any(|a| reply.to_lowercase().contains(a));
        pass += usize::from(ok);
        n += 1;
        match by_cat.iter_mut().find(|x| x.0 == cat) {
            Some(x) => {
                x.1 += usize::from(ok);
                x.2 += 1;
            }
            None => by_cat.push((cat, usize::from(ok), 1)),
        }
        println!(
            "{}\t{}\t{}",
            v["id"].as_str().unwrap_or(""),
            u8::from(ok),
            reply.replace('\t', " ")
        );
    }
    for (cat, p, t) in &by_cat {
        println!("# {cat}: {p}/{t}");
    }
    println!(
        "# total: {pass}/{n} ({:.1}%)",
        100.0 * pass as f64 / n as f64
    );
    Ok(())
}

fn main() -> Res<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    match a.iter().map(String::as_str).collect::<Vec<_>>().as_slice() {
        ["bpb", model, files @ ..] if !files.is_empty() => bpb(&Ctx::load(model)?, &a[2..]),
        ["mc", model, dir, tasks] => mc(&Ctx::load(model)?, dir, tasks, 0),
        ["mc", model, dir, tasks, limit] => mc(&Ctx::load(model)?, dir, tasks, limit.parse()?),
        ["probe", model, path] => probe(&Ctx::load(model)?, path),
        _ => Err("usage: score bpb <model.gguf> <docs.jsonl>... | score mc <model.gguf> <evals-dir> <task,...> [limit] | score probe <model.gguf> <probe.jsonl>".into()),
    }
}
