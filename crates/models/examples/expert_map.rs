//! Which experts an MoE model sends each token to, as one HTML page to step through.
//!
//! usage: expert_map <model.gguf> <questions.tsv> <out.html> [--max-tokens 48] [--threads N]
//!
//! The questions' first line names the groups to compare, such as two languages, separated by
//! tabs; every line after it is one question, asked in each group. Each is answered greedily on
//! the CPU, a token at a time, so that every layer routes every token (a prompt pass runs the
//! last layer for its last token only). The page holds the questions and replies.

use rli_models::sampler::Sampler;
use rli_models::{Engine, Message, SamplerConfig};
use serde_json::{Value, json};

const PAGE: &str = include_str!("expert_map.html");
/// What a token is part of.
const TEMPLATE: u8 = 0;
const QUESTION: u8 = 1;
const REPLY: u8 = 2;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let [model, questions, out, flags @ ..] = a.as_slice() else {
        return Err("usage: expert_map <model.gguf> <questions.tsv> <out.html> [--max-tokens N] [--threads N]".into());
    };
    let mut max_tokens = 48;
    for f in flags.chunks(2) {
        match f {
            [k, v] if k == "--max-tokens" => max_tokens = v.parse()?,
            [k, v] if k == "--threads" => rli_models::set_threads(v.parse()?)?,
            _ => return Err(format!("unknown or incomplete option {}", f[0]).into()),
        }
    }
    let text = std::fs::read_to_string(questions)?;
    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    let split = |l: &str| l.split('\t').map(str::to_owned).collect::<Vec<_>>();
    let groups = split(lines.next().ok_or("no questions")?);
    let rows: Vec<Vec<String>> = lines.map(split).collect();
    if let Some(i) = rows.iter().position(|r| r.len() != groups.len()) {
        return Err(format!("question {}: not one per group", i + 1).into());
    }

    let mut engine = Engine::load(model)?;
    let (experts, used) = (engine.model.cfg.n_expert, engine.model.cfg.n_expert_used);
    if experts == 0 {
        return Err("this model has no experts".into());
    }
    engine.model.trace = Some(Default::default());
    // The template's own tokens are those a chat with another question has too.
    let chat = |q: &str| engine.chat_tokens(&[Message::new("user", q)]);
    let empty = chat("");
    let mut layers = 0;
    let mut runs = Vec::new();
    for (q, row) in rows.iter().enumerate() {
        for (g, question) in row.iter().enumerate() {
            let prompt = chat(question);
            let same =
                |a: &mut dyn Iterator<Item = (&u32, &u32)>| a.take_while(|(a, b)| a == b).count();
            let head = same(&mut prompt.iter().zip(&empty));
            let tail = same(&mut prompt.iter().rev().zip(empty[head..].iter().rev()));
            let end = prompt.len() - tail;
            let mut kinds: Vec<u8> = (0..prompt.len())
                .map(|i| {
                    if (head..end).contains(&i) {
                        QUESTION
                    } else {
                        TEMPLATE
                    }
                })
                .collect();
            let mut ids = prompt;
            let mut session = engine.new_session(ids.len() + max_tokens);
            // The mild penalty Novaki is served with, without which greedy replies can loop.
            let mut sampler = Sampler::new(SamplerConfig {
                temperature: 0.0,
                repeat_penalty: 1.05,
                ..Default::default()
            });
            let mut i = 0;
            while i < ids.len() {
                // Logits every time: without them the last layer doesn't run.
                let logits = engine.model.forward(&mut session, ids[i], true);
                i += 1;
                if i == ids.len() && kinds.iter().filter(|k| **k == REPLY).count() < max_tokens {
                    let next = sampler.sample(&mut logits.ok_or("no logits")?, &ids);
                    if !engine.is_stop(next) {
                        ids.push(next);
                        kinds.push(REPLY);
                    }
                }
            }
            let trace = engine.model.take_trace();
            if trace.is_empty() || !trace.len().is_multiple_of(ids.len()) {
                return Err("the trace doesn't have every token".into());
            }
            layers = trace.len() / ids.len();
            // Per token and layer: each expert and its weight, then the margin, in hundredths;
            // -1 where there is no margin.
            let hundredths = |v: f32| (v * 100.0).round() as i64;
            let routes: Vec<i64> = trace
                .iter()
                .flat_map(|r| {
                    let chosen = r
                        .chosen
                        .iter()
                        .flat_map(|&(e, w)| [e as i64, hundredths(w)]);
                    chosen.chain([r.margin.map_or(-1, hundredths)])
                })
                .collect();
            let tokens: Vec<Value> = ids
                .iter()
                .zip(&kinds)
                .map(|(&id, k)| {
                    let mut bytes = Vec::new();
                    engine.tokenizer.decode_bytes(id, &mut bytes);
                    let text = match bytes.is_empty() {
                        true => engine.tokenizer.token_str(id).to_owned(),
                        false => String::from_utf8_lossy(&bytes).into_owned(),
                    };
                    json!([text, k])
                })
                .collect();
            eprintln!(
                "{} {}/{}: {} tokens",
                groups[g],
                q + 1,
                rows.len(),
                ids.len()
            );
            runs.push(
                json!({"group": g, "question": q, "title": question, "tokens": tokens,
                "routes": routes}),
            );
        }
    }
    let data = json!({"model": engine.model_name, "layers": layers, "experts": experts,
        "used": used, "groups": groups, "runs": runs});
    // In a JSON script element only `<` could end it early.
    let data = data.to_string().replace('<', "\\u003c");
    std::fs::write(out, PAGE.replace("@@DATA@@", &data))?;
    println!("{out}");
    Ok(())
}
