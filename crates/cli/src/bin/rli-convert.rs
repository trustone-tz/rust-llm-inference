//! `rli-convert`: a Hugging Face GPT-NeoX checkpoint (Pythia) as a GGUF rli can load.

use rli_core::GgmlType;
use rli_gguf::{Value, writer::Writer};
use serde_json::Value as Json;
use std::{collections::HashMap, process::ExitCode};

const USAGE: &str = "\
usage: rli-convert <hf-dir> <out.gguf> [f16|f32]
       rli-convert --tokenizer <tokenizer.json> <pre> <out.gguf>

Reads config.json, tokenizer.json and model.safetensors from <hf-dir> (a GPTNeoXForCausalLM:
Pythia) and writes a GGUF with architecture `gptneox`. Weight matrices are stored as f16 (the
default) or f32; norms and biases as f32. The fused query-key-value projection is split into
separate q, k and v tensors, so the file is rli's own layout, not llama.cpp's.

--tokenizer writes only the tokenizer of a byte-level BPE tokenizer.json (GPT-2 and the like),
with llama.cpp's pre-tokenizer name <pre> (gpt-2, llama-bpe, qwen2, ...), for tokenizer tools.
";

type Res<T> = Result<T, String>;

/// Tensors by name: shape and values.
type Tensors = HashMap<String, (Vec<usize>, Vec<f32>)>;

/// The tensors of a `.safetensors` file: name -> (shape, f32 values).
fn safetensors(path: &str) -> Res<Tensors> {
    let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    let n = u64::from_le_bytes(bytes[..8].try_into().map_err(|_| "short file")?) as usize;
    let header: Json =
        serde_json::from_slice(&bytes[8..8 + n]).map_err(|e| format!("{path}: {e}"))?;
    let data = &bytes[8 + n..];
    let mut out = HashMap::new();
    for (name, t) in header.as_object().ok_or("header is not an object")? {
        if name == "__metadata__" {
            continue;
        }
        let shape: Vec<usize> = t["shape"]
            .as_array()
            .ok_or(format!("{name}: no shape"))?
            .iter()
            .map(|d| {
                d.as_u64()
                    .map(|d| d as usize)
                    .ok_or(format!("{name}: bad shape"))
            })
            .collect::<Res<_>>()?;
        let off = &t["data_offsets"];
        let (a, b) = (
            off[0].as_u64().ok_or(format!("{name}: no offsets"))? as usize,
            off[1].as_u64().ok_or(format!("{name}: no offsets"))? as usize,
        );
        let raw = &data[a..b];
        let vals: Vec<f32> = match t["dtype"].as_str() {
            Some("F32") => raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect(),
            Some("F16") => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| rli_core::half::f16_to_f32(u16::from_le_bytes(*c)))
                .collect(),
            // Pythia's attention mask buffers.
            Some("BOOL" | "U8") => continue,
            other => return Err(format!("{name}: unsupported dtype {other:?}")),
        };
        if vals.len() != shape.iter().product::<usize>() {
            return Err(format!("{name}: {} values for shape {shape:?}", vals.len()));
        }
        out.insert(name.clone(), (shape, vals));
    }
    Ok(out)
}

/// Splits GPT-NeoX's fused projection, whose rows are per head [q; k; v] of `hd` rows each,
/// into the q, k and v rows (each `heads * hd` rows of `cols`). A bias is `cols == 1`.
fn split_qkv(w: &[f32], heads: usize, hd: usize, cols: usize) -> [Vec<f32>; 3] {
    let mut out: [Vec<f32>; 3] = Default::default();
    for h in 0..heads {
        for (part, o) in out.iter_mut().enumerate() {
            let start = (h * 3 + part) * hd * cols;
            o.extend_from_slice(&w[start..start + hd * cols]);
        }
    }
    out
}

/// Writes a byte-level BPE `tokenizer.json` as GGUF tokenizer metadata, with llama.cpp's
/// pre-tokenizer name `pre`. `rows` pads the vocabulary to the embedding's rows; without it
/// the vocabulary ends at its highest id.
fn tokenizer(w: &mut Writer, tok: &Json, rows: Option<usize>, pre: &str) -> Res<()> {
    // Tokenizer: byte-level BPE. Added tokens are special (control) or user-defined (NeoX's
    // runs of spaces, matched before BPE as Hugging Face does); rows past the vocabulary
    // (the embedding is padded to a multiple of 128) are unused.
    let rows = match rows {
        Some(r) => r,
        None => {
            let ids = tok["model"]["vocab"]
                .as_object()
                .ok_or("tokenizer.json: no vocab")?
                .values();
            let added = tok["added_tokens"]
                .as_array()
                .ok_or("tokenizer.json: no added_tokens")?
                .iter()
                .map(|t| &t["id"]);
            ids.chain(added)
                .filter_map(Json::as_u64)
                .max()
                .ok_or("tokenizer.json: empty vocab")? as usize
                + 1
        }
    };
    let mut tokens: Vec<Option<(String, i32)>> = vec![None; rows];
    for (s, id) in tok["model"]["vocab"]
        .as_object()
        .ok_or("tokenizer.json: no vocab")?
    {
        let id = id.as_u64().ok_or("tokenizer.json: bad id")? as usize;
        *tokens
            .get_mut(id)
            .ok_or(format!("token id {id} past {rows} rows"))? = Some((s.clone(), 1));
    }
    for at in tok["added_tokens"]
        .as_array()
        .ok_or("tokenizer.json: no added_tokens")?
    {
        let id = at["id"].as_u64().ok_or("added token without id")? as usize;
        let ty = if at["special"] == true { 3 } else { 4 };
        let s = at["content"]
            .as_str()
            .ok_or("added token without content")?
            .to_string();
        *tokens
            .get_mut(id)
            .ok_or(format!("token id {id} past {rows} rows"))? = Some((s, ty));
    }
    let (strs, types): (Vec<_>, Vec<_>) = tokens
        .into_iter()
        .enumerate()
        .map(|(i, t)| t.unwrap_or_else(|| (format!("<|unused_{i}|>"), 5)))
        .map(|(s, ty)| (Value::String(s), Value::I32(ty)))
        .unzip();
    let merges: Vec<Value> = tok["model"]["merges"]
        .as_array()
        .ok_or("tokenizer.json: no merges")?
        .iter()
        .map(|m| match m {
            Json::String(s) => Ok(Value::String(s.clone())),
            Json::Array(p) => Ok(Value::String(format!(
                "{} {}",
                p[0].as_str().unwrap_or(""),
                p[1].as_str().unwrap_or("")
            ))),
            _ => Err("tokenizer.json: bad merge".to_string()),
        })
        .collect::<Res<_>>()?;
    let eos = tok["added_tokens"]
        .as_array()
        .and_then(|a| a.iter().find(|t| t["content"] == "<|endoftext|>"))
        .and_then(|t| t["id"].as_u64())
        .ok_or("tokenizer.json: no <|endoftext|>")?;
    w.kv("tokenizer.ggml.model", Value::String("gpt2".into()))
        .kv("tokenizer.ggml.pre", Value::String(pre.into()))
        .kv("tokenizer.ggml.tokens", Value::Array(strs))
        .kv("tokenizer.ggml.token_type", Value::Array(types))
        .kv("tokenizer.ggml.merges", Value::Array(merges))
        .kv("tokenizer.ggml.bos_token_id", Value::U32(eos as u32))
        .kv("tokenizer.ggml.eos_token_id", Value::U32(eos as u32))
        .kv("tokenizer.ggml.add_bos_token", Value::Bool(false));
    Ok(())
}

fn convert(dir: &str, out: &str, half: bool) -> Res<()> {
    let read_json = |f: &str| -> Res<Json> {
        let p = format!("{dir}/{f}");
        serde_json::from_str(&std::fs::read_to_string(&p).map_err(|e| format!("{p}: {e}"))?)
            .map_err(|e| format!("{p}: {e}"))
    };
    let cfg = read_json("config.json")?;
    if cfg["model_type"] != "gpt_neox" {
        return Err(format!("model_type {} is not gpt_neox", cfg["model_type"]));
    }
    let num = |k: &str| {
        cfg[k]
            .as_u64()
            .map(|v| v as usize)
            .ok_or(format!("config.json: no {k}"))
    };
    let (d, layers, heads, ff, ctx) = (
        num("hidden_size")?,
        num("num_hidden_layers")?,
        num("num_attention_heads")?,
        num("intermediate_size")?,
        num("max_position_embeddings")?,
    );
    if cfg["use_parallel_residual"] != true || cfg["hidden_act"] != "gelu" {
        return Err("only the parallel-residual, exact-GELU GPT-NeoX (Pythia) is supported".into());
    }
    let hd = d / heads;
    let rot = (hd as f64 * cfg["rotary_pct"].as_f64().unwrap_or(1.0)) as usize;
    let eps = cfg["layer_norm_eps"].as_f64().unwrap_or(1e-5) as f32;
    let theta = cfg["rotary_emb_base"].as_f64().unwrap_or(10000.0) as f32;

    let mut t = safetensors(&format!("{dir}/model.safetensors"))?;
    let mut take = |name: &str| {
        t.remove(name)
            .ok_or(format!("model.safetensors: no {name}"))
    };
    let mut w = Writer::new();
    let a = |k: &str| format!("gptneox.{k}");
    w.kv("general.architecture", Value::String("gptneox".into()))
        .kv(
            "general.name",
            Value::String(
                dir.trim_end_matches('/')
                    .rsplit('/')
                    .next()
                    .unwrap_or("gptneox")
                    .into(),
            ),
        )
        .kv(&a("context_length"), Value::U32(ctx as u32))
        .kv(&a("embedding_length"), Value::U32(d as u32))
        .kv(&a("block_count"), Value::U32(layers as u32))
        .kv(&a("feed_forward_length"), Value::U32(ff as u32))
        .kv(&a("attention.head_count"), Value::U32(heads as u32))
        .kv(&a("attention.layer_norm_epsilon"), Value::F32(eps))
        .kv(&a("rope.dimension_count"), Value::U32(rot as u32))
        .kv(&a("rope.freq_base"), Value::F32(theta));

    let tok = read_json("tokenizer.json")?;
    let n_vocab = take("gpt_neox.embed_in.weight")?;
    let rows = n_vocab.0[0];
    tokenizer(&mut w, &tok, Some(rows), "gpt-2")?;

    let mat = |w: &mut Writer, name: &str, rows: usize, cols: usize, v: &[f32]| {
        assert_eq!(v.len(), rows * cols, "{name}");
        let dims = [cols as u64, rows as u64];
        if half {
            let bytes = v
                .iter()
                .flat_map(|&x| rli_core::half::f32_to_f16(x).to_le_bytes())
                .collect();
            w.tensor(name, &dims, GgmlType::F16, bytes);
        } else {
            w.tensor_f32(name, &dims, v);
        }
    };
    let vec = |w: &mut Writer, name: &str, v: &[f32]| {
        w.tensor_f32(name, &[v.len() as u64], v);
    };
    mat(&mut w, "token_embd.weight", rows, d, &n_vocab.1);
    let out_w = take("embed_out.weight")?;
    mat(&mut w, "output.weight", out_w.0[0], d, &out_w.1);
    vec(
        &mut w,
        "output_norm.weight",
        &take("gpt_neox.final_layer_norm.weight")?.1,
    );
    vec(
        &mut w,
        "output_norm.bias",
        &take("gpt_neox.final_layer_norm.bias")?.1,
    );
    for l in 0..layers {
        let hf = |s: &str| format!("gpt_neox.layers.{l}.{s}");
        let g = |s: &str| format!("blk.{l}.{s}");
        for (from, to) in [
            ("input_layernorm", "attn_norm"),
            ("post_attention_layernorm", "ffn_norm"),
        ] {
            vec(
                &mut w,
                &g(&format!("{to}.weight")),
                &take(&hf(&format!("{from}.weight")))?.1,
            );
            vec(
                &mut w,
                &g(&format!("{to}.bias")),
                &take(&hf(&format!("{from}.bias")))?.1,
            );
        }
        let qkv = take(&hf("attention.query_key_value.weight"))?.1;
        let qkv_b = take(&hf("attention.query_key_value.bias"))?.1;
        let [q, k, v] = split_qkv(&qkv, heads, hd, d);
        let [qb, kb, vb] = split_qkv(&qkv_b, heads, hd, 1);
        for (n, m, b) in [("attn_q", q, qb), ("attn_k", k, kb), ("attn_v", v, vb)] {
            mat(&mut w, &g(&format!("{n}.weight")), d, d, &m);
            vec(&mut w, &g(&format!("{n}.bias")), &b);
        }
        mat(
            &mut w,
            &g("attn_output.weight"),
            d,
            d,
            &take(&hf("attention.dense.weight"))?.1,
        );
        vec(
            &mut w,
            &g("attn_output.bias"),
            &take(&hf("attention.dense.bias"))?.1,
        );
        mat(
            &mut w,
            &g("ffn_up.weight"),
            ff,
            d,
            &take(&hf("mlp.dense_h_to_4h.weight"))?.1,
        );
        vec(
            &mut w,
            &g("ffn_up.bias"),
            &take(&hf("mlp.dense_h_to_4h.bias"))?.1,
        );
        mat(
            &mut w,
            &g("ffn_down.weight"),
            d,
            ff,
            &take(&hf("mlp.dense_4h_to_h.weight"))?.1,
        );
        vec(
            &mut w,
            &g("ffn_down.bias"),
            &take(&hf("mlp.dense_4h_to_h.bias"))?.1,
        );
    }
    // What is left is the rotary frequencies, which rli derives from the config.
    let left: Vec<_> = t
        .keys()
        .filter(|k| !k.ends_with("rotary_emb.inv_freq"))
        .collect();
    if !left.is_empty() {
        return Err(format!("unconverted tensors: {left:?}"));
    }
    w.write(out).map_err(|e| format!("{out}: {e}"))
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let [flag, json, pre, out] = args.as_slice()
        && flag == "--tokenizer"
    {
        let r = std::fs::read_to_string(json)
            .map_err(|e| format!("{json}: {e}"))
            .and_then(|t| serde_json::from_str::<Json>(&t).map_err(|e| format!("{json}: {e}")))
            .and_then(|tok| {
                let mut w = Writer::new();
                tokenizer(&mut w, &tok, None, pre)?;
                w.write(out).map_err(|e| format!("{out}: {e}"))
            });
        return match r {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("rli-convert: {e}");
                ExitCode::FAILURE
            }
        };
    }
    let (dir, out, half) = match args.as_slice() {
        [d, o] => (d, o, true),
        [d, o, t] if t == "f16" || t == "f32" => (d, o, t == "f16"),
        _ => {
            eprint!("{USAGE}");
            return ExitCode::from(2);
        }
    };
    match convert(dir, out, half) {
        Ok(()) => {
            eprintln!("{out}: written");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("rli-convert: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::split_qkv;

    #[test]
    fn fused_qkv_rows_split_per_head() {
        // Two heads of two rows, one column: rows are h0 q,q k,k v,v then h1 q,q k,k v,v.
        let w: Vec<f32> = (0..12).map(|x| x as f32).collect();
        let [q, k, v] = split_qkv(&w, 2, 2, 1);
        assert_eq!(q, [0.0, 1.0, 6.0, 7.0]);
        assert_eq!(k, [2.0, 3.0, 8.0, 9.0]);
        assert_eq!(v, [4.0, 5.0, 10.0, 11.0]);
    }
}
