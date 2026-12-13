//! GPT-NeoX (GGUF `gptneox`, Pythia): a small random f32 model's logits at every prompt
//! position against a direct transcription of Hugging Face's `GPTNeoXForCausalLM` forward
//! pass (parallel residual, LayerNorm with biases, biases on every projection, rotate-half
//! rotary embedding on the first `ROT` dims of each head, exact GELU). A trained checkpoint was
//! checked end to end in minimal-llm (`reports/pythia_comparison.md`).

use rli_core::ops::gelu;
use rli_gguf::writer::Writer;
use rli_gguf::{Gguf, Value};
use rli_models::Model;

const D: usize = 64;
const HEADS: usize = 4;
const HD: usize = D / HEADS;
const ROT: usize = 4;
const FF: usize = 96;
const LAYERS: usize = 2;
const VOCAB: usize = 64;
const EPS: f32 = 1e-5;

struct Rng(u32);
impl Rng {
    fn vec(&mut self, n: usize, scale: f32, offset: f32) -> Vec<f32> {
        (0..n)
            .map(|_| {
                self.0 ^= self.0 << 13;
                self.0 ^= self.0 >> 17;
                self.0 ^= self.0 << 5;
                ((self.0 % 2001) as f32 / 1000.0 - 1.0) * scale + offset
            })
            .collect()
    }
}

/// Row-major matrix: `rows` vectors of `cols`.
struct Mat {
    rows: usize,
    cols: usize,
    w: Vec<f32>,
}

impl Mat {
    fn mul(&self, x: &[f32]) -> Vec<f32> {
        (0..self.rows)
            .map(|r| {
                self.w[r * self.cols..(r + 1) * self.cols]
                    .iter()
                    .zip(x)
                    .map(|(a, b)| a * b)
                    .sum()
            })
            .collect()
    }
}

struct LayerW {
    ln1: (Vec<f32>, Vec<f32>),
    ln2: (Vec<f32>, Vec<f32>),
    q: (Mat, Vec<f32>),
    k: (Mat, Vec<f32>),
    v: (Mat, Vec<f32>),
    o: (Mat, Vec<f32>),
    up: (Mat, Vec<f32>),
    down: (Mat, Vec<f32>),
}

struct Weights {
    embd: Mat,
    out: Mat,
    lnf: (Vec<f32>, Vec<f32>),
    layers: Vec<LayerW>,
}

fn weights() -> Weights {
    let mut r = Rng(0x2545_f491);
    let mut mat = |rows, cols| Mat {
        rows,
        cols,
        w: r.vec(rows * cols, 0.3, 0.0),
    };
    let (embd, out) = (mat(VOCAB, D), mat(VOCAB, D));
    let layers_m: Vec<_> = (0..LAYERS)
        .map(|_| {
            [
                mat(D, D),
                mat(D, D),
                mat(D, D),
                mat(D, D),
                mat(FF, D),
                mat(D, FF),
            ]
        })
        .collect();
    let mut r2 = Rng(0x9e37_79b9);
    let mut ln = || (r2.vec(D, 0.5, 1.0), r2.vec(D, 0.2, 0.0));
    let lnf = ln();
    let mut r3 = Rng(0x1234_5678);
    let layers = layers_m
        .into_iter()
        .map(|[q, k, v, o, up, down]| LayerW {
            ln1: ln(),
            ln2: ln(),
            q: (q, r3.vec(D, 0.2, 0.0)),
            k: (k, r3.vec(D, 0.2, 0.0)),
            v: (v, r3.vec(D, 0.2, 0.0)),
            o: (o, r3.vec(D, 0.2, 0.0)),
            up: (up, r3.vec(FF, 0.2, 0.0)),
            down: (down, r3.vec(D, 0.2, 0.0)),
        })
        .collect();
    Weights {
        embd,
        out,
        lnf,
        layers,
    }
}

fn write(w: &Weights) -> std::path::PathBuf {
    let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("gptneox.gguf");
    let mut g = Writer::new();
    let key = |k: &str| format!("gptneox.{k}");
    let tokens = (0..VOCAB).map(|i| Value::String(format!("t{i}"))).collect();
    let merges = vec![Value::String("t 1".into())];
    g.kv("general.architecture", Value::String("gptneox".into()))
        .kv("tokenizer.ggml.model", Value::String("gpt2".into()))
        .kv("tokenizer.ggml.tokens", Value::Array(tokens))
        .kv("tokenizer.ggml.merges", Value::Array(merges))
        .kv(&key("block_count"), Value::U32(LAYERS as u32))
        .kv(&key("context_length"), Value::U32(256))
        .kv(&key("embedding_length"), Value::U32(D as u32))
        .kv(&key("feed_forward_length"), Value::U32(FF as u32))
        .kv(&key("attention.head_count"), Value::U32(HEADS as u32))
        .kv(&key("attention.layer_norm_epsilon"), Value::F32(EPS))
        .kv(&key("rope.dimension_count"), Value::U32(ROT as u32))
        .kv(&key("rope.freq_base"), Value::F32(10000.0));
    let mat = |g: &mut Writer, name: &str, m: &Mat| {
        g.tensor_f32(name, &[m.cols as u64, m.rows as u64], &m.w);
    };
    let vec = |g: &mut Writer, name: &str, v: &[f32]| {
        g.tensor_f32(name, &[v.len() as u64], v);
    };
    mat(&mut g, "token_embd.weight", &w.embd);
    mat(&mut g, "output.weight", &w.out);
    vec(&mut g, "output_norm.weight", &w.lnf.0);
    vec(&mut g, "output_norm.bias", &w.lnf.1);
    for (l, lw) in w.layers.iter().enumerate() {
        let n = |s: &str| format!("blk.{l}.{s}");
        vec(&mut g, &n("attn_norm.weight"), &lw.ln1.0);
        vec(&mut g, &n("attn_norm.bias"), &lw.ln1.1);
        vec(&mut g, &n("ffn_norm.weight"), &lw.ln2.0);
        vec(&mut g, &n("ffn_norm.bias"), &lw.ln2.1);
        for (name, (m, b)) in [
            ("attn_q", &lw.q),
            ("attn_k", &lw.k),
            ("attn_v", &lw.v),
            ("attn_output", &lw.o),
            ("ffn_up", &lw.up),
            ("ffn_down", &lw.down),
        ] {
            mat(&mut g, &n(&format!("{name}.weight")), m);
            vec(&mut g, &n(&format!("{name}.bias")), b);
        }
    }
    g.write(&path).expect("write model");
    path
}

fn layernorm(x: &[f32], (w, b): &(Vec<f32>, Vec<f32>)) -> Vec<f32> {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / n;
    x.iter()
        .zip(w)
        .zip(b)
        .map(|((v, w), b)| (v - mean) / (var + EPS).sqrt() * w + b)
        .collect()
}

fn affine((m, b): &(Mat, Vec<f32>), x: &[f32]) -> Vec<f32> {
    m.mul(x).iter().zip(b).map(|(y, b)| y + b).collect()
}

/// HF's rotary: per head, dims `i` and `i + ROT/2` (i < ROT/2) rotate by `pos · θ^(-2i/ROT)`.
fn rotate(x: &mut [f32], pos: usize) {
    for h in x.as_chunks_mut::<HD>().0 {
        for i in 0..ROT / 2 {
            let a = pos as f32 * 10000f32.powf(-2.0 * i as f32 / ROT as f32);
            let (x0, x1) = (h[i], h[i + ROT / 2]);
            h[i] = x0 * a.cos() - x1 * a.sin();
            h[i + ROT / 2] = x1 * a.cos() + x0 * a.sin();
        }
    }
}

/// Logits at every position of `tokens`.
fn reference(w: &Weights, tokens: &[u32]) -> Vec<Vec<f32>> {
    let mut xs: Vec<Vec<f32>> = tokens
        .iter()
        .map(|&t| w.embd.w[t as usize * D..(t as usize + 1) * D].to_vec())
        .collect();
    for lw in &w.layers {
        let h: Vec<_> = xs.iter().map(|x| layernorm(x, &lw.ln1)).collect();
        let mut qs: Vec<_> = h.iter().map(|x| affine(&lw.q, x)).collect();
        let mut ks: Vec<_> = h.iter().map(|x| affine(&lw.k, x)).collect();
        let vs: Vec<_> = h.iter().map(|x| affine(&lw.v, x)).collect();
        for (p, (q, k)) in qs.iter_mut().zip(&mut ks).enumerate() {
            rotate(q, p);
            rotate(k, p);
        }
        let mut next = Vec::new();
        for (i, x) in xs.iter().enumerate() {
            let mut att = vec![0.0; D];
            for hh in 0..HEADS {
                let r = hh * HD..(hh + 1) * HD;
                let s: Vec<f32> = (0..=i)
                    .map(|j| {
                        qs[i][r.clone()]
                            .iter()
                            .zip(&ks[j][r.clone()])
                            .map(|(a, b)| a * b)
                            .sum::<f32>()
                            / (HD as f32).sqrt()
                    })
                    .collect();
                let m = s.iter().copied().fold(f32::MIN, f32::max);
                let e: Vec<f32> = s.iter().map(|v| (v - m).exp()).collect();
                let z: f32 = e.iter().sum();
                for (j, ej) in e.iter().enumerate() {
                    for d in r.clone() {
                        att[d] += ej / z * vs[j][d];
                    }
                }
            }
            let o = affine(&lw.o, &att);
            let up: Vec<f32> = affine(&lw.up, &layernorm(x, &lw.ln2))
                .into_iter()
                .map(gelu)
                .collect();
            let mlp = affine(&lw.down, &up);
            next.push(
                x.iter()
                    .zip(&o)
                    .zip(&mlp)
                    .map(|((x, o), m)| x + o + m)
                    .collect(),
            );
        }
        xs = next;
    }
    xs.iter()
        .map(|x| w.out.mul(&layernorm(x, &w.lnf)))
        .collect()
}

const PROMPT: [u32; 24] = [
    3, 17, 42, 5, 9, 33, 61, 2, 8, 19, 27, 44, 50, 1, 6, 12, 13, 58, 21, 30, 4, 7, 11, 39,
];

#[test]
fn logits_at_every_position_match_the_reference() {
    let w = weights();
    let mut m = Model::load(Gguf::open(write(&w)).expect("open")).expect("load");
    m.precise = true;
    let mut s = m.new_session(256);
    let got = m
        .forward_rows(&mut s, &PROMPT, PROMPT.len())
        .expect("logits");
    let want = reference(&w, &PROMPT);
    let diff = got
        .as_chunks::<VOCAB>()
        .0
        .iter()
        .zip(&want)
        .flat_map(|(a, b)| a.iter().zip(b).map(|(x, y)| (x - y).abs()))
        .fold(0.0, f32::max);
    let scale = want.iter().flatten().map(|v| v.abs()).fold(0.0, f32::max);
    assert!(
        diff < 1e-3 * scale.max(1.0),
        "max diff {diff} (logits up to {scale})"
    );
}
