//! Qwen4 (`qwen4exp`) on the CPU, after llama.cpp's `src/models/qwen4exp.cpp` and
//! `scripts/ref_forward_qwen4.py`, which checks it.
//!
//! The residual is `hc` streams of `n_embd`. Before a layer's token mixer and again before its
//! MoE, the streams are normed and mixed into one input by per-stream sigmoid weights from a
//! low-rank map (a hyper-connection), and the block's output is added back into every stream
//! with a weight of its own. Three layers in four are gated DeltaNet, whose state is a matrix
//! per head rather than a cache; the rest attend over the key blocks an indexer picks, which is
//! all of them below `top_k` positions. Layer `ple.layers` first adds an n-gram hash embedding.
//!
//! A recurrent state can't drop its last positions as a KV cache can, so [`State`] keeps
//! checkpoints of it, and a session truncated below what its state has taken in goes back to
//! the last checkpoint at or before the new length and runs the tokens after it again on the
//! next forward pass ([`Session::truncate`]).
//!
//! minimal-llm's Qwen4-mini (`minigpt-hybrid`, after its `hybrid_cpu.rs`) runs here too, as
//! one stream ([`Residual::Norm`]), every attention layer over all positions, and value
//! residual: a layer with `v_mix` (λ0, λ1) takes λ0·v + λ1·v0, v0 being the values of the same
//! rows at the first layer of its kind (DeltaNet or attention).

use super::{
    Ffn, KvCache, Lane, Model, Session, TableRows, Weight, check_shape, moe_ffn, opt_vector,
    vector, weight,
};
use crate::config::{Arch, Ple as PleConfig, Qwen4 as Config4};
use crate::prompt_cache::{Reader, put_f32s};
use rayon::prelude::*;
use rli_core::ops::{self, Rope};
use rli_core::simd;
use rli_gguf::{Error, Gguf, Result};
use std::ops::Range;

/// Reads of the n-gram table at once, ahead of a pass ([`Model::ple_touch`]).
const TOUCH_THREADS: usize = 32;
/// Forward passes of one token between checkpoints of the recurrent state.
const CHECKPOINT_EVERY: usize = 512;
/// Tokens of a pass whose checkpoint is kept beside the others.
const CHECKPOINT_MIN: usize = 32;
/// Prompt tokens per pass (and per [`Model::prompt_slice`]) with layers on the CPU. Each of the
/// 256 experts then gets 16 tokens on average where 128-token chunks gave it 4, under the x86
/// block kernel's 8 (`qdot::BLOCK_MIN_TOKENS`): CPU-only pp512 on a Core Ultra 9 285 103 -> 128
/// tok/s, on an M4 114 -> 125, for 150 MB more scratch. With some layers on Metal (the model
/// larger than the M4's memory) a pass over real text reads most of the CPU layers' experts from
/// disk again, however many tokens it has: 4000-token prompts ran at 11-26 tok/s in chunks of
/// 128 and 47-56 in these. (A prompt of one sentence repeated keeps to a few experts and shows
/// nothing of it.)
pub(super) const CPU_CHUNK: usize = 512;
/// Checkpoints a session keeps, the latest ones (each a copy of every DeltaNet layer's state:
/// 63 MB for Qwen4-35B-A3B).
const CHECKPOINTS: usize = 4;
/// Most tokens of one session in a pass that several share, and most in all: such a pass has the
/// logits of every row, 0.6 MB each for Qwen4-35B-A3B.
const LANE_TOKENS: usize = 16;
const LANES_TOKENS: usize = 32;
/// Marks of one pass: their checkpoints and the one at its end must all be kept.
pub(crate) const MAX_MARKS: usize = CHECKPOINTS - 1;

/// A hyper-connection: the streams' norm, the low-rank map down (its last `hc` rows, where it
/// has them, are each stream's output weight) and back up to a weight per stream and value.
pub(crate) struct HcMix {
    pub(crate) norm: Vec<f32>,
    pub(crate) down: Weight,
    pub(crate) up: Weight,
    pub(crate) inject: bool,
}

/// How a layer's input is made from the residual and its output added back: a hyper-connection
/// over the streams (Qwen4), or one stream's RMSNorm and a plain add (minigpt-hybrid).
pub(crate) enum Residual {
    Hc(HcMix),
    Norm(Vec<f32>),
}

impl Residual {
    /// The hyper-connection. CUDA runs Qwen4 alone, which has them.
    #[cfg_attr(
        not(all(feature = "cuda", not(all(feature = "metal", target_os = "macos")))),
        allow(dead_code)
    )]
    pub(crate) fn hc(&self) -> &HcMix {
        match self {
            Residual::Hc(m) => m,
            Residual::Norm(_) => unreachable!("minigpt-hybrid has no GPU kernels"),
        }
    }
}

pub(crate) struct Delta {
    /// Rows: queries, keys and values (the conv's channels), then the output gate `z`.
    pub(crate) qkvz: Weight,
    /// Rows: each value head's beta, then its alpha.
    pub(crate) ba: Weight,
    /// Per channel, the conv's taps, oldest first.
    pub(crate) conv: Vec<f32>,
    pub(crate) dt_bias: Vec<f32>,
    /// `-exp(A_log)` per value head.
    pub(crate) a: Vec<f32>,
    pub(crate) norm: Vec<f32>,
    pub(crate) out: Weight,
    /// Value residual's (λ0, λ1).
    pub(crate) v_mix: Option<[f32; 2]>,
}

pub(crate) struct Indexer {
    pub(crate) q: Weight,
    pub(crate) k: Weight,
    pub(crate) q_norm: Vec<f32>,
    pub(crate) k_norm: Vec<f32>,
}

pub(crate) struct Attn {
    /// Per head: its query, then a gate per value of its output.
    pub(crate) wq: Weight,
    pub(crate) wk: Weight,
    pub(crate) wv: Weight,
    pub(crate) wo: Weight,
    pub(crate) q_norm: Vec<f32>,
    pub(crate) k_norm: Vec<f32>,
    pub(crate) indexer: Option<Indexer>,
    /// Value residual's (λ0, λ1).
    pub(crate) v_mix: Option<[f32; 2]>,
}

pub(crate) enum Mixer {
    Delta(Delta),
    Attn(Attn),
}

pub(crate) struct Ple {
    pub(crate) key: Weight,
    pub(crate) value: Weight,
    pub(crate) norm_key: Vec<f32>,
    pub(crate) norm_query: Vec<f32>,
    pub(crate) norm_conv: Vec<f32>,
    /// Per channel, the conv's taps, oldest first.
    pub(crate) conv: Vec<f32>,
}

pub(crate) struct Layer {
    pub(crate) hc_attn: Residual,
    pub(crate) hc_ffn: Residual,
    pub(crate) mixer: Mixer,
    pub(crate) ffn: Ffn,
    pub(crate) ple: Option<Ple>,
}

pub(crate) struct Weights {
    pub(crate) layers: Vec<Layer>,
    /// Into the output head (minigpt-hybrid: `output_norm`).
    pub(crate) out_hc: Residual,
    /// The n-gram embedding table.
    pub(crate) table: Option<Weight>,
}

#[derive(Clone, Default)]
struct DeltaState {
    /// Per value head, `S[i][j]` for key dim `i` and value dim `j`.
    s: Vec<f32>,
    /// The conv's input at the last `conv - 1` positions, oldest first.
    tail: Vec<f32>,
}

/// An attention layer's indexer keys: each position's own, and each complete block's, pooled,
/// normed and rotated. Both are indexed by position, so they truncate like the KV cache.
#[derive(Default)]
struct IndexState {
    raw: Vec<f32>,
    blocks: Vec<f32>,
}

#[derive(Clone)]
struct Checkpoint {
    pos: usize,
    guess: bool,
    delta: Vec<DeltaState>,
    ple_tail: Vec<f32>,
}

/// A session's state beyond its KV cache.
pub(crate) struct State {
    /// Positions the state has taken in; the session's tokens past it run again first.
    done: usize,
    delta: Vec<DeltaState>,
    index: Vec<IndexState>,
    /// The n-gram conv's input at its last `(conv - 1) * ngram` positions, oldest first.
    ple_tail: Vec<f32>,
    checkpoints: Vec<Checkpoint>,
    /// The indexer's key size, and each layer's key block size.
    idx_dim: usize,
    ratios: Vec<usize>,
}

/// Takes out of `checkpoints` the one that a new one replaces: the last pass of guesses' (there
/// is one at most, beside the [`CHECKPOINTS`] others), or else the oldest of a full list.
pub(crate) fn replaced<T>(
    checkpoints: &mut Vec<T>,
    is_guess: impl Fn(&T) -> bool,
    guess: bool,
) -> Option<T> {
    let old = checkpoints.iter().position(is_guess);
    let full = !guess && checkpoints.len() == CHECKPOINTS;
    old.or(full.then_some(0)).map(|i| checkpoints.remove(i))
}

impl State {
    fn zero(&self) -> Checkpoint {
        Checkpoint {
            pos: 0,
            guess: false,
            delta: self
                .delta
                .iter()
                .map(|d| DeltaState {
                    s: vec![0.0; d.s.len()],
                    tail: vec![0.0; d.tail.len()],
                })
                .collect(),
            ple_tail: vec![0.0; self.ple_tail.len()],
        }
    }

    /// Goes back to the latest checkpoint at or before `n` if the state has taken in more, and
    /// returns how many positions it has taken in.
    pub(crate) fn rewind(&mut self, n: usize) -> usize {
        if n >= self.done {
            return self.done;
        }
        self.checkpoints.retain(|c| c.pos <= n);
        let cp = match self.checkpoints.last() {
            Some(c) => c.clone(),
            None => self.zero(),
        };
        self.done = cp.pos;
        self.delta = cp.delta;
        self.ple_tail = cp.ple_tail;
        for (ix, &r) in self.index.iter_mut().zip(&self.ratios) {
            ix.raw.truncate(cp.pos * self.idx_dim);
            ix.blocks
                .truncate(cp.pos.checked_div(r).unwrap_or(0) * self.idx_dim);
        }
        self.done
    }

    /// Where the next pass would start after a [`rewind`](Self::rewind) to `n`.
    pub(super) fn resume_at(&self, n: usize) -> usize {
        if n >= self.done {
            return self.done;
        }
        let mut at = self.checkpoints.iter().rev().map(|c| c.pos);
        at.find(|&p| p <= n).unwrap_or(0)
    }

    /// The indexer keys of positions `at` and of the blocks they complete, for the prompt cache.
    pub(super) fn save_rows(&self, at: Range<usize>, out: &mut Vec<u8>) {
        let d = self.idx_dim;
        for (ix, &r) in self.index.iter().zip(&self.ratios) {
            // A layer without an indexer, or on the accelerator, holds none.
            if ix.raw.is_empty() {
                put_f32s(out, &[]);
                put_f32s(out, &[]);
                continue;
            }
            put_f32s(out, &ix.raw[at.start * d..at.end * d]);
            put_f32s(out, &ix.blocks[at.start / r * d..at.end / r * d]);
        }
    }

    pub(super) fn load_rows(&mut self, at: Range<usize>, r: &mut Reader<'_>) -> Option<()> {
        for ix in &mut self.index {
            for v in [&mut ix.raw, &mut ix.blocks] {
                let n = r.0.first_chunk::<8>().map(|n| u64::from_le_bytes(*n) / 4)?;
                let n = usize::try_from(n).ok()?;
                if n > at.len() * self.idx_dim {
                    return None;
                }
                let old = v.len();
                v.resize(old + n, 0.0);
                r.f32s(&mut v[old..])?;
            }
        }
        Some(())
    }

    pub(super) fn save_recurrent(&self, out: &mut Vec<u8>) {
        for d in &self.delta {
            put_f32s(out, &d.s);
            put_f32s(out, &d.tail);
        }
        put_f32s(out, &self.ple_tail);
    }

    pub(super) fn load_recurrent(&mut self, pos: usize, r: &mut Reader<'_>) -> Option<()> {
        for d in &mut self.delta {
            r.f32s(&mut d.s)?;
            r.f32s(&mut d.tail)?;
        }
        r.f32s(&mut self.ple_tail)?;
        self.done = pos;
        self.checkpoint(false);
        Some(())
    }

    /// As [`crate::model::Accelerator::checkpoint`].
    fn checkpoint(&mut self, guess: bool) {
        if let Some(c) = self.checkpoints.last_mut().filter(|c| c.pos == self.done) {
            c.guess &= guess;
            return;
        }
        replaced(&mut self.checkpoints, |c| c.guess, guess);
        self.checkpoints.push(Checkpoint {
            pos: self.done,
            guess,
            delta: self.delta.clone(),
            ple_tail: self.ple_tail.clone(),
        });
    }

    /// Whether `pos` is [`CHECKPOINT_EVERY`] positions past the last checkpoint that stays.
    fn due(&self, pos: usize) -> bool {
        let last = self.checkpoints.iter().rfind(|c| !c.guess);
        last.map_or(0, |c| c.pos) + CHECKPOINT_EVERY <= pos
    }

    pub(crate) fn bytes(&self) -> usize {
        let delta = |d: &[DeltaState]| d.iter().map(|d| d.s.len() + d.tail.len()).sum::<usize>();
        let index: usize = self
            .index
            .iter()
            .map(|i| i.raw.len() + i.blocks.len())
            .sum();
        let cps: usize = self
            .checkpoints
            .iter()
            .map(|c| delta(&c.delta) + c.ple_tail.len())
            .sum();
        4 * (delta(&self.delta) + index + self.ple_tail.len() + cps)
    }
}

fn mix(g: &Gguf, prefix: &str, inject: bool, q: &Config4, n_embd: usize) -> Result<HcMix> {
    let n = |s: &str| format!("{prefix}{s}");
    let wide = q.hc * n_embd;
    let down = weight(
        g,
        &n(if inject {
            "down_inject.weight"
        } else {
            "down.weight"
        }),
    )?;
    let up = weight(g, &n("up.weight"))?;
    check_shape(
        &n("down"),
        &down,
        q.hc_rank + if inject { q.hc } else { 0 },
        wide,
    )?;
    check_shape(&n("up"), &up, wide, q.hc_rank)?;
    Ok(HcMix {
        norm: vector(g, &n("norm.weight"), wide)?,
        down,
        up,
        inject,
    })
}

pub(super) fn load(g: &Gguf, cfg: &crate::config::Config) -> Result<Weights> {
    let q = cfg.qwen4.as_ref().expect("Qwen4 config");
    let d = cfg.n_embd;
    let wide = q.hc * d;
    let hybrid = cfg.arch == Arch::MiniGptHybrid;
    if hybrid {
        let key = format!("{}.vocab_size", cfg.arch_name);
        let (vocab, embd) = (g.usize(&key)?, weight(g, "token_embd.weight")?);
        if embd.rows != vocab {
            return Err(Error::Format(format!(
                "{key} is {vocab}, token_embd has {} rows",
                embd.rows
            )));
        }
    }
    let mut layers = Vec::with_capacity(cfg.n_layer);
    for i in 0..cfg.n_layer {
        let p = |s: &str| format!("blk.{i}.{s}");
        let w = |s: &str, rows: usize, cols: usize| {
            let w = weight(g, &p(s))?;
            check_shape(&p(s), &w, rows, cols)?;
            Ok::<_, Error>(w)
        };
        let v = |s: &str, len: usize| vector(g, &p(s), len);
        // A layer after the first of its kind may mix in that one's values.
        let v_mix = match opt_vector(g, &p("attn_v_mix"), 2)? {
            Some(_) if !hybrid || (0..i).all(|j| q.recurrent[j] != q.recurrent[i]) => {
                return Err(Error::Format(format!(
                    "{}: no earlier layer of its kind to mix values from",
                    p("attn_v_mix")
                )));
            }
            m => m.map(|m| [m[0], m[1]]),
        };
        let mixer = if q.recurrent[i] {
            let (kd, vd) = (q.dk * q.n_k, q.dk * q.n_v);
            let ch = 2 * kd + vd;
            Mixer::Delta(Delta {
                qkvz: w("attn_qkv_gate.weight", ch + vd, d)?,
                ba: w("ssm_beta_alpha.weight", 2 * q.n_v, d)?,
                conv: v("ssm_conv1d.weight", ch * q.conv)?,
                dt_bias: v("ssm_dt.bias", q.n_v)?,
                a: v("ssm_a", q.n_v)?,
                norm: v("ssm_norm.weight", q.dk)?,
                out: w("ssm_out.weight", d, vd)?,
                v_mix,
            })
        } else {
            let (hd, nh, nkv) = (cfg.head_dim, cfg.n_head, cfg.n_head_kv);
            let indexer = match g.tensor(&p("indexer.k_proj.weight")) {
                Some(_) => Some(Indexer {
                    q: w("indexer.q_proj.weight", q.idx_heads * q.idx_dim, d)?,
                    k: w("indexer.k_proj.weight", q.idx_dim, d)?,
                    q_norm: v("indexer.q_norm.weight", q.idx_dim)?,
                    k_norm: v("indexer.k_norm.weight", q.idx_dim)?,
                }),
                None => None,
            };
            Mixer::Attn(Attn {
                wq: w("attn_q.weight", 2 * nh * hd, d)?,
                wk: w("attn_k.weight", nkv * hd, d)?,
                wv: w("attn_v.weight", nkv * hd, d)?,
                wo: w("attn_output.weight", d, nh * hd)?,
                q_norm: v("attn_q_norm.weight", hd)?,
                k_norm: v("attn_k_norm.weight", hd)?,
                indexer,
                v_mix,
            })
        };
        let ple = match &q.ple {
            Some(pc) if pc.layers.contains(&i) => {
                let n_in = pc.heads() * pc.dim;
                Some(Ple {
                    key: w("ple_key.weight", wide, n_in)?,
                    value: w("ple_value.weight", d, n_in)?,
                    norm_key: v("ple_norm_key.weight", wide)?,
                    norm_query: v("ple_norm_query.weight", wide)?,
                    norm_conv: v("ple_norm_conv.weight", wide)?,
                    conv: v("ple_conv1d.weight", wide * pc.conv)?,
                })
            }
            _ => None,
        };
        let (hc_attn, hc_ffn) = if hybrid {
            (
                Residual::Norm(v("attn_norm.weight", d)?),
                Residual::Norm(v("ffn_norm.weight", d)?),
            )
        } else {
            (
                Residual::Hc(mix(g, &p("hc_attn_"), true, q, d)?),
                Residual::Hc(mix(g, &p("hc_ffn_"), true, q, d)?),
            )
        };
        layers.push(Layer {
            hc_attn,
            hc_ffn,
            mixer,
            ffn: moe_ffn(g, &p, cfg)?,
            ple,
        });
    }
    let table = match &q.ple {
        Some(pc) => {
            let t = weight(g, "per_layer_token_embd.weight")?;
            check_shape("per_layer_token_embd", &t, t.rows, pc.dim)?;
            let fits = pc
                .offsets
                .iter()
                .zip(&pc.sizes)
                .all(|(&o, &s)| o.checked_add(s).is_some_and(|e| e <= t.rows as u64));
            if !fits {
                return Err(Error::Format(format!(
                    "n-gram hash rows past the {} of per_layer_token_embd",
                    t.rows
                )));
            }
            // A few rows a token, from anywhere in it: a third of the time.
            g.scattered(t.offset, t.n_bytes());
            Some(t)
        }
        None => None,
    };
    Ok(Weights {
        layers,
        out_hc: if hybrid {
            Residual::Norm(vector(g, "output_norm.weight", d)?)
        } else {
            Residual::Hc(mix(g, "output_hc_", false, q, d)?)
        },
        table,
    })
}

/// The CPU's state for layers `first..`: an accelerator keeps its own for the layers before,
/// and copying state that is never read was 35 ms a checkpoint with every layer on a GPU.
pub(super) fn new_state(cfg: &crate::config::Config, first: usize) -> State {
    let q = cfg.qwen4.as_ref().expect("Qwen4 config");
    let ch = 2 * q.dk * q.n_k + q.dk * q.n_v;
    let delta = q
        .recurrent
        .iter()
        .enumerate()
        .map(|(l, &r)| match r && l >= first {
            true => DeltaState {
                s: vec![0.0; q.n_v * q.dk * q.dk],
                tail: vec![0.0; (q.conv - 1) * ch],
            },
            false => DeltaState::default(),
        })
        .collect();
    let ple_tail = q.ple.as_ref().map_or(0, |p| (p.conv - 1) * p.ngram) * q.hc * cfg.n_embd;
    State {
        done: 0,
        delta,
        index: q.recurrent.iter().map(|_| IndexState::default()).collect(),
        ple_tail: vec![0.0; ple_tail],
        checkpoints: Vec::new(),
        idx_dim: q.idx_dim,
        ratios: q.ratio.clone(),
    }
}

/// Items per parallel task for items of `len` values: about 16K values a task, so a decoded
/// token's few rows (its 4 streams, a layer's heads) stay on the calling thread, where waking
/// the pool for them cost more than the work.
fn per_task(len: usize) -> usize {
    (1usize << 14).div_ceil(len)
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// `out[t][c] = Σ_k w[c][k] · inp[t + k·dil][c]` over rows of `ch` channels, where `inp` is the
/// conv's last `(K - 1)·dil` inputs then this pass's.
fn causal_conv(inp: &[f32], w: &[f32], dil: usize, ch: usize, out: &mut [f32]) {
    let taps = w.len() / ch;
    out.par_chunks_exact_mut(ch).enumerate().for_each(|(t, o)| {
        for (c, o) in o.iter_mut().enumerate() {
            let w = &w[c * taps..][..taps];
            *o = (0..taps).map(|k| w[k] * inp[(t + k * dil) * ch + c]).sum();
        }
    });
}

/// Appends `new` to `tail`'s rows and returns the joined rows; `tail` keeps the last of them.
fn with_tail(tail: &mut [f32], new: &[f32]) -> Vec<f32> {
    let mut inp = Vec::with_capacity(tail.len() + new.len());
    inp.extend_from_slice(tail);
    inp.extend_from_slice(new);
    let keep = tail.len();
    tail.copy_from_slice(&inp[inp.len() - keep..]);
    inp
}

/// `out = Σ_t w[t] · rows` over the cache positions in `ranges`, which `scores` follow.
fn weighted_ranges(
    cache: &KvCache,
    ranges: &[Range<usize>],
    at: usize,
    stride: usize,
    scores: &[f32],
    out: &mut [f32],
    tmp: &mut Vec<f32>,
) {
    let mut s = 0;
    for (i, r) in ranges.iter().enumerate() {
        let w = &scores[s..s + r.len()];
        if i == 0 {
            cache.weighted_sum(at + r.start * stride, stride, w, out);
        } else {
            tmp.resize(out.len(), 0.0);
            cache.weighted_sum(at + r.start * stride, stride, w, tmp);
            ops::add_assign(out, tmp);
        }
        s += r.len();
    }
}

impl Model {
    fn q4(&self) -> (&Weights, &Config4) {
        (
            self.qwen4.as_deref().expect("Qwen4 weights"),
            self.cfg.qwen4.as_ref().expect("Qwen4 config"),
        )
    }

    /// [`Model::forward_rows`] for Qwen4: the tokens the state has yet to take in, then these.
    /// With the logits of several rows asked for, the last ones are guesses that may be
    /// truncated, so a checkpoint is taken before them, not after.
    pub(super) fn qwen4_forward(
        &self,
        sess: &mut Session,
        tokens: &[u32],
        rows: usize,
        marks: &[usize],
    ) -> Option<Vec<f32>> {
        if tokens.is_empty() {
            return None;
        }
        let (w, q) = self.q4();
        let d = self.cfg.n_embd;
        let wide = q.hc * d;
        let guess = rows > 1;
        let (start, hist, back) = self.before_pass(sess, tokens, guess);
        let ids = &hist[back..];
        let st = sess.rec.as_deref_mut().expect("a Qwen4 session");

        let n = ids.len();
        let mut last = Vec::new();
        let mut logits = Vec::new();
        // The CPU's chunks, or an accelerator's that runs every layer (on CUDA past 128 tokens
        // its matrices take the f16 GEMM).
        let size = match &self.accel {
            Some(a) if a.layers() == self.cfg.n_layer => {
                let most = a.prompt_slice() + crate::engine::PROMPT_REST;
                let whole = self.marks() && tokens.len() <= most;
                (a.prompt_slice()).max(if whole { tokens.len() } else { 0 })
            }
            _ => CPU_CHUNK,
        };
        let marks: Vec<usize> = marks.iter().map(|m| n - tokens.len() + m).collect();
        for (c, chunk) in ids.chunks(size).enumerate() {
            let at = c * size;
            let (pos, m) = (start + at, chunk.len());
            let hist = &hist[..back + at + m];
            let mut x = self.q4_embed(chunk);
            let gather = q
                .ple
                .as_ref()
                .map(|pc| move || self.ple_emb(pc, w, hist, pos, m));
            let tail = super::rows_in(at, at + m, n, rows);
            let mut first = 0;
            if let Some(a) = &self.accel {
                let state = sess.accel.get_or_insert_with(|| a.new_state(sess.max_ctx));
                let mut l = vec![0.0; tail * self.output.rows];
                let want = (tail > 0).then_some(&mut l[..]);
                let inside = marks.iter().filter(|&&k| k > at && k < at + m);
                let mid: Vec<usize> = inside.map(|k| k - at).collect();
                let st = state.as_mut();
                let ple = gather.as_ref().map(|g| g as TableRows<'_>);
                let done = a.forward_streams(self, st, &mut x, ple, pos, want, &mid);
                if marks.contains(&(at + m)) {
                    a.checkpoint(st, pos + m, false);
                }
                if done {
                    if logits.is_empty() {
                        logits = l;
                    } else {
                        logits.extend_from_slice(&l);
                    }
                    continue;
                }
                first = a.layers();
            } else {
                x = spread(&x, d, q.hc);
            }
            let (kc, vc) = (&mut sess.k, &mut sess.v);
            let here = w.layers[first..].iter().any(|l| l.ple.is_some());
            let emb = gather.filter(|_| here).map(|g| g());
            self.q4_layers(w, q, st, kc, vc, emb.as_deref(), &mut x, pos, m, first);
            last.extend_from_slice(&x[(m - tail) * wide..]);
        }
        for k in marks {
            st.done = start + k;
            st.checkpoint(false);
        }
        self.after_pass(sess, tokens, start + n, guess);
        if rows == 0 {
            return None;
        }
        if !logits.is_empty() {
            return Some(logits);
        }
        let (h, _) = self.residual_in(&w.out_hc, &last, rows);
        let mut logits = vec![0.0; rows * self.output.rows];
        self.matmul(&self.output, &h, &mut logits, rows);
        Some(logits)
    }

    /// The residual streams of `ids`: each stream starts as the token's embedding.
    /// Before a pass over `tokens`, whose last are guesses if `guess`: the position it starts at, the
    /// tokens it runs after those before `start` that an n-gram there reads, and how many those are.
    fn before_pass(
        &self,
        sess: &mut Session,
        tokens: &[u32],
        guess: bool,
    ) -> (usize, Vec<u32>, usize) {
        let st = sess.rec.as_deref_mut().expect("a Qwen4 session");
        let start = st.done;
        // (Going back to the start needs none.)
        if guess && start > 0 {
            let keep = st.due(start);
            st.checkpoint(!keep);
            if let (Some(a), Some(state)) = (&self.accel, sess.accel.as_mut()) {
                a.checkpoint(state.as_mut(), start, !keep);
            }
        }
        let ple = self.q4().1.ple.as_ref();
        let back = ple.map_or(0, |p| p.ngram - 1).min(start);
        let hist = [&sess.tokens[start - back..], tokens].concat();
        (start, hist, back)
    }

    /// After a pass that took `sess` to `done` positions, `tokens` the last of them.
    fn after_pass(&self, sess: &mut Session, tokens: &[u32], done: usize, guess: bool) {
        let st = sess.rec.as_deref_mut().expect("a Qwen4 session");
        st.done = done;
        if !guess && (tokens.len() > 1 || st.due(st.done)) {
            // The short passes of a tool call's forced text take turns in one place: each keeping
            // its own evicted the prompt's.
            let keep = tokens.len() >= CHECKPOINT_MIN || st.due(st.done);
            st.checkpoint(!keep);
            if let (Some(a), Some(state)) = (&self.accel, sess.accel.as_mut()) {
                a.checkpoint(state.as_mut(), st.done, !keep);
            }
        }
        sess.tokens.extend_from_slice(tokens);
    }

    /// [`Model::forward_many`] where the accelerator takes several sessions a pass.
    pub(super) fn qwen4_forward_many(
        &self,
        lanes: &mut [(&mut Session, &[u32], usize)],
    ) -> Vec<Vec<f32>> {
        let mut out = vec![Vec::new(); lanes.len()];
        let mut groups: Vec<(usize, Vec<_>)> = Vec::new();
        for (i, lane) in lanes.iter_mut().enumerate() {
            let done = lane.0.rec.as_ref().expect("a Qwen4 session").done;
            let n = lane.0.tokens.len() - done + lane.1.len();
            // One with much to run again goes alone.
            let most = if n > LANE_TOKENS { 0 } else { LANES_TOKENS - n };
            match groups.last_mut().filter(|g| g.0 <= most) {
                Some(g) => {
                    g.0 += n;
                    g.1.push((i, lane));
                }
                None => groups.push((n, vec![(i, lane)])),
            }
        }
        for (_, mut group) in groups {
            if let [(i, (sess, tokens, rows))] = &mut group[..] {
                let logits = self.forward_rows(sess, tokens, *rows);
                out[*i] = logits.expect("logits requested");
                continue;
            }
            self.shared_pass(&mut group, &mut out);
        }
        out
    }

    /// One pass over the sessions of `group`; the logits go to each one's place in `out`.
    #[allow(clippy::type_complexity)]
    fn shared_pass(
        &self,
        group: &mut [(usize, &mut (&mut Session, &[u32], usize))],
        out: &mut [Vec<f32>],
    ) {
        let (w, q) = self.q4();
        let a = self.accel.as_ref().expect("a backend that batches");
        let starts: Vec<_> = (group.iter_mut())
            .map(|(_, (sess, tokens, rows))| self.before_pass(sess, tokens, *rows > 1))
            .collect();
        let ids: Vec<u32> = (starts.iter())
            .flat_map(|(_, hist, back)| &hist[*back..])
            .copied()
            .collect();
        let mut x = self.q4_embed(&ids);
        let gather = q.ple.as_ref().map(|pc| {
            let starts = &starts;
            move || {
                let emb = |(pos, hist, back): &(usize, Vec<u32>, usize)| {
                    self.ple_emb(pc, w, hist, *pos, hist.len() - back)
                };
                starts.iter().flat_map(emb).collect()
            }
        });
        let ple = gather.as_ref().map(|g| g as TableRows<'_>);
        let vocab = self.output.rows;
        let mut logits = vec![0.0; ids.len() * vocab];
        let mut states: Vec<Lane<'_>> = (group.iter_mut().zip(&starts))
            .map(|((_, (sess, ..)), (pos, hist, back))| {
                let max_ctx = sess.max_ctx;
                let state = sess.accel.get_or_insert_with(|| a.new_state(max_ctx));
                Lane {
                    state: state.as_mut(),
                    pos: *pos,
                    n: hist.len() - back,
                }
            })
            .collect();
        a.forward_lanes(self, &mut states, &mut x, ple, &mut logits);
        let mut end = 0;
        for ((i, (sess, tokens, rows)), (pos, hist, back)) in group.iter_mut().zip(&starts) {
            let n = hist.len() - back;
            end += n;
            out[*i] = logits[(end - *rows) * vocab..end * vocab].to_vec();
            self.after_pass(sess, tokens, pos + n, *rows > 1);
        }
    }

    /// `y = W x` over `n` rows for each job: one token's in one parallel pass.
    fn matmuls(&self, jobs: &mut [(&Weight, &[f32], &mut [f32])], n: usize) {
        if n == 1 {
            return self.matvecs(jobs);
        }
        for (w, x, y) in jobs {
            self.matmul(w, x, y, n);
        }
    }

    /// The tokens' embeddings, `n_embd` a token: every residual stream's start ([`spread`]).
    fn q4_embed(&self, ids: &[u32]) -> Vec<f32> {
        let d = self.cfg.n_embd;
        let embd = self.mat(&self.embd);
        let mut x = vec![0.0; ids.len() * d];
        x.par_chunks_exact_mut(d).zip(ids).for_each(|(x, &t)| {
            embd.dequantize_row_into(t as usize, x);
            super::apply_scale(&self.embd, x);
        });
        x
    }

    /// Runs layers `first..` over the residual streams `x` of `n` tokens at positions `pos..`;
    /// `emb` is their n-gram embedding rows ([`Model::ple_emb`]).
    #[allow(clippy::too_many_arguments)]
    fn q4_layers(
        &self,
        w: &Weights,
        q: &Config4,
        st: &mut State,
        kc: &mut [KvCache],
        vc: &mut [KvCache],
        emb: Option<&[f32]>,
        x: &mut [f32],
        pos: usize,
        n: usize,
        first: usize,
    ) {
        let d = self.cfg.n_embd;
        let mut out = vec![0.0; n * d];
        // Value residual: these rows' values at the first DeltaNet and attention layers.
        let hybrid = self.cfg.arch == Arch::MiniGptHybrid;
        let mut v0: [Vec<f32>; 2] = Default::default();
        for (l, layer) in w.layers.iter().enumerate().skip(first) {
            if let (Some(ple), Some(pc), Some(emb)) = (&layer.ple, &q.ple, emb) {
                self.q4_ple(ple, pc, q, &mut st.ple_tail, x, emb, n);
            }
            let (h, inj) = self.residual_in(&layer.hc_attn, x, n);
            let v0 = &mut v0[usize::from(q.recurrent[l])];
            let v0 = hybrid.then_some(v0);
            match &layer.mixer {
                Mixer::Delta(dl) => self.delta_net(dl, q, &mut st.delta[l], &h, &mut out, n, v0),
                Mixer::Attn(a) => {
                    let ix = &mut st.index[l];
                    self.qsa(
                        a, q, q.ratio[l], &mut kc[l], &mut vc[l], ix, &h, &mut out, pos, n, v0,
                    )
                }
            }
            residual_out(&layer.hc_attn, x, &out, &inj, q.hc, d);
            let (h, inj) = self.residual_in(&layer.hc_ffn, x, n);
            self.moe(&layer.ffn, &h, &mut out, n);
            residual_out(&layer.hc_ffn, x, &out, &inj, q.hc, d);
        }
    }

    /// A layer's input from the residual `x` of `n` rows ([`Model::hc_mix`] or an RMSNorm),
    /// and a hyper-connection's output weights.
    fn residual_in(&self, r: &Residual, x: &[f32], n: usize) -> (Vec<f32>, Vec<f32>) {
        match r {
            Residual::Hc(m) => self.hc_mix(m, x, n),
            Residual::Norm(w) => {
                let mut h = vec![0.0; x.len()];
                h.par_chunks_exact_mut(w.len())
                    .zip(x.par_chunks_exact(w.len()))
                    .with_min_len(per_task(w.len()))
                    .for_each(|(h, x)| ops::rmsnorm(h, x, w, self.cfg.rms_eps));
                (h, Vec::new())
            }
        }
    }

    /// Mixes each row's streams into one input; returns those and, with `inject`, each
    /// stream's output weight before its sigmoid.
    fn hc_mix(&self, m: &HcMix, x: &[f32], n: usize) -> (Vec<f32>, Vec<f32>) {
        let d = self.cfg.n_embd;
        let wide = m.norm.len();
        let hc = wide / d;
        let eps = self.cfg.rms_eps;
        let mut xn = vec![0.0; n * wide];
        xn.par_chunks_exact_mut(d)
            .zip(x.par_chunks_exact(d))
            .enumerate()
            .with_min_len(per_task(d))
            .for_each(|(i, (o, r))| {
                let s = i % hc;
                ops::rmsnorm(o, r, &m.norm[s * d..(s + 1) * d], eps)
            });
        let rank = m.up.cols;
        let mut lo = vec![0.0; n * m.down.rows];
        self.matmul(&m.down, &xn, &mut lo, n);
        let inv = 1.0 / hc as f32;
        let mut act = vec![0.0; n * rank];
        let mut inj = Vec::new();
        for (a, r) in act.chunks_exact_mut(rank).zip(lo.chunks_exact(m.down.rows)) {
            a.iter_mut()
                .zip(r)
                .for_each(|(a, &v)| *a = ops::silu(v * inv));
            if m.inject {
                inj.extend(r[rank..].iter().map(|&v| v * inv));
            }
        }
        let mut gate = vec![0.0; n * wide];
        self.matmul(&m.up, &act, &mut gate, n);
        let mut h = vec![0.0; n * d];
        h.par_chunks_exact_mut(d).enumerate().for_each(|(t, h)| {
            let (xn, g) = (&xn[t * wide..][..wide], &gate[t * wide..][..wide]);
            for (j, h) in h.iter_mut().enumerate() {
                let sum: f32 = (0..hc).map(|s| xn[s * d + j] * sigmoid(g[s * d + j])).sum();
                *h = sum * inv;
            }
        });
        (h, inj)
    }

    #[allow(clippy::too_many_arguments)]
    fn delta_net(
        &self,
        dl: &Delta,
        q: &Config4,
        st: &mut DeltaState,
        h: &[f32],
        out: &mut [f32],
        n: usize,
        v0: Option<&mut Vec<f32>>,
    ) {
        let (dk, n_k, n_v) = (q.dk, q.n_k, q.n_v);
        let (kd, vd) = (dk * n_k, dk * n_v);
        let ch = 2 * kd + vd;
        let eps = self.cfg.rms_eps;
        let mut qkvz = vec![0.0; n * (ch + vd)];
        let mut ba = vec![0.0; n * 2 * n_v];
        self.matmuls(&mut [(&dl.qkvz, h, &mut qkvz), (&dl.ba, h, &mut ba)], n);

        let mut qkv = Vec::with_capacity(n * ch);
        for r in qkvz.chunks_exact(ch + vd) {
            qkv.extend_from_slice(&r[..ch]);
        }
        let inp = with_tail(&mut st.tail, &qkv);
        causal_conv(&inp, &dl.conv, 1, ch, &mut qkv);
        qkv.par_chunks_exact_mut(dk)
            .enumerate()
            .with_min_len(per_task(dk))
            .for_each(|(i, v)| {
                v.iter_mut().for_each(|v| *v = ops::silu(*v));
                // Queries and keys are scaled to unit length.
                if i % (ch / dk) < 2 * n_k {
                    let norm = 1.0 / (simd::dot(v, v) + eps).sqrt();
                    v.iter_mut().for_each(|v| *v *= norm);
                }
            });
        value_residual(dl.v_mix, v0, &mut qkv, ch, 2 * kd, vd);
        // Per token and value head: beta, and the state's decay.
        let (mut beta, mut decay) = (vec![0.0; n * n_v], vec![0.0; n * n_v]);
        for t in 0..n {
            for hh in 0..n_v {
                let r = &ba[t * 2 * n_v..];
                beta[t * n_v + hh] = sigmoid(r[hh]);
                let a = r[n_v + hh] + dl.dt_bias[hh];
                let softplus = if a > 20.0 { a } else { a.exp().ln_1p() };
                decay[t * n_v + hh] = (softplus * dl.a[hh]).exp();
            }
        }

        // The recurrence, a value head at a time: S = decay S; delta = (v - kᵀS) beta;
        // S += k deltaᵀ; o = qᵀS / sqrt(dk). One read of S gives kᵀS and qᵀS before the update,
        // and qᵀ(k deltaᵀ) is (q · k) delta.
        let mut o = vec![0.0; n * vd];
        let scale = 1.0 / (dk as f32).sqrt();
        let heads: Vec<(usize, &mut [f32])> = st.s.chunks_exact_mut(dk * dk).enumerate().collect();
        let outs: Vec<Vec<f32>> = heads
            .into_par_iter()
            .map(|(hh, s)| {
                let kh = hh % n_k;
                let mut res = vec![0.0; n * dk];
                let (mut ks, mut qs) = (vec![0.0; dk], vec![0.0; dk]);
                for t in 0..n {
                    let row = &qkv[t * ch..][..ch];
                    let qv = &row[kh * dk..][..dk];
                    let kv = &row[kd + kh * dk..][..dk];
                    let vv = &row[2 * kd + hh * dk..][..dk];
                    let (dc, b) = (decay[t * n_v + hh], beta[t * n_v + hh]);
                    ks.fill(0.0);
                    qs.fill(0.0);
                    for (i, srow) in s.chunks_exact(dk).enumerate() {
                        let (ki, qi) = (kv[i], qv[i]);
                        for j in 0..dk {
                            ks[j] += ki * srow[j];
                            qs[j] += qi * srow[j];
                        }
                    }
                    let qk = simd::dot(qv, kv);
                    // delta, then the output, in ks and qs.
                    for j in 0..dk {
                        ks[j] = (vv[j] - dc * ks[j]) * b;
                        qs[j] = (dc * qs[j] + qk * ks[j]) * scale;
                    }
                    for (i, srow) in s.chunks_exact_mut(dk).enumerate() {
                        let ki = kv[i];
                        for j in 0..dk {
                            srow[j] = dc * srow[j] + ki * ks[j];
                        }
                    }
                    res[t * dk..][..dk].copy_from_slice(&qs);
                }
                res
            })
            .collect();
        for (hh, r) in outs.iter().enumerate() {
            for t in 0..n {
                o[t * vd + hh * dk..][..dk].copy_from_slice(&r[t * dk..][..dk]);
            }
        }
        // Normed per head, gated by z.
        o.par_chunks_exact_mut(dk)
            .enumerate()
            .with_min_len(per_task(dk))
            .for_each(|(i, oh)| {
                let (t, hh) = (i / n_v, i % n_v);
                let z = &qkvz[t * (ch + vd) + ch + hh * dk..][..dk];
                let src = oh.to_vec();
                ops::rmsnorm(oh, &src, &dl.norm, eps);
                oh.iter_mut().zip(z).for_each(|(o, &z)| *o *= sigmoid(z));
            });
        self.matmul(&dl.out, &o, out, n);
    }

    /// Gated attention over the key blocks the indexer picks for each query (QSA).
    #[allow(clippy::too_many_arguments)]
    fn qsa(
        &self,
        a: &Attn,
        q: &Config4,
        ratio: usize,
        kc: &mut KvCache,
        vc: &mut KvCache,
        ix: &mut IndexState,
        h: &[f32],
        out: &mut [f32],
        pos: usize,
        n: usize,
        v0: Option<&mut Vec<f32>>,
    ) {
        let c = &self.cfg;
        let (hd, nh, nkv) = (c.head_dim, c.n_head, c.n_head_kv);
        let (q_dim, kv_dim) = (nh * hd, nkv * hd);
        let eps = c.rms_eps;
        let rope = Rope {
            head_dim: hd,
            rope_dim: c.rope_dim,
            theta: c.rope_theta,
            neox: true,
            freq_factors: None,
        };
        let mut qg = vec![0.0; n * 2 * q_dim];
        let (mut k, mut v) = (vec![0.0; n * kv_dim], vec![0.0; n * kv_dim]);
        self.matmuls(
            &mut [(&a.wq, h, &mut qg), (&a.wk, h, &mut k), (&a.wv, h, &mut v)],
            n,
        );
        value_residual(a.v_mix, v0, &mut v, kv_dim, 0, kv_dim);
        let mut qs = vec![0.0; n * q_dim];
        qs.par_chunks_exact_mut(q_dim)
            .enumerate()
            .for_each(|(t, qr)| {
                for (hh, qh) in qr.chunks_exact_mut(hd).enumerate() {
                    ops::rmsnorm(qh, &qg[t * 2 * q_dim + hh * 2 * hd..][..hd], &a.q_norm, eps);
                }
                rope.apply(qr, nh, pos + t);
            });
        k.par_chunks_exact_mut(kv_dim)
            .enumerate()
            .for_each(|(t, kr)| {
                for kh in kr.chunks_exact_mut(hd) {
                    let src = kh.to_vec();
                    ops::rmsnorm(kh, &src, &a.k_norm, eps);
                }
                rope.apply(kr, nkv, pos + t);
            });
        kc.push(&k);
        vc.push(&v);

        // Each query's positions: every one up to its own, or the blocks the indexer picks.
        let keep_blocks = q.top_k / ratio;
        // A list of one range, every position: a list of ranges, not a range's positions.
        #[allow(clippy::single_range_in_vec_init)]
        let all = |t: usize| vec![0..pos + t + 1];
        let ranges: Vec<Vec<Range<usize>>> = match &a.indexer {
            Some(ind) if (pos + n) / ratio > keep_blocks => {
                let qi = self.index_queries(ind, q, ratio, ix, h, pos, n);
                let (di, ih) = (q.idx_dim, q.idx_heads);
                let blocks = &ix.blocks;
                let scale = 1.0 / (di as f32).sqrt();
                (0..n)
                    .into_par_iter()
                    .map(|t| {
                        let p = pos + t + 1;
                        let nv = p / ratio;
                        if nv <= keep_blocks {
                            return all(t);
                        }
                        let qt = &qi[t * ih * di..][..ih * di];
                        let score: Vec<f32> = blocks[..nv * di]
                            .chunks_exact(di)
                            .map(|b| {
                                qt.chunks_exact(di)
                                    .map(|qh| simd::dot(qh, b).max(0.0))
                                    .sum::<f32>()
                                    * scale
                            })
                            .collect();
                        let mut order: Vec<usize> = (0..nv).collect();
                        order.sort_by(|&x, &y| score[y].total_cmp(&score[x]).then(x.cmp(&y)));
                        let mut kept = order[..keep_blocks].to_vec();
                        kept.sort_unstable();
                        let mut r: Vec<Range<usize>> = Vec::new();
                        for b in kept {
                            match r.last_mut() {
                                Some(l) if l.end == b * ratio => l.end += ratio,
                                _ => r.push(b * ratio..(b + 1) * ratio),
                            }
                        }
                        let tail = p - p % ratio..p;
                        match r.last_mut() {
                            Some(l) if l.end == tail.start => l.end = tail.end,
                            _ if tail.is_empty() => {}
                            _ => r.push(tail),
                        }
                        r
                    })
                    .collect()
            }
            Some(ind) => {
                // The blocks are kept up to date even while every one is attended to.
                self.index_queries(ind, q, ratio, ix, h, pos, 0);
                (0..n).map(all).collect()
            }
            None => (0..n).map(all).collect(),
        };

        let group = nh / nkv;
        let scale = 1.0 / (hd as f32).sqrt();
        let (kc, vc) = (&*kc, &*vc);
        let mut att = vec![0.0; n * q_dim];
        att.par_chunks_mut(hd)
            .zip(qs.par_chunks(hd))
            .enumerate()
            .for_each_init(
                || (Vec::new(), Vec::new()),
                |(scores, tmp), (j, (o, qh))| {
                    let (t, hh) = (j / nh, j % nh);
                    let at = (hh / group) * hd;
                    let r = &ranges[t];
                    scores.resize(r.iter().map(|r| r.len()).sum(), 0.0);
                    let mut s = 0;
                    for r in r {
                        kc.dots(
                            at + r.start * kv_dim,
                            kv_dim,
                            qh,
                            &mut scores[s..s + r.len()],
                        );
                        s += r.len();
                    }
                    scores.iter_mut().for_each(|s| *s *= scale);
                    ops::softmax(scores);
                    weighted_ranges(vc, r, at, kv_dim, scores, o, tmp);
                    let gate = &qg[t * 2 * q_dim + hh * 2 * hd + hd..][..hd];
                    o.iter_mut().zip(gate).for_each(|(o, &g)| *o *= sigmoid(g));
                },
            );
        self.matmul(&a.wo, &att, out, n);
    }

    /// Adds this pass's keys to the indexer's (pooling the blocks they complete), and returns
    /// the indexer's queries for the first `nq` rows, normed and rotated.
    #[allow(clippy::too_many_arguments)]
    fn index_queries(
        &self,
        ind: &Indexer,
        q: &Config4,
        ratio: usize,
        ix: &mut IndexState,
        h: &[f32],
        pos: usize,
        nq: usize,
    ) -> Vec<f32> {
        let c = &self.cfg;
        let (di, ih) = (q.idx_dim, q.idx_heads);
        let n = h.len() / c.n_embd;
        let rope = Rope {
            head_dim: di,
            rope_dim: c.rope_dim,
            theta: c.rope_theta,
            neox: true,
            freq_factors: None,
        };
        let mut k = vec![0.0; n * di];
        self.matmul(&ind.k, h, &mut k, n);
        ix.raw.extend_from_slice(&k);
        // A block's key: the mean of its positions' keys, normed, rotated to its first position.
        let mut mean = vec![0.0; di];
        while (ix.blocks.len() / di + 1) * ratio <= ix.raw.len() / di {
            let b = ix.blocks.len() / di;
            mean.fill(0.0);
            for r in ix.raw[b * ratio * di..][..ratio * di].chunks_exact(di) {
                ops::add_assign(&mut mean, r);
            }
            mean.iter_mut().for_each(|m| *m /= ratio as f32);
            let mut pk = vec![0.0; di];
            ops::rmsnorm(&mut pk, &mean, &ind.k_norm, c.rms_eps);
            rope.apply(&mut pk, 1, b * ratio);
            ix.blocks.extend_from_slice(&pk);
        }
        let mut qi = vec![0.0; nq * ih * di];
        if nq > 0 {
            self.matmul(&ind.q, &h[..nq * c.n_embd], &mut qi, nq);
            qi.par_chunks_exact_mut(ih * di)
                .enumerate()
                .for_each(|(t, r)| {
                    for qh in r.chunks_exact_mut(di) {
                        let src = qh.to_vec();
                        ops::rmsnorm(qh, &src, &ind.q_norm, c.rms_eps);
                    }
                    rope.apply(r, ih, pos + t);
                });
        }
        qi
    }

    /// Has the system read the n-gram embedding's table rows for the tokens `at` of `tokens`, which start a
    /// session: 16 of them a token, from all over 11.5 GB with Qwen4-35B-A3B.
    pub(super) fn ple_touch(&self, tokens: &[u32], at: Range<usize>) {
        let (Some(pc), Some(w)) = (
            self.cfg.qwen4.as_ref().and_then(|q| q.ple.as_ref()),
            self.qwen4.as_ref().and_then(|w| w.table.as_ref()),
        ) else {
            return;
        };
        let table = self.mat(w);
        // Each waits for the disk, not for a core; the pool's threads have the pass to serve.
        std::thread::scope(|s| {
            for first in 0..TOUCH_THREADS {
                let (table, at) = (&table, at.clone());
                s.spawn(move || {
                    for t in at.skip(first).step_by(TOUCH_THREADS) {
                        for r in ngram_rows(pc, tokens, t, t) {
                            std::hint::black_box(table.row(r as usize)[0]);
                        }
                    }
                });
            }
        });
    }

    /// The n-gram embedding's table rows for the last `n` tokens of `hist`, at positions
    /// `pos..`: `pc.heads()` rows of `pc.dim` per token.
    pub(crate) fn ple_emb(
        &self,
        pc: &PleConfig,
        w: &Weights,
        hist: &[u32],
        pos: usize,
        n: usize,
    ) -> Vec<f32> {
        let table = self.mat(w.table.as_ref().expect("n-gram table"));
        let n_in = pc.heads() * pc.dim;
        let first = hist.len() - n;
        let mut emb = vec![0.0; n * n_in];
        emb.par_chunks_exact_mut(n_in)
            .enumerate()
            .for_each(|(t, e)| {
                for (r, row) in ngram_rows(pc, hist, first + t, pos + t)
                    .into_iter()
                    .zip(e.chunks_exact_mut(pc.dim))
                {
                    table.dequantize_row_into(r as usize, row);
                }
            });
        emb
    }

    #[allow(clippy::too_many_arguments)]
    fn q4_ple(
        &self,
        ple: &Ple,
        pc: &PleConfig,
        q: &Config4,
        tail: &mut [f32],
        x: &mut [f32],
        emb: &[f32],
        n: usize,
    ) {
        let d = self.cfg.n_embd;
        let wide = q.hc * d;
        let eps = self.cfg.rms_eps;
        let mut key = vec![0.0; n * wide];
        let mut value = vec![0.0; n * d];
        self.matmuls(
            &mut [(&ple.key, emb, &mut key), (&ple.value, emb, &mut value)],
            n,
        );
        let rd = 1.0 / (d as f32).sqrt();
        let mut gated = vec![0.0; n * wide];
        gated
            .par_chunks_exact_mut(d)
            .enumerate()
            .with_min_len(per_task(d))
            .for_each(|(i, g)| {
                let (t, s) = (i / q.hc, i % q.hc);
                let w = s * d..(s + 1) * d;
                let (mut kn, mut qn) = (vec![0.0; d], vec![0.0; d]);
                ops::rmsnorm(&mut kn, &key[i * d..][..d], &ple.norm_key[w.clone()], eps);
                ops::rmsnorm(&mut qn, &x[i * d..][..d], &ple.norm_query[w], eps);
                let sc = simd::dot(&kn, &qn) * rd;
                let sign = if sc > 0.0 {
                    1.0
                } else if sc < 0.0 {
                    -1.0
                } else {
                    0.0
                };
                let gate = sigmoid(sign * sc.abs().max(1e-6).sqrt());
                g.iter_mut()
                    .zip(&value[t * d..][..d])
                    .for_each(|(g, &v)| *g = v * gate);
            });
        let mut normed = vec![0.0; n * wide];
        normed
            .par_chunks_exact_mut(d)
            .zip(gated.par_chunks_exact(d))
            .enumerate()
            .with_min_len(per_task(d))
            .for_each(|(i, (o, g))| {
                let s = i % q.hc;
                ops::rmsnorm(o, g, &ple.norm_conv[s * d..(s + 1) * d], eps)
            });
        let inp = with_tail(tail, &normed);
        causal_conv(&inp, &ple.conv, pc.ngram, wide, &mut normed);
        x.par_iter_mut()
            .zip(&gated)
            .zip(&normed)
            .with_min_len(per_task(1))
            .for_each(|((x, &g), &c)| *x += g + ops::silu(c));
    }
}

/// Adds a layer's output back into the residual ([`hc_combine`], or a plain add).
fn residual_out(r: &Residual, x: &mut [f32], out: &[f32], inj: &[f32], hc: usize, d: usize) {
    match r {
        Residual::Hc(_) => hc_combine(x, out, inj, hc, d),
        Residual::Norm(_) => ops::add_assign(x, out),
    }
}

/// Value residual over `v`'s rows of `stride` values, each holding a layer's values at
/// `at..at + width`: with a mix, λ0·v + λ1·v0; without, the first layer of a kind leaves its
/// values in `v0` (an empty `v0`) for the later ones. `v0` is None where there is no value
/// residual (Qwen4).
fn value_residual(
    mix: Option<[f32; 2]>,
    v0: Option<&mut Vec<f32>>,
    v: &mut [f32],
    stride: usize,
    at: usize,
    width: usize,
) {
    let Some(v0) = v0 else { return };
    let n = v.len() / stride;
    let rows = v.chunks_exact_mut(stride).map(|r| &mut r[at..at + width]);
    match mix {
        Some([a, b]) => {
            assert_eq!(v0.len(), n * width, "values to mix in");
            for (r, z) in rows.zip(v0.chunks_exact(width)) {
                r.iter_mut().zip(z).for_each(|(r, &z)| *r = a * *r + b * z);
            }
        }
        None if v0.is_empty() => rows.for_each(|r| v0.extend_from_slice(r)),
        None => {}
    }
}

/// `x[t][s] += 2 sigmoid(inj[t][s]) · out[t]` for each row `t` and stream `s` of `d` values.
fn hc_combine(x: &mut [f32], out: &[f32], inj: &[f32], hc: usize, d: usize) {
    x.par_chunks_exact_mut(d)
        .enumerate()
        .with_min_len(per_task(d))
        .for_each(|(i, xs)| {
            let w = 2.0 * sigmoid(inj[i]);
            let t = i / hc;
            xs.iter_mut()
                .zip(&out[t * d..][..d])
                .for_each(|(x, &o)| *x += w * o);
        });
}

/// The table rows of the n-gram embedding at `hist[i]`, position `pos`: each n-gram of 2 to
/// `ngram` tokens ending there hashes to `per` rows. An EOS, or the start of the sequence,
/// cuts the n-gram: it and every token before it read as EOS.
fn ngram_rows(pc: &PleConfig, hist: &[u32], i: usize, pos: usize) -> Vec<u64> {
    let mut ctx = vec![hist[i]];
    let mut cut = false;
    for s in 1..pc.ngram {
        let tok = if s <= pos && !cut {
            hist[i - s]
        } else {
            pc.eos
        };
        cut = cut || s > pos || tok == pc.eos;
        ctx.push(if cut { pc.eos } else { tok });
    }
    let mut rows = Vec::with_capacity(pc.heads());
    for len in 2..=pc.ngram {
        let mixed = ctx[..len]
            .iter()
            .zip(&pc.mult)
            .fold(0u64, |m, (&t, &k)| m ^ (t as u64).wrapping_mul(k));
        for g in 0..pc.per {
            let h = (len - 2) * pc.per + g;
            rows.push(mixed % pc.sizes[h] + pc.offsets[h]);
        }
    }
    rows
}

/// The residual streams of tokens whose embeddings are `e` (`d` values a token): `hc` copies
/// of each.
fn spread(e: &[f32], d: usize, hc: usize) -> Vec<f32> {
    let mut x = vec![0.0; e.len() * hc];
    for (streams, e) in x.chunks_exact_mut(hc * d).zip(e.chunks_exact(d)) {
        streams
            .chunks_exact_mut(d)
            .for_each(|s| s.copy_from_slice(e));
    }
    x
}

#[cfg(all(test, feature = "metal", target_os = "macos"))]
mod tests {
    use crate::Engine;

    /// A mark changes nothing in its pass, and the session can go back to it as if a pass had
    /// ended there.
    #[test]
    fn a_pass_keeps_the_state_at_its_mark() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
        let mut e = Engine::load(format!("{dir}/tiny_qwen4.gguf")).expect("load fixture");
        e.model.precise = true;
        crate::backend::attach(&mut e.model, usize::MAX).expect("attach");
        let m = &e.model;
        assert!(m.marks());
        let tokens: Vec<u32> = (0..40).map(|i| 3 + i * 7 % 50).collect();
        let (before, tokens) = tokens.split_at(5);
        let close = |a: &[f32], b: &[f32], what: &str| {
            let off = a.iter().zip(b).map(|(a, b)| (a - b).abs());
            assert!(off.fold(0.0, f32::max) < 1e-4, "{what}");
        };
        let start = || {
            let mut s = e.new_session(256);
            m.forward_batch(&mut s, before, false);
            s
        };
        let want = m.forward_batch(&mut start(), tokens, true).expect("logits");
        for mark in [1, 2, 8, 17, 31, 34] {
            let mut s = start();
            let got = m.forward_marked(&mut s, tokens, 1, &[mark]);
            close(&got.expect("logits"), &want, &format!("mark {mark}"));
            let at = before.len() + mark;
            s.truncate(at, m.cfg.kv_dim());
            assert_eq!(s.resume_at(at), at, "mark {mark}");
            let again = m.forward_batch(&mut s, &tokens[mark..], true);
            close(&again.expect("logits"), &want, &format!("after {mark}"));
        }
        let marks = [3, 4, 20];
        let mut s = start();
        let got = m.forward_marked(&mut s, tokens, 1, &marks);
        close(&got.expect("logits"), &want, "three marks");
        for mark in marks.into_iter().rev() {
            let at = before.len() + mark;
            s.truncate(at, m.cfg.kv_dim());
            assert_eq!(s.resume_at(at), at, "mark {mark} of three");
            let again = m.forward_batch(&mut s, &tokens[mark..], true);
            close(
                &again.expect("logits"),
                &want,
                &format!("after {mark} of three"),
            );
        }
    }
}
