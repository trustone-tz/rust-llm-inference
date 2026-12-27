//! Qwen4 (`qwen4exp`) on Metal: the leading layers over the residual streams, as the CPU runs
//! them (`model/qwen4.rs`), queued as one batch a pass. The MoE FFN is the one other models
//! run. A DeltaNet layer's state (a matrix per value head) and conv inputs stay on the GPU
//! between passes; the n-gram embedding's table rows are gathered on the CPU and uploaded.
//!
//! An attention layer with an indexer keeps its keys (each position's, and each complete
//! block's, pooled) on the GPU too; past `top_k` positions each query attends to the blocks
//! they pick, as on the CPU. The recurrent state is copied whenever the CPU's state takes a
//! checkpoint, and a pass that starts before what the state has taken in starts from the copy
//! at its position (what is indexed by position, the KV cache and the indexer's keys, is
//! simply written again).

use super::{KV_INITIAL, Kv, Metal, Scratch, ffn, gpu_expert_strides, gpu_routes, mm};
use crate::config::Arch;
use crate::config::Qwen4 as Config4;
use crate::model::qwen4::{HcMix, Mixer, Residual, Weights, replaced};
use crate::model::{Ffn, Lane, Model, TableRows, Weight};
use crate::prompt_cache::{Reader, put_f32s};
use rli_core::metal::{
    At, AttnParams, Batch, BatchAttnParams, Blocks, DeltaShape, Gpu, GpuBuf, Heads, RopeArgs,
};
use std::ops::Range;
use std::sync::Mutex;

enum Mixer4 {
    Delta {
        conv: GpuBuf,
        dt_bias: GpuBuf,
        a: GpuBuf,
        norm: GpuBuf,
        /// Lengths of the state and of the conv's tail.
        state: usize,
        tail: usize,
    },
    Attn {
        q_norm: GpuBuf,
        k_norm: GpuBuf,
        /// The indexer's query and key norms.
        index: Option<(GpuBuf, GpuBuf)>,
    },
}

struct Ple4 {
    norm_key: GpuBuf,
    norm_query: GpuBuf,
    norm_conv: GpuBuf,
    conv: GpuBuf,
    tail: usize,
}

struct Layer4 {
    hc_attn: GpuBuf,
    hc_ffn: GpuBuf,
    mixer: Mixer4,
    ple: Option<Ple4>,
    expert_strides: Option<[usize; 3]>,
}

pub(super) struct Q4Gpu {
    layers: Vec<Layer4>,
    /// The output's hyper-connection norm, when every layer is offloaded.
    out_hc: Option<GpuBuf>,
    /// Allocated for the longest pass seen.
    scratch: Mutex<Option<(Scratch, Bufs)>>,
}

impl Q4Gpu {
    pub(super) fn len(&self) -> usize {
        self.layers.len()
    }

    /// Each offloaded layer's KV row size: none for DeltaNet layers.
    pub(super) fn kv_dims(&self, kv_dim: usize) -> Vec<usize> {
        let dim = |l: &Layer4| match l.mixer {
            Mixer4::Attn { .. } => kv_dim,
            Mixer4::Delta { .. } => 0,
        };
        self.layers.iter().map(dim).collect()
    }
}

/// Qwen4's buffers beside [`Scratch`], for up to `cap` tokens.
struct Bufs {
    cap: usize,
    /// The residual streams, `hc * n_embd` a token.
    x: GpuBuf,
    /// The streams normed, and their mixing weights.
    xn: GpuBuf,
    g: GpuBuf,
    /// The low-rank map down (the streams' output weights last), and its activation.
    lo: GpuBuf,
    act: GpuBuf,
    /// The block's output, before it goes into the streams.
    out: GpuBuf,
    /// Three general buffers: DeltaNet's projection, conv output and recurrence output; the
    /// attention's queries and gates; the n-gram embedding's keys, normed gate and conv output.
    a: GpuBuf,
    b: GpuBuf,
    c: GpuBuf,
    ba: GpuBuf,
    emb: GpuBuf,
    val: GpuBuf,
    /// The indexer's queries, and the key blocks each keeps (u32).
    qi: GpuBuf,
    sel: GpuBuf,
    /// minigpt-hybrid's value residual: the values of the first DeltaNet layer and of the first
    /// attention layer, for the later layers of their kind in the same pass.
    v0: [GpuBuf; 2],
}

impl Bufs {
    fn new(gpu: &Gpu, model: &Model, q: &Config4, cap: usize) -> Self {
        let c = &model.cfg;
        let (d, wide) = (c.n_embd, q.hc * c.n_embd);
        let (kd, vd) = (q.dk * q.n_k, q.dk * q.n_v);
        let ch = 2 * kd + vd;
        let n_in = q.ple.as_ref().map_or(0, |p| p.heads() * p.dim);
        Bufs {
            cap,
            x: gpu.alloc(cap * wide),
            xn: gpu.alloc(cap * wide),
            g: gpu.alloc(cap * wide),
            lo: gpu.alloc(cap * (q.hc_rank + q.hc)),
            act: gpu.alloc(cap * q.hc_rank),
            out: gpu.alloc(cap * d),
            a: gpu.alloc(cap * (ch + vd).max(2 * c.q_dim()).max(wide)),
            b: gpu.alloc(cap * ch.max(wide)),
            c: gpu.alloc(cap * vd.max(wide)),
            ba: gpu.alloc(cap * 2 * q.n_v),
            emb: gpu.alloc(cap * n_in),
            val: gpu.alloc(cap * d),
            qi: gpu.alloc(cap * q.idx_heads * q.idx_dim),
            sel: gpu.alloc(cap * keep_blocks(q).unwrap_or(0)),
            v0: if c.arch == Arch::MiniGptHybrid {
                [gpu.alloc(cap * vd), gpu.alloc(cap * c.kv_dim())]
            } else {
                [gpu.alloc(1), gpu.alloc(1)]
            },
        }
    }
}

/// The key blocks a query keeps: the most any layer's `top_k` holds.
fn keep_blocks(q: &Config4) -> Option<usize> {
    let ratios = q.ratio.iter().zip(&q.recurrent).filter(|(_, rec)| !**rec);
    ratios.map(|(&r, _)| q.top_k / r).max()
}

/// A session's state on the GPU: the attention layers' KV cache, each DeltaNet layer's state
/// and conv tail, and the n-gram conv's tail.
pub(super) struct State4 {
    kv: Kv,
    delta: Vec<Option<(GpuBuf, GpuBuf)>>,
    /// Each indexed layer's keys, a row per position and per complete block, for `index_cap`
    /// positions.
    index: Vec<Option<(GpuBuf, GpuBuf)>>,
    index_cap: usize,
    /// Every query's score of every block, in a pass that picks blocks.
    scores: Option<GpuBuf>,
    ple_tail: Option<GpuBuf>,
    /// Positions taken in.
    done: usize,
    /// Copies of the recurrent buffers (`recurrent`'s order) at earlier positions, oldest first,
    /// and whether each was taken before guesses.
    checkpoints: Vec<(usize, bool, Vec<Vec<f32>>)>,
}

/// Adds a copy of `state`, as it is at `pos`, in place of the checkpoint it [`replaced`].
fn add_checkpoint<'a>(
    checkpoints: &mut Vec<(usize, bool, Vec<Vec<f32>>)>,
    pos: usize,
    guess: bool,
    state: impl Iterator<Item = &'a GpuBuf>,
) {
    // The one replaced lends its memory: 63 MB of fresh pages cost more than the copy.
    let old = replaced(checkpoints, |c| c.1, guess);
    let mut copy = old.map_or(Vec::new(), |(.., copy)| copy);
    for (i, b) in state.enumerate() {
        // SAFETY: every pass waits for the GPU, so none is in flight between calls.
        let b = unsafe { b.as_slice() };
        match copy.get_mut(i) {
            Some(to) => to.copy_from_slice(b),
            None => copy.push(b.to_vec()),
        }
    }
    checkpoints.push((pos, guess, copy));
}

impl State4 {
    /// The buffers a checkpoint copies: each DeltaNet layer's state and conv tail, and the
    /// n-gram conv's tail.
    fn recurrent(&self) -> impl Iterator<Item = &GpuBuf> {
        let delta = self.delta.iter().flatten().flat_map(|(s, t)| [s, t]);
        delta.chain(&self.ple_tail)
    }

    /// Copies the recurrent state at `done`, keeping those `qwen4::State::checkpoint` does.
    pub(super) fn checkpoint(&mut self, pos: usize, guess: bool) {
        if let Some(c) = self.checkpoints.iter_mut().find(|c| c.0 == pos) {
            c.1 &= guess;
            return;
        }
        assert_eq!(pos, self.done, "a checkpoint of another position's state");
        let mut kept = std::mem::take(&mut self.checkpoints);
        add_checkpoint(&mut kept, pos, guess, self.recurrent());
        self.checkpoints = kept;
    }

    /// Each indexed layer's keys for positions `at`, and for the blocks they complete.
    fn index_rows(&self, q: &Config4, at: Range<usize>) -> impl Iterator<Item = &mut [f32]> {
        assert!(at.end <= self.index_cap || self.index.iter().all(Option::is_none));
        let layers = self.index.iter().zip(&q.ratio);
        layers.flat_map(move |(ix, &r)| {
            let (d, at) = (q.idx_dim, at.clone());
            ix.iter().flat_map(move |(raw, blocks)| {
                // SAFETY: every pass waits for the GPU, so none is in flight between calls, and
                // each buffer is given out once.
                let (raw, blocks) = unsafe { (raw.as_mut_slice(), blocks.as_mut_slice()) };
                [
                    &mut raw[at.start * d..at.end * d],
                    &mut blocks[at.start / r * d..at.end / r * d],
                ]
            })
        })
    }

    pub(super) fn save_rows(&self, model: &Model, at: Range<usize>, out: &mut Vec<u8>) {
        let q = model.cfg.qwen4.as_ref().expect("Qwen4 config");
        self.kv.save_rows(at.clone(), out);
        self.index_rows(q, at).for_each(|v| put_f32s(out, v));
    }

    pub(super) fn load_rows(
        &mut self,
        m: &Metal,
        model: &Model,
        at: Range<usize>,
        r: &mut Reader<'_>,
    ) -> Option<()> {
        let q = model.cfg.qwen4.as_ref().expect("Qwen4 config");
        self.kv.load_rows(m, at.clone(), r)?;
        self.reserve(m, q, at.end, 0);
        self.index_rows(q, at).try_for_each(|v| r.f32s(v))
    }

    /// The state at `at`: the end, or a checkpoint.
    pub(super) fn save_recurrent(&self, at: usize, out: &mut Vec<u8>) {
        if at != self.done {
            let c = self.checkpoints.iter().find(|c| c.0 == at);
            let (.., copy) = c.expect("a checkpoint there");
            return copy.iter().for_each(|b| put_f32s(out, b));
        }
        // SAFETY: as in `checkpoint`.
        self.recurrent()
            .for_each(|b| put_f32s(out, unsafe { b.as_slice() }));
    }

    pub(super) fn load_recurrent(&mut self, pos: usize, r: &mut Reader<'_>) -> Option<()> {
        // SAFETY: as in `checkpoint`.
        self.recurrent()
            .try_for_each(|b| r.f32s(unsafe { b.as_mut_slice() }))?;
        self.done = pos;
        self.checkpoint(pos, false);
        Some(())
    }

    /// Goes back to the checkpoint at `pos` (or to the start), the one the CPU's state went
    /// back to, dropping those after it.
    fn rewind(&mut self, pos: usize) {
        assert!(
            pos < self.done,
            "a pass at {pos} past the {} taken in",
            self.done
        );
        self.checkpoints.retain(|c| c.0 <= pos);
        let saved = match self.checkpoints.last() {
            Some((at, _, saved)) if *at == pos => Some(saved),
            None if pos == 0 => None,
            _ => panic!("no checkpoint of Qwen4's state on Metal at {pos}"),
        };
        for (i, b) in self.recurrent().enumerate() {
            // SAFETY: as in `checkpoint`.
            let to = unsafe { b.as_mut_slice() };
            match &saved {
                Some(s) => to.copy_from_slice(&s[i]),
                None => to.fill(0.0),
            }
        }
        self.done = pos;
    }

    /// Makes room for the indexer's keys at positions `0..need` and, for `n` queries that pick
    /// blocks, their scores, keeping what is there.
    fn reserve(&mut self, m: &Metal, q: &Config4, need: usize, n: usize) {
        if need > self.index_cap {
            let cap = need.max(2 * self.index_cap).min(self.kv.max_ctx);
            for (l, ix) in self.index.iter_mut().enumerate() {
                if let Some((raw, blocks)) = ix {
                    let new = (
                        m.gpu.alloc(cap * q.idx_dim),
                        m.gpu.alloc(cap / q.ratio[l] * q.idx_dim),
                    );
                    // SAFETY: every pass waits for the GPU, so none is in flight between calls.
                    unsafe {
                        new.0.as_mut_slice()[..raw.len()].copy_from_slice(raw.as_slice());
                        new.1.as_mut_slice()[..blocks.len()].copy_from_slice(blocks.as_slice());
                    }
                    *ix = Some(new);
                }
            }
            self.index_cap = cap;
        }
        let scores = (self.index.iter().enumerate())
            .filter(|(l, ix)| ix.is_some() && need / q.ratio[*l] > q.top_k / q.ratio[*l])
            .map(|(l, _)| n * (need / q.ratio[l]))
            .max()
            .unwrap_or(0);
        let have = self.scores.as_ref().map_or(0, |s| s.len());
        if have < scores {
            self.scores = Some(m.gpu.alloc(scores.max(2 * have)));
        }
    }
}

pub(super) fn new_state(m: &Metal, max_ctx: usize) -> State4 {
    let q4 = m.q4.as_ref().expect("Qwen4 offload");
    let delta = q4
        .layers
        .iter()
        .map(|l| match l.mixer {
            Mixer4::Delta { state, tail, .. } => Some((m.gpu.alloc(state), m.gpu.alloc(tail))),
            Mixer4::Attn { .. } => None,
        })
        .collect();
    let index = q4
        .layers
        .iter()
        .map(|l| match l.mixer {
            Mixer4::Attn { index: Some(_), .. } => Some((m.gpu.alloc(0), m.gpu.alloc(0))),
            _ => None,
        })
        .collect();
    let ple_tail = q4.layers.iter().find_map(|l| l.ple.as_ref());
    State4 {
        kv: Kv::new(m, KV_INITIAL.min(max_ctx), max_ctx),
        delta,
        index,
        index_cap: 0,
        scores: None,
        ple_tail: ple_tail.map(|p| m.gpu.alloc(p.tail)),
        done: 0,
        checkpoints: Vec::new(),
    }
}

/// Each layer's matrices the GPU reads.
pub(super) fn layer_weights(w: &Weights, experts: bool) -> Vec<Vec<&Weight>> {
    w.layers
        .iter()
        .map(|l| {
            let mut v = Vec::new();
            for r in [&l.hc_attn, &l.hc_ffn] {
                if let Residual::Hc(m) = r {
                    v.extend([&m.down, &m.up]);
                }
            }
            match &l.mixer {
                Mixer::Delta(d) => v.extend([&d.qkvz, &d.ba, &d.out]),
                Mixer::Attn(a) => {
                    v.extend([&a.wq, &a.wk, &a.wv, &a.wo]);
                    if let Some(ix) = &a.indexer {
                        v.extend([&ix.q, &ix.k]);
                    }
                }
            }
            if let Some(p) = &l.ple {
                v.extend([&p.key, &p.value]);
            }
            v.extend(super::ffn_weights(&l.ffn, experts));
            v
        })
        .collect()
}

/// The matrices before the output head.
pub(super) fn head_weights(w: &Weights) -> Vec<&Weight> {
    match &w.out_hc {
        Residual::Hc(m) => vec![&m.down, &m.up],
        Residual::Norm(_) => Vec::new(),
    }
}

/// The norm before a block or the head: the hyper-connection's, or minigpt-hybrid's pre-norm.
fn norm_of(r: &Residual) -> &[f32] {
    match r {
        Residual::Hc(m) => &m.norm,
        Residual::Norm(w) => w,
    }
}

pub(super) fn attach(gpu: &Gpu, model: &Model, n: usize) -> Q4Gpu {
    let w = model.qwen4.as_deref().expect("Qwen4 weights");
    let c = &model.cfg;
    let q = c.qwen4.as_ref().expect("Qwen4 config");
    let ch = 2 * q.dk * q.n_k + q.dk * q.n_v;
    let layers = w.layers[..n]
        .iter()
        .map(|l| Layer4 {
            hc_attn: gpu.upload(norm_of(&l.hc_attn)),
            hc_ffn: gpu.upload(norm_of(&l.hc_ffn)),
            mixer: match &l.mixer {
                Mixer::Delta(d) => Mixer4::Delta {
                    conv: gpu.upload(&d.conv),
                    dt_bias: gpu.upload(&d.dt_bias),
                    a: gpu.upload(&d.a),
                    norm: gpu.upload(&d.norm),
                    state: q.n_v * q.dk * q.dk,
                    tail: (q.conv - 1) * ch,
                },
                Mixer::Attn(a) => Mixer4::Attn {
                    q_norm: gpu.upload(&a.q_norm),
                    k_norm: gpu.upload(&a.k_norm),
                    index: (a.indexer.as_ref())
                        .map(|ix| (gpu.upload(&ix.q_norm), gpu.upload(&ix.k_norm))),
                },
            },
            ple: l.ple.as_ref().zip(q.ple.as_ref()).map(|(p, pc)| Ple4 {
                norm_key: gpu.upload(&p.norm_key),
                norm_query: gpu.upload(&p.norm_query),
                norm_conv: gpu.upload(&p.norm_conv),
                conv: gpu.upload(&p.conv),
                tail: (pc.conv - 1) * pc.ngram * q.hc * c.n_embd,
            }),
            expert_strides: gpu_expert_strides(gpu, &l.ffn),
        })
        .collect();
    Q4Gpu {
        layers,
        out_hc: (n == c.n_layer).then(|| gpu.upload(norm_of(&w.out_hc))),
        scratch: Mutex::new(None),
    }
}

/// [`crate::model::Accelerator::forward_streams`].
#[allow(clippy::too_many_arguments)]
/// A session's tokens in a pass: rows `first..first + n`, at positions `pos..`.
struct Part<'a> {
    st: &'a State4,
    first: usize,
    n: usize,
    pos: usize,
}

impl Part<'_> {
    /// Where the indexer's block scores go, in a layer that picks blocks.
    fn scores(&self) -> &GpuBuf {
        self.st.scores.as_ref().expect("reserved for the pass")
    }
}

/// A pass over the tokens of each of `lanes`, one after another in `xs`. With several lanes,
/// `logits` are for every token and there are no `marks`.
pub(super) fn forward(
    m: &Metal,
    model: &Model,
    lanes: &mut [Lane<'_>],
    xs: &mut Vec<f32>,
    ple: Option<TableRows<'_>>,
    logits: Option<&mut [f32]>,
    marks: &[usize],
) -> bool {
    let q4 = m.q4.as_ref().expect("Qwen4 offload");
    let c = &model.cfg;
    let q = c.qwen4.as_ref().expect("Qwen4 config");
    let (d, wide) = (c.n_embd, q.hc * c.n_embd);
    let n = xs.len() / d;
    let mut states: Vec<(&mut State4, usize, usize)> = (lanes.iter_mut())
        .map(|l| {
            let st = l.state.downcast_mut::<State4>();
            (st.expect("state created by this accelerator"), l.pos, l.n)
        })
        .collect();
    for (st, pos, n) in &mut states {
        if *pos != st.done {
            st.rewind(*pos);
        }
        st.kv.reserve(m, *pos + *n);
        st.reserve(m, q, *pos + *n, *n);
    }
    let mut first = 0;
    let parts: Vec<Part<'_>> = (states.iter())
        .map(|(st, pos, n)| {
            let part = Part {
                st,
                first,
                n: *n,
                pos: *pos,
            };
            first += n;
            part
        })
        .collect();
    assert_eq!(first, n);
    let vocab = model.output.rows;
    let logits = logits.filter(|_| m.covers_all);
    let rows = logits.as_ref().map_or(0, |l| l.len() / vocab);
    assert!(parts.len() == 1 || rows == n && marks.is_empty());
    let mut guard = q4.scratch.lock().unwrap_or_else(|p| p.into_inner());
    // With layers left to the CPU the model doesn't fit in memory, and what a prompt's buffers
    // hold is taken from the weights a reply reads.
    if n == 1 && !m.covers_all && guard.as_ref().is_some_and(|(s, _)| s.cap > 1) {
        *guard = None;
    }
    if guard
        .as_ref()
        .is_none_or(|(s, _)| s.cap < n || s.logit_rows < rows.max(1))
    {
        let (cap, have) = guard
            .as_ref()
            .map_or((0, 0), |(s, _)| (s.cap, s.logit_rows));
        let (cap, vocab) = (n.max(cap), if m.covers_all { vocab } else { 0 });
        *guard = None; // its memory first
        let s = Scratch::new(&m.gpu, c, m.max_ff, vocab, cap, rows.max(1).max(have));
        *guard = Some((s, Bufs::new(&m.gpu, model, q, cap)));
    }
    let (s, bf) = guard.as_ref().expect("allocated above");
    assert!(n <= bf.cap);
    // SAFETY: the scratch lock is held and no GPU work is in flight.
    unsafe {
        let x = &mut bf.x.as_mut_slice()[..n * wide];
        for (streams, e) in x.chunks_exact_mut(wide).zip(xs.chunks_exact(d)) {
            streams
                .chunks_exact_mut(d)
                .for_each(|s| s.copy_from_slice(e));
        }
    }
    // The recurrent state as it is at each mark, for as long as it isn't copied.
    let mid: Vec<(usize, Vec<GpuBuf>)> = (marks.iter())
        .map(|&k| {
            (
                k,
                parts[0]
                    .st
                    .recurrent()
                    .map(|b| m.gpu.alloc(b.len()))
                    .collect(),
            )
        })
        .collect();
    m.reading_ahead(model, n, || {
        run(m, q4, model, &parts, s, bf, n, rows, ple, &mid);
    });
    for (k, mid) in &mid {
        let (st, pos, _) = &mut states[0];
        add_checkpoint(&mut st.checkpoints, *pos + k, false, mid.iter());
    }
    for (st, pos, n) in &mut states {
        st.done = *pos + *n;
    }
    // With every layer here nothing reads the streams of rows without logits.
    if m.covers_all && rows == 0 {
        return true;
    }
    // SAFETY: `run` waited for the GPU.
    unsafe {
        if let Some(out) = logits {
            out.copy_from_slice(&s.logits.as_slice()[..out.len()]);
            return true;
        }
        xs.resize(n * wide, 0.0);
        xs.copy_from_slice(&bf.x.as_slice()[..n * wide]);
    }
    false
}

/// Mixes the streams of `n` tokens at `x` into one input each, at `h`, and zeroes `bf.out`;
/// `bf.lo` keeps each stream's output weight.
#[allow(clippy::too_many_arguments)]
fn hc_mix(
    b: &mut Batch<'_>,
    bf: &Bufs,
    mix: &HcMix,
    norm: &GpuBuf,
    x: At<'_>,
    h: At<'_>,
    n: usize,
    q: &Config4,
    d: usize,
    eps: f32,
) {
    let (xn, lo, act, g) = (At(&bf.xn, 0), At(&bf.lo, 0), At(&bf.act, 0), At(&bf.g, 0));
    b.rmsnorm_periodic(x, xn, norm, n * q.hc, d, q.hc, eps);
    mm(b, &mix.down, xn, lo, n);
    let rank = mix.up.cols;
    b.hc_silu(lo, act, n, rank, mix.down.rows, 1.0 / q.hc as f32);
    mm(b, &mix.up, act, g, n);
    b.hc_merge(xn, g, h, At(&bf.out, 0), n, d, q.hc);
}

/// A block's input from the residual at `x`, into `h`, with `bf.out` zeroed for the block's
/// output: the streams mixed, or minigpt-hybrid's plain pre-norm.
#[allow(clippy::too_many_arguments)]
fn residual_in(
    b: &mut Batch<'_>,
    bf: &Bufs,
    r: &Residual,
    norm: &GpuBuf,
    x: At<'_>,
    h: At<'_>,
    n: usize,
    q: &Config4,
    d: usize,
    eps: f32,
) {
    match r {
        Residual::Hc(mix) => hc_mix(b, bf, mix, norm, x, h, n, q, d, eps),
        Residual::Norm(_) => {
            b.rmsnorm(x, h, norm, n, d, eps);
            // `h` was just written, so it holds no NaN for the zero times it to keep.
            b.mix(At(&bf.out, 0), h, 0.0, 0.0, n * d);
        }
    }
}

/// The block's output at `out` into the residual at `x`; `inj` holds the streams' weights.
#[allow(clippy::too_many_arguments)]
fn residual_out(
    b: &mut Batch<'_>,
    r: &Residual,
    x: At<'_>,
    out: At<'_>,
    inj: At<'_>,
    n: usize,
    q: &Config4,
    d: usize,
) {
    match r {
        Residual::Hc(m) => b.hc_combine(x, out, inj, n, d, q.hc, m.up.cols, m.down.rows),
        Residual::Norm(_) => b.add(x, out, n * d),
    }
}

#[allow(clippy::too_many_arguments)]
fn run(
    m: &Metal,
    q4: &Q4Gpu,
    model: &Model,
    lanes: &[Part<'_>],
    s: &Scratch,
    bf: &Bufs,
    n: usize,
    rows: usize,
    mut ple: Option<TableRows<'_>>,
    mid: &[(usize, Vec<GpuBuf>)],
) {
    let c = &model.cfg;
    let q = c.qwen4.as_ref().expect("Qwen4 config");
    let w = model.qwen4.as_deref().expect("Qwen4 weights");
    let (d, eps) = (c.n_embd, c.rms_eps);
    let wide = q.hc * d;
    let (x, xb, out) = (At(&bf.x, 0), At(&s.xb, 0), At(&bf.out, 0));
    let mut b = m.gpu.batch();
    b.half = m.kv_half;
    // A recurrent kernel's tokens, as (state, first, count): each session's, and one's alone in
    // parts where the state between is kept.
    let parts: Vec<(&State4, usize, usize)> = if let [lane] = lanes {
        let ends = || mid.iter().map(|m| m.0).chain([n]);
        let starts = [0].into_iter().chain(ends());
        starts
            .zip(ends())
            .map(|(a, z)| (lane.st, a, z - a))
            .collect()
    } else {
        lanes.iter().map(|l| (l.st, l.first, l.n)).collect()
    };
    // Sessions' kernels of one kind run side by side: they share no state. (With one, the first of
    // `lanes` and any of `parts` waits.)
    let beside = |i: usize| i > 0 && lanes.len() > 1;
    // Keeps the state `from`, the `i`th of `State4::recurrent`, after the part that starts at `first`.
    let keep = |b: &mut Batch<'_>, from: &GpuBuf, i: usize, first: usize| {
        if let Some((_, mid)) = mid.iter().find(|m| m.0 > first) {
            let len = from.len();
            let (row, head, off) = (len, len, 0);
            let whole = || Heads { row, head, off };
            b.copy_heads(At(from, 0), whole(), At(&mid[i], 0), whole(), 1, 1, len);
        }
    };
    let mut recurrent = 0;
    // minigpt-hybrid's value residual: the first layer of each kind keeps its values for the rest.
    let hybrid = c.arch == Arch::MiniGptHybrid;
    let first_of = |kind: bool| q.recurrent.iter().position(|&r| r == kind);
    let (first_delta, first_attn) = (first_of(true), first_of(false));
    for (l, (layer, g)) in w.layers.iter().zip(&q4.layers).enumerate() {
        let table = ple.take_if(|_| layer.ple.is_some());
        if l == 1 && n == 1 || l > 0 && table.is_some() {
            b.start(); // a token's first layer runs while the others are queued
        }
        if let Some(rows) = table {
            // The layers before run while these are read.
            let rows = rows();
            // SAFETY: the scratch lock is held, and no work so far reads `emb`.
            unsafe { bf.emb.as_mut_slice()[..rows.len()].copy_from_slice(&rows) };
        }
        if let (Some(p), Some(gp), Some(pc)) = (&layer.ple, &g.ple, &q.ple) {
            let (emb, key, val) = (At(&bf.emb, 0), At(&bf.a, 0), At(&bf.val, 0));
            let (xn, gated, normed) = (At(&bf.xn, 0), At(&bf.c, 0), At(&bf.b, 0));
            mm(&mut b, &p.key, emb, key, n);
            b.free = true;
            mm(&mut b, &p.value, emb, val, n);
            b.rmsnorm_periodic(x, xn, &gp.norm_query, n * q.hc, d, q.hc, eps);
            b.free = false;
            b.rmsnorm_periodic(key, key, &gp.norm_key, n * q.hc, d, q.hc, eps);
            b.ple_gate(key, xn, val, gated, n * q.hc, d, q.hc);
            b.rmsnorm_periodic(gated, normed, &gp.norm_conv, n * q.hc, d, q.hc, eps);
            for (i, &(st, at, n)) in parts.iter().enumerate() {
                let tail = st.ple_tail.as_ref().expect("n-gram conv tail");
                let (x, y) = (At(&bf.b, at * wide), At(&bf.a, at * wide));
                b.free = beside(i);
                b.conv_silu(x, wide, y, tail, &gp.conv, n, wide, pc.conv, pc.ngram);
                b.free = false;
                keep(&mut b, tail, 2 * st.delta.iter().flatten().count(), at);
            }
            b.add(x, gated, n * wide);
            b.add(x, key, n * wide);
        }
        residual_in(&mut b, bf, &layer.hc_attn, &g.hc_attn, x, xb, n, q, d, eps);
        match (&layer.mixer, &g.mixer) {
            (
                Mixer::Delta(dl),
                Mixer4::Delta {
                    conv,
                    dt_bias,
                    a,
                    norm,
                    ..
                },
            ) => {
                let (dk, n_k, n_v) = (q.dk, q.n_k, q.n_v);
                let vd = dk * n_v;
                let ch = 2 * dk * n_k + vd;
                let (qkvz, o, ba) = (At(&bf.a, 0), At(&bf.c, 0), At(&bf.ba, 0));
                mm(&mut b, &dl.qkvz, xb, qkvz, n);
                b.free = true;
                mm(&mut b, &dl.ba, xb, ba, n);
                b.free = false;
                let shape = DeltaShape { dk, n_k, n_v, eps };
                let row = ch + vd;
                for (i, &(st, at, n)) in parts.iter().enumerate() {
                    let (_, tail) = st.delta[l].as_ref().expect("DeltaNet state");
                    let (x, qkv) = (At(&bf.a, at * row), At(&bf.b, at * ch));
                    b.free = beside(i);
                    b.conv_silu(x, row, qkv, tail, conv, n, ch, q.conv, 1);
                    b.free = false;
                    keep(&mut b, tail, recurrent + 1, at);
                }
                for (i, &(st, at, n)) in parts.iter().enumerate() {
                    let (sm, _) = st.delta[l].as_ref().expect("DeltaNet state");
                    let qkv = At(&bf.b, at * ch);
                    if hybrid {
                        let in_row = Heads {
                            row: ch,
                            head: vd,
                            off: 2 * dk * n_k,
                        };
                        let flat = Heads {
                            row: vd,
                            head: vd,
                            off: 0,
                        };
                        let v0 = At(&bf.v0[0], at * vd);
                        match dl.v_mix {
                            None if Some(l) == first_delta => {
                                b.copy_heads(qkv, in_row, v0, flat, n, 1, vd);
                            }
                            Some([a0, a1]) => {
                                // `c` is free until the recurrence writes its output there.
                                let v = At(&bf.c, at * vd);
                                b.copy_heads(qkv, in_row, v, flat, n, 1, vd);
                                b.mix(v, v0, a0, a1, n * vd);
                                b.copy_heads(v, flat, qkv, in_row, n, 1, vd);
                            }
                            None => {}
                        }
                    }
                    let (z, ba) = (At(&bf.a, at * row + ch), At(&bf.ba, at * 2 * n_v));
                    let o = At(&bf.c, at * vd);
                    b.free = beside(i) && !hybrid;
                    b.delta_net(qkv, z, row, ba, dt_bias, a, norm, sm, o, n, shape);
                    b.free = false;
                    keep(&mut b, sm, recurrent, at);
                }
                recurrent += 2;
                mm(&mut b, &dl.out, o, out, n);
            }
            (
                Mixer::Attn(a),
                Mixer4::Attn {
                    q_norm,
                    k_norm,
                    index,
                },
            ) => {
                let (hd, nh, nkv) = (c.head_dim, c.n_head, c.n_head_kv);
                let (q_dim, kv_dim) = (nh * hd, nkv * hd);
                let (di, ih) = (q.idx_dim, q.idx_heads);
                let ratio = q.ratio[l];
                let indexer = a.indexer.as_ref().zip(index.as_ref());
                let blks: Vec<Blocks> = (lanes.iter())
                    .map(|lane| Blocks {
                        n: lane.n,
                        pos: lane.pos,
                        ratio,
                        keep: q.top_k / ratio,
                    })
                    .collect();
                // Past `top_k` positions, each query attends to the blocks the indexer picks.
                let sparse = |blk: &Blocks| indexer.is_some() && blk.stride() > blk.keep;
                let any_sparse = blks.iter().any(sparse);
                let (qg, qs, k, v) = (At(&bf.a, 0), At(&s.q, 0), At(&s.k, 0), At(&s.v, 0));
                mm(&mut b, &a.wq, xb, qg, n);
                b.free = true;
                mm(&mut b, &a.wk, xb, k, n);
                mm(&mut b, &a.wv, xb, v, n);
                if let Some((ix, _)) = indexer {
                    for lane in lanes {
                        let (raw, _) = lane.st.index[l].as_ref().expect("the indexer's keys");
                        let x = At(&s.xb, lane.first * d);
                        mm(&mut b, &ix.k, x, At(raw, lane.pos * di), lane.n);
                    }
                    if any_sparse {
                        mm(&mut b, &ix.q, xb, At(&bf.qi, 0), n);
                    }
                }
                b.free = false;
                if hybrid {
                    let v0 = At(&bf.v0[1], 0);
                    match a.v_mix {
                        None if Some(l) == first_attn => b.mix(v0, v, 0.0, 1.0, n * kv_dim),
                        Some([a0, a1]) => b.mix(v, v0, a0, a1, n * kv_dim),
                        None => {}
                    }
                }
                // Each head's query out of its [query | gate] row.
                let gated = Heads {
                    row: 2 * q_dim,
                    head: 2 * hd,
                    off: 0,
                };
                let plain = Heads {
                    row: q_dim,
                    head: hd,
                    off: 0,
                };
                b.copy_heads(qg, gated, qs, plain, n, nh, hd);
                b.free = true;
                b.rmsnorm(k, k, k_norm, n * nkv, hd, eps);
                b.free = false;
                b.rmsnorm(qs, qs, q_norm, n * nh, hd, eps);
                let rope = |lane: &Part<'_>, n_heads, head_dim| RopeArgs {
                    n_tokens: lane.n,
                    n_heads,
                    head_dim,
                    rope_dim: c.rope_dim,
                    pos: lane.pos,
                    theta: c.rope_theta,
                    neox: true,
                    freq_factors: None,
                };
                for (i, lane) in lanes.iter().enumerate() {
                    let (at, len) = (lane.first * kv_dim, lane.n * kv_dim);
                    b.free = i > 0;
                    b.rope(At(&s.q, lane.first * q_dim), &rope(lane, nh, hd));
                    b.free = true;
                    b.rope(At(&s.k, at), &rope(lane, nkv, hd));
                    b.store_kv(At(&s.v, at), &lane.st.kv.v[l], lane.pos * kv_dim, len);
                }
                for (i, lane) in lanes.iter().enumerate() {
                    let (at, len) = (lane.first * kv_dim, lane.n * kv_dim);
                    b.free = i > 0;
                    b.store_kv(At(&s.k, at), &lane.st.kv.k[l], lane.pos * kv_dim, len);
                }
                b.free = false;
                if let Some((_, (iq_norm, ik_norm))) = indexer {
                    // The blocks this pass completes; they are kept while every one is attended to.
                    for (lane, blk) in lanes.iter().zip(&blks) {
                        let (raw, blocks) = lane.st.index[l].as_ref().expect("the indexer's keys");
                        let first = lane.pos / ratio;
                        if blk.stride() > first {
                            let count = blk.stride() - first;
                            let rope = (c.rope_dim, c.rope_theta);
                            b.index_pool(raw, ik_norm, blocks, first, count, ratio, di, rope, eps);
                            b.free = true;
                        }
                    }
                    b.free = false;
                    if any_sparse {
                        let qi = At(&bf.qi, 0);
                        b.rmsnorm(qi, qi, iq_norm, n * ih, di, eps);
                        let picking = || (lanes.iter().zip(&blks)).filter(|(_, blk)| sparse(blk));
                        let qi = |lane: &Part<'_>| At(&bf.qi, lane.first * ih * di);
                        for (i, (lane, _)) in picking().enumerate() {
                            b.free = i > 0;
                            b.rope(qi(lane), &rope(lane, ih, di));
                        }
                        for (i, (lane, blk)) in picking().enumerate() {
                            let (_, blocks) =
                                lane.st.index[l].as_ref().expect("the indexer's keys");
                            b.free = i > 0;
                            b.index_scores(qi(lane), blocks, lane.scores(), *blk, ih, di);
                        }
                        for (i, (lane, blk)) in picking().enumerate() {
                            b.free = i > 0;
                            b.index_topk(lane.scores(), At(&bf.sel, lane.first * blk.keep), *blk);
                        }
                        b.free = false;
                    }
                }
                let scale = 1.0 / (hd as f32).sqrt();
                let att = At(&s.att, 0);
                for (i, (lane, blk)) in lanes.iter().zip(&blks).enumerate() {
                    let (st, n, pos) = (lane.st, lane.n, lane.pos);
                    let (qs, att) = (At(&s.q, lane.first * q_dim), At(&s.att, lane.first * q_dim));
                    let (kc, vc) = (&st.kv.k[l], &st.kv.v[l]);
                    b.free = i > 0;
                    if sparse(blk) {
                        let p = AttnParams {
                            n_head: nh as u32,
                            n_kv: nkv as u32,
                            head_dim: hd as u32,
                            n_pos: 0,
                            kv_dim: kv_dim as u32,
                            scale,
                        };
                        let sel = At(&bf.sel, lane.first * blk.keep);
                        b.attention_sparse(qs, kc, vc, att, &st.kv.part, sel, &p, *blk);
                    } else if n == 1 {
                        let p = AttnParams {
                            n_head: nh as u32,
                            n_kv: nkv as u32,
                            head_dim: hd as u32,
                            n_pos: (pos + 1) as u32,
                            kv_dim: kv_dim as u32,
                            scale,
                        };
                        b.attention(qs, kc, vc, att, &st.kv.part, &p);
                    } else {
                        let p = BatchAttnParams {
                            n_head: nh as u32,
                            n_kv: nkv as u32,
                            head_dim: hd as u32,
                            pos: pos as u32,
                            kv_dim: kv_dim as u32,
                            scale,
                        };
                        b.attention_batch(qs, kc, vc, att, n, &p);
                    }
                }
                b.free = false;
                let gate = Heads { off: hd, ..gated };
                b.mul_sigmoid_heads(att, qg, gate, n, nh, hd);
                mm(&mut b, &a.wo, att, out, n);
            }
            _ => unreachable!("GPU layers built from these"),
        }
        // After the last layer's mixer, whose state takes in every row, only the rows with logits go on.
        let last = m.covers_all && l + 1 == c.n_layer;
        let lo = if last { n - rows } else { 0 };
        let pass = n;
        let (n, x) = (n - lo, At(&bf.x, lo * wide));
        if n == 0 {
            break;
        }
        let stride = match &layer.hc_attn {
            Residual::Hc(m) => m.down.rows,
            Residual::Norm(_) => 0,
        };
        let (mixed, inj) = (At(&bf.out, lo * d), At(&bf.lo, lo * stride));
        residual_out(&mut b, &layer.hc_attn, x, mixed, inj, n, q, d);
        residual_in(&mut b, bf, &layer.hc_ffn, &g.hc_ffn, x, xb, n, q, d, eps);
        let inj = At(&bf.lo, 0);
        match &layer.ffn {
            Ffn::Moe {
                router,
                experts,
                shared,
                ungated,
                bias,
            } => match g.expert_strides {
                Some(strides)
                    if pass == 1 && m.gpu_tokens(pass) && gpu_routes(c, bias.as_deref()) =>
                {
                    m.moe_decode(
                        model,
                        &mut b,
                        s,
                        out,
                        router,
                        experts,
                        shared.as_ref(),
                        ungated.as_deref(),
                        strides,
                        l,
                    )
                }
                _ => {
                    let e = (experts.as_slice(), shared.as_ref(), ungated.as_deref());
                    b = m.moe(model, b, s, out, router, e, bias.as_deref(), n, l);
                }
            },
            Ffn::Dense(e) => ffn(&mut b, s, e, xb, out, n),
            Ffn::Gelu { .. } => unreachable!("Qwen4 has no GELU MLP"),
        }
        residual_out(&mut b, &layer.hc_ffn, x, out, inj, n, q, d);
    }
    if rows > 0 {
        let norm = q4.out_hc.as_ref().expect("all layers offloaded");
        let last = At(&bf.x, (n - rows) * wide);
        residual_in(&mut b, bf, &w.out_hc, norm, last, xb, rows, q, d, eps);
        mm(&mut b, &model.output, xb, At(&s.logits, 0), rows);
    }
    m.finish(model, b, n);
}
