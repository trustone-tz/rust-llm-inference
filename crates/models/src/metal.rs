//! Metal accelerator: runs whole decoder layers on the GPU, reading weights in place from the
//! model's file mapping (unified memory, no copies). All offloaded layers of a token are
//! recorded into one command buffer, so decoding costs one CPU/GPU round trip per token. MoE
//! decode routes on the GPU (top-k, then matvecs that read their expert id from a buffer); only
//! experts stored as separate tensors (old Mixtral files) add a sync per layer for CPU routing.
//!
//! Prompts are processed in chunks of up to [`BATCH_CHUNK`] tokens per pass (matmul instead of
//! matvec, causal batched attention). An MoE layer syncs once per chunk: the CPU routes every
//! token, then each used expert runs as one matmul over the rows gathered for it.

use crate::backend::BackendError;
use crate::config::{Config, Gating};
use crate::model::{
    Accelerator, Expert, Ffn, Lane, Layer, MlaLayer, Model, TableRows, Weight, expert_strides,
    forward_each, route, rows_in,
};
use crate::prompt_cache::{Reader, put};
use rayon::prelude::*;
use rli_core::GgmlType;
use rli_core::metal::{
    ATTN_CHUNK, At, AttnParams, Batch, BatchAttnParams, Gpu, GpuBuf, Heads, KvBuf, RopeArgs,
    attention_part_len,
};
use std::any::Any;
use std::ops::Range;
use std::sync::Mutex;

mod experts;
mod qwen4;

use experts::ExpertCache;

struct GpuLayer {
    attn_norm: GpuBuf,
    ffn_norm: GpuBuf,
    /// LayerNorm biases (GPT-NeoX): the norms are LayerNorms when present.
    attn_norm_b: Option<GpuBuf>,
    ffn_norm_b: Option<GpuBuf>,
    bo: Option<GpuBuf>,
    /// The GELU MLP's biases (`Ffn::Gelu`).
    b_up: Option<GpuBuf>,
    b_down: Option<GpuBuf>,
    bq: Option<GpuBuf>,
    bk: Option<GpuBuf>,
    bv: Option<GpuBuf>,
    q_norm: Option<GpuBuf>,
    k_norm: Option<GpuBuf>,
    /// DeepSeek's latent attention: the latent's norm, and the low-rank queries' norm.
    kv_norm: Option<GpuBuf>,
    q_a_norm: Option<GpuBuf>,
    /// Byte distance between consecutive heads' `k_b` and `v_b`, when they are evenly spaced
    /// slices of one tensor of a type with id kernels: a token's heads are then one dispatch.
    head_strides: Option<[usize; 2]>,
    /// Byte distance between consecutive experts' gate, up and down matrices, when the experts
    /// are evenly spaced slices of stacked tensors (needed for routing on the GPU).
    expert_strides: Option<[usize; 3]>,
}

/// Most prompt tokens processed per GPU pass; bounds the batch scratch buffers.
const BATCH_CHUNK: usize = 512;
const _: () = assert!(BATCH_CHUNK.is_multiple_of(crate::model::PROMPT_SLICE));
/// The same for Qwen4 when its experts are streamed: a longer pass reads an expert from disk once
/// for more tokens, and an expert's few rows fill a matmul's tiles better (over 2048 tokens 1024 a
/// pass ran 14% faster than 512; 2048 4-8% faster than 1024). A multiple of [`BATCH_CHUNK`], which
/// is still the pass of the other models.
const STREAM_SLICE: usize = 2048;
const _: () = assert!(STREAM_SLICE.is_multiple_of(BATCH_CHUNK));
/// Positions a session's GPU KV cache holds at first; it doubles as needed, up to `max_ctx`.
const KV_INITIAL: usize = 256;

/// Activation buffers for up to `cap` tokens, reused across calls.
struct Scratch {
    cap: usize,
    x: GpuBuf,
    xb: GpuBuf,
    q: GpuBuf,
    /// This pass's K and V rows in f32, before they are stored into the cache.
    k: GpuBuf,
    v: GpuBuf,
    /// The first layer's values of this pass's rows, which later layers mix in (MiniGPT).
    v0: GpuBuf,
    att: GpuBuf,
    /// Latent attention: each token's queries against the cache row and the attention output,
    /// both a cache row per head, and two buffers of every head's rows, head after head.
    qr: GpuBuf,
    ao: GpuBuf,
    hx: GpuBuf,
    hy: GpuBuf,
    /// In an MoE layer's prompt pass: the rows gathered for the experts that chose them, sorted by
    /// expert, then in their place what the experts' down matrices made of them.
    tmp: GpuBuf,
    gate: GpuBuf,
    up: GpuBuf,
    router: GpuBuf,
    shared_gate: GpuBuf,
    /// Three equal parts (see `Metal::moe`): each gathered row's token, each token's gathered
    /// rows (both u32 bits), and the weights. GPU-routed decode keeps ids and weights in halves.
    route: GpuBuf,
    /// Room for this many rows of logits.
    logit_rows: usize,
    logits: GpuBuf,
}

/// Per-session KV cache of the offloaded layers: `cap` positions allocated, grown on demand up
/// to `max_ctx`. f16 unless the model is in precise mode.
struct Kv {
    k: Vec<KvBuf>,
    v: Vec<KvBuf>,
    /// Decode attention partials for up to `cap` positions.
    part: GpuBuf,
    cap: usize,
    max_ctx: usize,
}

impl Kv {
    fn new(m: &Metal, cap: usize, max_ctx: usize) -> Self {
        // Qwen4's DeltaNet layers have no cache.
        let dims = match &m.q4 {
            Some(q) => q.kv_dims(m.kv_dim),
            None => vec![m.kv_dim; m.layers.len()],
        };
        let alloc = |scale: usize| {
            dims.iter()
                .map(|&dim| {
                    m.gpu
                        .alloc_kv(cap.next_multiple_of(8) * dim * scale, m.kv_half)
                })
                .collect()
        };
        Kv {
            k: alloc(1),
            // Latent attention reads its values from the key rows.
            v: alloc(usize::from(!m.mla)),
            part: m.gpu.alloc(attention_part_len(m.n_head, m.head_dim, cap)),
            cap,
            max_ctx,
        }
    }

    /// Makes room for positions `0..need`, keeping the cached rows.
    fn reserve(&mut self, m: &Metal, need: usize) {
        assert!(
            need <= self.max_ctx,
            "positions up to {need} beyond the GPU KV cache ({})",
            self.max_ctx
        );
        if need <= self.cap {
            return;
        }
        let grown = Kv::new(m, need.max(2 * self.cap).min(self.max_ctx), self.max_ctx);
        for (new, old) in grown
            .k
            .iter()
            .zip(&self.k)
            .chain(grown.v.iter().zip(&self.v))
        {
            // SAFETY: every pass waits for the GPU, so none is in flight between calls.
            unsafe { new.copy_from(old) };
        }
        *self = grown;
    }

    /// Each cache's bytes for positions `at`, which must be within `cap`.
    fn rows(&self, at: Range<usize>) -> impl Iterator<Item = &mut [u8]> {
        assert!(at.end <= self.cap);
        self.k.iter().chain(&self.v).map(move |b| {
            // SAFETY: every pass waits for the GPU, so none is in flight between calls, and each
            // buffer is given out once.
            let b = unsafe { b.bytes_mut() };
            let row = b.len() / self.cap.next_multiple_of(8);
            &mut b[at.start * row..at.end * row]
        })
    }

    fn save_rows(&self, at: Range<usize>, out: &mut Vec<u8>) {
        self.rows(at).for_each(|b| put(out, b));
    }

    fn load_rows(&mut self, m: &Metal, at: Range<usize>, r: &mut Reader<'_>) -> Option<()> {
        self.reserve(m, at.end);
        for to in self.rows(at) {
            let b = r.bytes().filter(|b| b.len() == to.len())?;
            to.copy_from_slice(b);
        }
        Some(())
    }
}

impl Scratch {
    /// `vocab` is 0 when the offload doesn't reach the output head.
    fn new(
        gpu: &Gpu,
        c: &Config,
        max_ff: usize,
        vocab: usize,
        cap: usize,
        logit_rows: usize,
    ) -> Self {
        // An MoE layer keeps a row per token and chosen expert.
        let pairs = cap * c.n_expert_used;
        let (row, head) = c.mla.map_or((0, 0), |m| {
            (m.kv_lora + m.rope, m.kv_lora.max(m.nope).max(m.v_head))
        });
        Scratch {
            cap,
            x: gpu.alloc(cap * c.n_embd),
            xb: gpu.alloc(cap * c.n_embd),
            q: gpu.alloc(cap * c.q_dim()),
            k: gpu.alloc(cap * c.kv_dim()),
            v: gpu.alloc(cap * c.kv_dim()),
            v0: gpu.alloc(cap * c.kv_dim()),
            att: gpu.alloc(cap * c.q_dim()),
            qr: gpu.alloc(cap * c.n_head * row),
            ao: gpu.alloc(cap * c.n_head * row),
            hx: gpu.alloc(cap * c.n_head * head),
            hy: gpu.alloc(cap * c.n_head * head),
            // GPU-routed decode keeps a row per chosen expert, plus the shared one.
            tmp: gpu.alloc(cap.max(pairs).max(c.n_expert_used + 1) * c.n_embd),
            gate: gpu.alloc(cap.max(pairs) * max_ff),
            up: gpu.alloc(cap.max(pairs) * max_ff),
            router: gpu.alloc(cap * c.n_expert.max(1)),
            shared_gate: gpu.alloc(cap),
            // Each token is in n_expert_used expert lists, plus the shared expert's list.
            route: gpu.alloc(3 * cap * (c.n_expert_used + 1)),
            logit_rows,
            logits: gpu.alloc(logit_rows * vocab),
        }
    }
}

struct Metal {
    gpu: Gpu,
    /// Prompts can run as batches (head_dim fits `attention_batch`).
    batchable: bool,
    max_ff: usize,
    layers: Vec<GpuLayer>,
    output_norm: GpuBuf,
    output_norm_b: Option<GpuBuf>,
    rope_freqs: Option<GpuBuf>,
    covers_all: bool,
    kv_dim: usize,
    n_head: usize,
    /// What attention runs over: the cache row for latent attention.
    head_dim: usize,
    mla: bool,
    /// The ids 0..n_head, for [`Batch::matvec_id`] over a layer's heads.
    head_ids: GpuBuf,
    /// KV cache stored as f16 and prompt matmuls on half tiles (chosen at attach: f32 when the
    /// model is in precise mode).
    kv_half: bool,
    scratch: Mutex<Scratch>,
    /// Allocated on the first batched call.
    batch: Mutex<Option<Scratch>>,
    /// Qwen4's layers, which are its own (`model::qwen4`): `layers` is empty then.
    q4: Option<qwen4::Q4Gpu>,
    /// The experts in use, when the model's don't all fit ([`attach_streaming`]).
    cache: Option<ExpertCache>,
}

/// The experts of a layer; without the routed ones unless `routed`.
fn experts_of(f: &Ffn, routed: bool) -> Vec<&Expert> {
    match f {
        Ffn::Dense(e) => vec![e],
        Ffn::Gelu { .. } => unreachable!("ffn_weights handles the GELU MLP"),
        Ffn::Moe {
            experts,
            shared,
            ungated,
            ..
        } => experts
            .iter()
            .filter(|_| routed)
            .chain(shared.as_ref().map(|(_, e)| e))
            .chain(ungated.as_deref())
            .collect(),
    }
}

fn mm(b: &mut Batch<'_>, w: &Weight, x: At<'_>, y: At<'_>, n: usize) {
    b.matmul(w.ty, w.rows, w.cols, w.offset, x, y, n);
}

/// `resid += x W^T` for `n` rows.
fn mm_add(b: &mut Batch<'_>, w: &Weight, x: At<'_>, resid: At<'_>, n: usize) {
    b.matmul_add(w.ty, w.rows, w.cols, w.offset, x, resid, n);
}

/// LayerNorm when there is a bias, else RMSNorm, of `rows` rows of `n`.
#[allow(clippy::too_many_arguments)]
fn norm(
    b: &mut Batch<'_>,
    x: At<'_>,
    out: At<'_>,
    w: &GpuBuf,
    bias: Option<&GpuBuf>,
    rows: usize,
    n: usize,
    eps: f32,
) {
    match bias {
        Some(bias) => b.layernorm(x, out, w, bias, rows, n, eps),
        None => b.rmsnorm(x, out, w, rows, n, eps),
    }
}

/// SwiGLU FFN of `n` rows of `x` into `out`.
fn ffn(b: &mut Batch<'_>, s: &Scratch, e: &Expert, x: At<'_>, out: At<'_>, n: usize) {
    mm(b, &e.gate, x, At(&s.gate, 0), n);
    b.free = true;
    mm(b, &e.up, x, At(&s.up, 0), n);
    b.free = false;
    b.swiglu(At(&s.gate, 0), At(&s.up, 0), n * e.gate.rows);
    mm(b, &e.down, At(&s.gate, 0), out, n);
}

impl Metal {
    /// Runs the offloaded layers on the `n` token rows in `s.x` (positions `pos..pos + n`) and
    /// the output head on the last `rows` of them into `s.logits`. Waits for the GPU.
    fn run(&self, model: &Model, kv: &Kv, s: &Scratch, n: usize, pos: usize, rows: usize) {
        assert!(n >= 1 && n <= s.cap && rows <= n.min(s.logit_rows));
        assert!(rows == 0 || self.covers_all);
        assert!(pos + n <= kv.cap, "KV cache not reserved");
        let c = &model.cfg;
        let (hd, kv_dim, n_embd) = (c.head_dim, c.kv_dim(), c.n_embd);
        let rope = |n_heads, n_tokens, pos| RopeArgs {
            n_tokens,
            n_heads,
            head_dim: hd,
            rope_dim: c.rope_dim,
            pos,
            theta: c.rope_theta,
            neox: c.arch.neox_rope(),
            freq_factors: self.rope_freqs.as_ref(),
        };
        let mut b = self.gpu.batch();
        b.half = self.kv_half;
        let value_residual = model.layers.iter().any(|l| l.v_mix.is_some());
        for (l, (layer, g)) in model.layers.iter().zip(&self.layers).enumerate() {
            if l == 1 && n == 1 {
                b.start(); // a token's first layer runs while the others are queued
            }
            let (k_at, v_at) = (At(&s.k, 0), At(&s.v, 0));
            // The rows whose queries, attention and FFN this layer computes, `lo..`: all of
            // them, but after the last layer of the model only the rows the logits come from
            // are read, so there the others get just their keys and values.
            let m = if self.covers_all && l + 1 == self.layers.len() {
                rows
            } else {
                n
            };
            let lo = n - m;
            let x_at = At(&s.x, lo * n_embd);
            norm(
                &mut b,
                At(&s.x, 0),
                At(&s.xb, 0),
                &g.attn_norm,
                g.attn_norm_b.as_ref(),
                n,
                n_embd,
                c.rms_eps,
            );
            if let Some(a) = &layer.mla {
                self.mla(model, &mut b, s, kv, l, g, layer, a, n, lo, pos);
                if m == 0 {
                    break;
                }
            } else {
                // Q, K and V read the same input and write different buffers, so they (and their
                // biases, which one token's matvec adds itself) run together.
                let qkv = [
                    (&layer.wk, k_at, &g.bk, n, 0),
                    (&layer.wv, v_at, &g.bv, n, 0),
                    (&layer.wq, At(&s.q, 0), &g.bq, m, lo),
                ];
                let qkv = &qkv[..if m == 0 { 2 } else { 3 }];
                for (i, &(w, out, bias, rows, at)) in qkv.iter().enumerate() {
                    b.free = i > 0;
                    let x = At(&s.xb, at * n_embd);
                    match bias {
                        Some(bias) if rows == 1 => {
                            b.matvec_bias(w.ty, w.rows, w.cols, w.offset, x, out, bias.into());
                        }
                        _ => mm(&mut b, w, x, out, rows),
                    }
                }
                b.free = false;
                for &(w, out, bias, rows, _) in qkv {
                    if let Some(bias) = bias.as_ref().filter(|_| rows > 1) {
                        b.add_bcast(out, bias.into(), w.rows, rows * w.rows);
                        b.free = true; // the first waits for the matmuls
                    }
                }
                b.free = false;
                // Value residual: layer 0 keeps its values, later layers mix them in.
                if value_residual && l == 0 {
                    b.mix(At(&s.v0, 0), v_at, 0.0, 1.0, n * kv_dim);
                }
                if let Some([a, w0]) = layer.v_mix {
                    b.mix(v_at, At(&s.v0, 0), a, w0, n * kv_dim);
                }
                if let Some(w) = g.q_norm.as_ref().filter(|_| m > 0) {
                    b.rmsnorm(At(&s.q, 0), At(&s.q, 0), w, m * c.n_head, hd, c.rms_eps);
                }
                if let Some(w) = &g.k_norm {
                    b.rmsnorm(k_at, k_at, w, n * c.n_head_kv, hd, c.rms_eps);
                }
                // Three dispatches that touch different buffers, so they run together; rotating K
                // straight into the cache saves a fourth that would have to wait for them.
                if m > 0 {
                    b.rope(At(&s.q, 0), &rope(c.n_head, m, pos + lo));
                    b.free = true;
                }
                b.store_kv(v_at, &kv.v[l], pos * kv_dim, n * kv_dim);
                b.free = true;
                if c.rope_dim == hd {
                    b.rope_store(k_at, &kv.k[l], pos * kv_dim, &rope(c.n_head_kv, n, pos));
                    b.free = false;
                } else {
                    b.rope(k_at, &rope(c.n_head_kv, n, pos));
                    b.free = false;
                    b.store_kv(k_at, &kv.k[l], pos * kv_dim, n * kv_dim);
                }
                if m == 0 {
                    break;
                }
                // From here on the layer's rows are the `m` from `lo`.
                let n = m;
                if n == 1 {
                    let p = AttnParams {
                        n_head: c.n_head as u32,
                        n_kv: c.n_head_kv as u32,
                        head_dim: hd as u32,
                        n_pos: (pos + lo + 1) as u32,
                        kv_dim: kv_dim as u32,
                        scale: 1.0 / (hd as f32).sqrt(),
                    };
                    b.attention(At(&s.q, 0), &kv.k[l], &kv.v[l], At(&s.att, 0), &kv.part, &p);
                } else {
                    // The queries are rows `lo..`: after the last layer, only those the logits
                    // come from.
                    let p = BatchAttnParams {
                        n_head: c.n_head as u32,
                        n_kv: c.n_head_kv as u32,
                        head_dim: hd as u32,
                        pos: (pos + lo) as u32,
                        kv_dim: kv_dim as u32,
                        scale: 1.0 / (hd as f32).sqrt(),
                    };
                    b.attention_batch(At(&s.q, 0), &kv.k[l], &kv.v[l], At(&s.att, 0), n, &p);
                }
            }
            let pass = n;
            let n = m;
            let ffn_norm = |b: &mut Batch<'_>| {
                let nb = g.ffn_norm_b.as_ref();
                norm(b, x_at, At(&s.xb, 0), &g.ffn_norm, nb, n, n_embd, c.rms_eps);
            };
            // A parallel block's MLP reads its input, before the attention output is added.
            if c.arch.parallel_residual() {
                ffn_norm(&mut b);
            }
            mm_add(&mut b, &layer.wo, At(&s.att, 0), x_at, n);
            if let Some(bo) = &g.bo {
                b.add_bcast(x_at, bo.into(), n_embd, n * n_embd);
            }
            if !c.arch.parallel_residual() {
                ffn_norm(&mut b);
            }
            match &layer.ffn {
                Ffn::Dense(e)
                    if n == 1 && Batch::has_matvec_swiglu(e.gate.ty) && e.up.ty == e.gate.ty =>
                {
                    let (g, u) = (&e.gate, &e.up);
                    b.matvec_swiglu(
                        g.ty,
                        g.rows,
                        g.cols,
                        g.offset,
                        u.offset,
                        At(&s.xb, 0),
                        At(&s.gate, 0),
                    );
                    mm_add(&mut b, &e.down, At(&s.gate, 0), x_at, n);
                }
                Ffn::Gelu { up, down, .. } => {
                    let (bu, bd) = (g.b_up.as_ref(), g.b_down.as_ref());
                    let (bu, bd) = (bu.expect("GELU biases"), bd.expect("GELU biases"));
                    mm(&mut b, up, At(&s.xb, 0), At(&s.up, 0), n);
                    b.gelu_bias(At(&s.up, 0), bu.into(), up.rows, n * up.rows);
                    mm_add(&mut b, down, At(&s.up, 0), x_at, n);
                    b.add_bcast(x_at, bd.into(), n_embd, n * n_embd);
                }
                Ffn::Dense(e) => {
                    ffn(&mut b, s, e, At(&s.xb, 0), At(&s.tmp, 0), n);
                    b.add(x_at, At(&s.tmp, 0), n * n_embd);
                }
                Ffn::Moe {
                    router,
                    experts,
                    shared,
                    ungated,
                    bias,
                } => match g.expert_strides {
                    // `moe_topk` takes a softmax's top k, optionally renormalized.
                    Some(strides)
                        if n == 1 && self.gpu_tokens(pass) && gpu_routes(c, bias.as_deref()) =>
                    {
                        self.moe_decode(
                            model,
                            &mut b,
                            s,
                            x_at,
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
                        b = self.moe(model, b, s, x_at, router, e, bias.as_deref(), n, l);
                    }
                },
            }
        }
        if rows > 0 {
            let last = At(&s.x, (n - rows) * n_embd);
            norm(
                &mut b,
                last,
                At(&s.xb, 0),
                &self.output_norm,
                self.output_norm_b.as_ref(),
                rows,
                n_embd,
                c.rms_eps,
            );
            mm(&mut b, &model.output, At(&s.xb, 0), At(&s.logits, 0), rows);
        }
        self.finish(model, b, n);
    }

    /// Queues one token's MoE FFN over `s.xb`, adding into the row at `x`, routed on the GPU so the
    /// batch needn't wait: the k chosen experts run as one id-indexed matvec per matrix.
    #[allow(clippy::too_many_arguments)]
    fn moe_decode(
        &self,
        model: &Model,
        b: &mut Batch<'_>,
        s: &Scratch,
        x: At<'_>,
        router: &Weight,
        experts: &[Expert],
        shared: Option<&(Weight, Expert)>,
        ungated: Option<&Expert>,
        strides: [usize; 3],
        layer: usize,
    ) {
        let (c, ne) = (&model.cfg, experts.len());
        let k = c.n_expert_used;
        mm(b, router, At(&s.xb, 0), At(&s.router, 0), 1);
        if let Some((gi, _)) = shared {
            mm(b, gi, At(&s.xb, 0), At(&s.shared_gate, 0), 1);
        }
        // The ungated shared experts, fused, into `s.up` (which the fused experts don't use)
        // beside the router, and their down into the stream beside `moe_topk`. Else after the
        // experts.
        let fused = |e: &Expert| Batch::has_matvec_swiglu(e.gate.ty) && e.gate.ty == e.up.ty;
        let early = ungated.filter(|e| fused(e) && fused(&experts[0]));
        if let Some(e) = early {
            b.free = true;
            let (g, u) = (&e.gate, &e.up);
            let (xb, up) = (At(&s.xb, 0), At(&s.up, 0));
            b.matvec_swiglu(g.ty, g.rows, g.cols, g.offset, u.offset, xb, up);
            b.free = false;
        }
        let (ids, w) = (At(&s.route, 0), At(&s.route, s.route.len() / 2));
        let (rx, sg) = (At(&s.router, 0), At(&s.shared_gate, 0));
        let shared_gate = shared.is_some();
        if let Some(cache) = &self.cache {
            let mail = cache.mail().expect("checked by `gpu_tokens`");
            let at = (layer, cache.next_request());
            let slab = (cache.base(), cache.stride(), cache.slots());
            b.moe_topk_held(
                rx,
                sg,
                ids,
                w,
                [ne, k],
                c.norm_topk,
                shared_gate,
                mail,
                at,
                slab,
            );
        } else {
            b.moe_topk(rx, sg, ids, w, ne, k, c.norm_topk, shared_gate);
        }
        if let Some(e) = early {
            b.free = true;
            mm_add(b, &e.down, At(&s.up, 0), x, 1);
            b.free = false;
        }
        let ungated = ungated.filter(|_| early.is_none());
        // Slots are a stack of experts too, the ids being theirs.
        let (e, strides, ne) = match &self.cache {
            Some(cache) => (cache.expert(0), [cache.stride(); 3], cache.slots()),
            None => (experts[0], strides, ne),
        };
        self.moe_chosen(model, b, s, x, &e, strides, ne, shared, ungated);
    }

    /// Whether one row's experts can be routed on the GPU, given its routing can, in a pass of
    /// `n` tokens: streamed ones need [`Metal::finish`] to answer, which it does for one token.
    fn gpu_tokens(&self, n: usize) -> bool {
        (self.cache.as_ref()).is_none_or(|c| n == 1 && c.mail().is_some())
    }

    /// Runs a pass of `n` tokens, answering for the experts a token waits for.
    fn finish(&self, model: &Model, b: Batch<'_>, n: usize) {
        match &self.cache {
            Some(cache) if n == 1 && cache.mail().is_some() => {
                let ffns = ffns(model);
                b.finish_serving(|| {
                    cache.serve(model.gguf(), |l| match ffns[l] {
                        Ffn::Moe { experts, .. } => experts,
                        _ => unreachable!("only MoE layers ask"),
                    })
                });
                cache.settle();
            }
            _ => b.finish(),
        }
    }

    /// Runs a pass of `n` tokens, with streamed experts read ahead if it is a prompt's.
    fn reading_ahead(&self, model: &Model, n: usize, run: impl FnOnce()) {
        match &self.cache {
            Some(cache) if n > 1 => cache.reading_ahead(&self.gpu, model.gguf(), run),
            _ => run(),
        }
    }

    /// Queues the rest of a token's MoE FFN once `s.route` holds the chosen experts' ids and,
    /// in its second half, their weights (then the gated shared expert's): `e` is expert 0, the
    /// others lie at the strides from it.
    #[allow(clippy::too_many_arguments)]
    fn moe_chosen(
        &self,
        model: &Model,
        b: &mut Batch<'_>,
        s: &Scratch,
        x: At<'_>,
        e: &Expert,
        [gate_stride, up_stride, down_stride]: [usize; 3],
        ne: usize,
        shared: Option<&(Weight, Expert)>,
        ungated: Option<&Expert>,
    ) {
        let (n_embd, k) = (model.cfg.n_embd, model.cfg.n_expert_used);
        let (ids, w) = (At(&s.route, 0), At(&s.route, s.route.len() / 2));
        let ff = e.gate.rows;
        let (xb, gate, up, tmp) = (At(&s.xb, 0), At(&s.gate, 0), At(&s.up, 0), At(&s.tmp, 0));
        let (g, u) = (&e.gate, &e.up);
        if Batch::has_matvec_swiglu(g.ty) && g.ty == u.ty {
            let (at, strides) = ([g.offset, u.offset], [gate_stride, up_stride]);
            b.matvec_swiglu_id(g.ty, ff, g.cols, at, strides, ne, ids, xb, gate, ff, k);
        } else {
            for (m, stride, out) in [(&e.gate, gate_stride, gate), (&e.up, up_stride, up)] {
                b.matvec_id(
                    m.ty, m.rows, m.cols, m.offset, stride, ne, ids, xb, 0, out, ff, k,
                );
            }
            b.swiglu(gate, up, k * ff);
        }
        let d = &e.down;
        // The chosen experts' outputs, weighted, into the residual stream: one dispatch where
        // the type has the kernel, else a matvec per slot and the sum.
        let fused = Batch::has_matvec_swiglu(d.ty);
        if fused {
            b.matvec_id_add(
                d.ty,
                d.rows,
                d.cols,
                d.offset,
                down_stride,
                ne,
                ids,
                w,
                gate,
                ff,
                x,
                k,
            );
        } else {
            b.matvec_id(
                d.ty,
                d.rows,
                d.cols,
                d.offset,
                down_stride,
                ne,
                ids,
                gate,
                ff,
                tmp,
                n_embd,
                k,
            );
        }
        if let Some((_, e)) = shared {
            ffn(b, s, e, xb, At(&s.tmp, k * n_embd), 1);
        }
        if let Some(e) = ungated {
            assert!(shared.is_none(), "one kind of shared expert");
            let out = At(&s.tmp, k * n_embd);
            ffn(b, s, e, xb, out, 1);
            b.add(x, out, n_embd);
        }
        let n_shared = usize::from(shared.is_some());
        if !fused {
            b.moe_combine(x, tmp, w, k + n_shared, n_embd);
        } else if n_shared == 1 {
            let (src, w) = (At(&s.tmp, k * n_embd), At(w.0, w.1 + k));
            b.moe_combine(x, src, w, 1, n_embd);
        }
    }

    /// Queues an MoE FFN over `n` rows of `s.xb`, adding into the rows at `x`. Routing needs the router
    /// output on the CPU, so this waits for `b` once and returns a fresh batch to continue in.
    #[allow(clippy::too_many_arguments)]
    fn moe<'g>(
        &'g self,
        model: &Model,
        b: Batch<'g>,
        s: &Scratch,
        x: At<'_>,
        router: &Weight,
        (experts, shared, ungated): (&[Expert], Option<&(Weight, Expert)>, Option<&Expert>),
        bias: Option<&[f32]>,
        n: usize,
        layer: usize,
    ) -> Batch<'g> {
        let (c, ne, n_embd) = (&model.cfg, experts.len(), model.cfg.n_embd);
        let mut b = b;
        mm(&mut b, router, At(&s.xb, 0), At(&s.router, 0), n);
        if let Some((gi, _)) = shared {
            mm(&mut b, gi, At(&s.xb, 0), At(&s.shared_gate, 0), n);
        }
        b.finish();
        self.gpu.keep_awake();
        // SAFETY: the batch completed; nothing is in flight.
        let (mut router_out, gates) = unsafe {
            (
                s.router.as_slice()[..n * ne].to_vec(),
                s.shared_gate.as_slice()[..n].to_vec(),
            )
        };
        // As the CPU routes (`route`).
        let (k, ff) = (c.n_expert_used, experts[0].gate.rows);
        if let (Some(cache), 1) = (&self.cache, n) {
            let mut chosen = Vec::new();
            route(c, &mut router_out, bias, &mut chosen);
            let used: Vec<(usize, usize)> = chosen.iter().map(|&(e, _)| (e, 1)).collect();
            let held = cache.hold(layer, &used, 1);
            let absent: Vec<(&Expert, u32)> = (used.iter().zip(&held.slots))
                .zip(&held.missing)
                .filter(|(_, m)| **m)
                .map(|((&(e, _), &slot), _)| (&experts[e], slot))
                .collect();
            // SAFETY: the slots `hold` gave these experts; nothing is in flight.
            unsafe {
                cache.read(&self.gpu, model.gguf(), &absent);
                s.route.write_u32(0, &held.slots);
                let w = &mut s.route.as_mut_slice()[s.route.len() / 2..];
                for (w, &(_, p)) in w.iter_mut().zip(&chosen) {
                    *w = p;
                }
                w[k] = 1.0 / (1.0 + (-gates[0]).exp());
            }
            let mut b = self.gpu.batch();
            b.half = self.kv_half;
            let (e, strides) = (cache.expert(0), [cache.stride(); 3]);
            let slots = cache.slots();
            self.moe_chosen(model, &mut b, s, x, &e, strides, slots, shared, ungated);
            return b;
        }
        // Side by side: the GPU waits for it.
        let routed: Vec<Vec<(usize, f32)>> = (router_out.par_chunks_exact_mut(ne))
            .with_min_len(32)
            .map(|row| {
                let mut chosen = Vec::with_capacity(k);
                route(c, row, bias, &mut chosen);
                chosen
            })
            .collect();
        let mut lists: Vec<Vec<(u32, f32)>> = vec![Vec::new(); ne];
        for (t, chosen) in routed.iter().enumerate() {
            for &(e, w) in chosen {
                lists[e].push((t as u32, w));
            }
        }
        // The (token, expert) pairs sorted by expert: pair p is a row of the scratch buffers.
        // `idx[p]` is its token; token t's k pairs and their weights are at `t * k..`.
        let pairs = n * k;
        let mut idx: Vec<u32> = Vec::with_capacity(pairs + n);
        let (mut ids, mut wts) = (vec![0u32; pairs], vec![0.0f32; pairs]);
        let mut filled = vec![0; n];
        for &(t, w) in lists.iter().flatten() {
            let slot = t as usize * k + filled[t as usize];
            (ids[slot], wts[slot]) = (idx.len() as u32, w);
            filled[t as usize] += 1;
            idx.push(t);
        }
        if shared.is_some() {
            idx.extend(0..n as u32);
            wts.extend(gates.iter().map(|g| 1.0 / (1.0 + (-g).exp())));
        }
        let r = s.route.len() / 3;
        // SAFETY: nothing is in flight.
        unsafe {
            s.route.write_u32(0, &idx);
            s.route.write_u32(r, &ids);
            s.route.as_mut_slice()[2 * r..2 * r + wts.len()].copy_from_slice(&wts);
        }
        let mut b = self.gpu.batch();
        b.half = self.kv_half;
        // A dispatch that waits costs more than a few rows' matmul, and there are three per
        // expert: so one gather, every expert's gate and up side by side, one activation,
        // every down, one combine. Each expert reads and writes its own rows.
        b.gather_rows(At(&s.xb, 0), At(&s.tmp, 0), At(&s.route, 0), pairs, n_embd);
        let mut runs = Vec::new(); // each used expert and its rows: (expert, first, count)
        for (e, list) in experts.iter().zip(&lists).filter(|(_, l)| !l.is_empty()) {
            assert_eq!(e.gate.rows, ff);
            let off = runs.last().map_or(0, |&(_, off, m)| off + m);
            runs.push((*e, off, list.len()));
        }
        let gate_up = |b: &mut Batch<'_>, &(e, off, m): &(Expert, usize, usize)| {
            let x = At(&s.tmp, off * n_embd);
            mm(b, &e.gate, x, At(&s.gate, off * ff), m);
            b.free = true;
            mm(b, &e.up, x, At(&s.up, off * ff), m);
        };
        if let Some(cache) = &self.cache {
            let used: Vec<(usize, usize)> = (lists.iter().enumerate())
                .filter(|(_, l)| !l.is_empty())
                .map(|(e, l)| (e, l.len()))
                .collect();
            let held = cache.hold(layer, &used, n);
            let mut absent = Vec::new();
            for ((run, &(e, _)), (&slot, &missing)) in
                (runs.iter_mut().zip(&used)).zip(held.slots.iter().zip(&held.missing))
            {
                run.0 = cache.expert(slot);
                if missing {
                    absent.push((&experts[e], slot));
                }
            }
            // The GPU works on the experts at hand while the others are read.
            let split = |missing: bool| {
                let of = runs.iter().zip(&held.missing);
                of.filter(move |(_, m)| **m == missing).map(|(r, _)| r)
            };
            split(false).for_each(|r| gate_up(&mut b, r));
            if !absent.is_empty() {
                b.start();
                self.gpu.keep_awake();
                // SAFETY: the slots `hold` gave these experts; the work started reads others.
                unsafe { cache.read(&self.gpu, model.gguf(), &absent) };
                b.free = false;
                split(true).for_each(|r| gate_up(&mut b, r));
            }
            // (Of the last layer's rows none or few are asked for.)
            if layer + 2 < c.n_layer
                && let Some(Ffn::Moe { experts, .. }) = ffns(model).get(layer + 1)
            {
                cache.read_ahead(layer + 1, experts, n);
            }
        } else {
            runs.iter().for_each(|r| gate_up(&mut b, r));
        }
        b.free = false;
        b.swiglu(At(&s.gate, 0), At(&s.up, 0), pairs * ff);
        // Every gate and up is done with the rows in `tmp`, which the downs write over.
        for (e, off, m) in &runs {
            let (x, y) = (At(&s.gate, off * ff), At(&s.tmp, off * n_embd));
            mm(&mut b, &e.down, x, y, *m);
            b.free = true;
        }
        b.free = false;
        let (ids, w) = (At(&s.route, r), At(&s.route, 2 * r));
        b.moe_combine_rows(x, At(&s.tmp, 0), ids, w, n, n_embd, k);
        if let Some((_, e)) = shared {
            ffn(&mut b, s, e, At(&s.xb, 0), At(&s.tmp, 0), n);
            let (i, w) = (At(&s.route, pairs), At(&s.route, 2 * r + pairs));
            b.scatter_axpy(x, At(&s.tmp, 0), i, w, n, n_embd);
        }
        if let Some(e) = ungated {
            ffn(&mut b, s, e, At(&s.xb, 0), At(&s.tmp, 0), n);
            b.add(x, At(&s.tmp, 0), n * n_embd);
        }
        b
    }

    /// [`Metal::mla`] where one row takes queries (the last of `n`, at `pos + n - 1`) and each
    /// head's `k_b` and `v_b` is one id-indexed matvec, arranged for few waits: a dispatch that
    /// waits for the one before costs 5-9 us, and the general order had 14 a layer, this 6.
    /// `k_b` reads each head's query in place and writes into its row of `s.qr`, `v_b` reads
    /// each head's output in place and writes `s.att`, so no head is copied out and back.
    #[allow(clippy::too_many_arguments)]
    fn mla_token(
        &self,
        model: &Model,
        b: &mut Batch<'_>,
        s: &Scratch,
        kv: &Kv,
        l: usize,
        g: &GpuLayer,
        layer: &Layer,
        a: &MlaLayer,
        n: usize,
        pos: usize,
        [k_stride, v_stride]: [usize; 2],
    ) {
        let c = &model.cfg;
        let mla = c.mla.expect("an MLA layer has an MLA config");
        let (nh, lat, rd, nope, vh) = (c.n_head, mla.kv_lora, mla.rope, mla.nope, mla.v_head);
        let (row, hd) = (lat + rd, nope + rd);
        let rope = |n_heads, n_tokens, pos| RopeArgs {
            n_tokens,
            n_heads,
            head_dim: row,
            rope_dim: rd,
            pos,
            theta: c.rope_theta,
            neox: false,
            freq_factors: self.rope_freqs.as_ref(),
        };
        let ids = At(&self.head_ids, 0);
        // `kv_a` and the queries read the same input.
        mm(b, &layer.wk, At(&s.xb, 0), At(&s.k, 0), n);
        b.free = true;
        mm(b, &layer.wq, At(&s.xb, (n - 1) * c.n_embd), At(&s.q, 0), 1);
        b.free = false;
        // The cache rows' rotated dims and normed latent, the query's rotated dims and its
        // `k_b` products: four dispatches into different places.
        let in_row = |off| Heads { row, head: 0, off };
        b.copy_heads(At(&s.k, 0), in_row(lat), At(&s.v, 0), in_row(0), n, 1, rd);
        b.free = true;
        let norm = g.kv_norm.as_ref().expect("an MLA layer has a latent norm");
        b.rmsnorm_strided(At(&s.k, 0), At(&s.v, rd), norm, n, lat, row, c.rms_eps);
        let q_at = Heads {
            row: nh * hd,
            head: hd,
            off: nope,
        };
        let qr_at = Heads {
            row: nh * row,
            head: row,
            off: 0,
        };
        b.copy_heads(At(&s.q, 0), q_at, At(&s.qr, 0), qr_at, 1, nh, rd);
        let (w, x, y) = (&a.k_b[0], At(&s.q, 0), At(&s.qr, rd));
        b.matvec_id(
            w.ty, w.rows, w.cols, w.offset, k_stride, nh, ids, x, hd, y, row, nh,
        );
        b.free = false;
        // Rotating the query touches only its first `rd` dims of each head.
        b.rope(At(&s.v, 0), &rope(1, n, pos));
        b.free = true;
        b.rope(At(&s.qr, 0), &rope(nh, 1, pos + n - 1));
        b.free = false;
        b.store_kv(At(&s.v, 0), &kv.k[l], pos * row, n * row);
        let p = AttnParams {
            n_head: nh as u32,
            n_kv: 1,
            head_dim: row as u32,
            n_pos: (pos + n) as u32,
            kv_dim: row as u32,
            scale: c.kq_scale(),
        };
        b.attention(At(&s.qr, 0), &kv.k[l], &kv.k[l], At(&s.ao, 0), &kv.part, &p);
        let (w, x, y) = (&a.v_b[0], At(&s.ao, rd), At(&s.att, 0));
        b.matvec_id(
            w.ty, w.rows, w.cols, w.offset, v_stride, nh, ids, x, row, y, vh, nh,
        );
    }

    /// Queues DeepSeek's latent attention for one layer: the cache rows of all `n` tokens (the
    /// rotated key dims, then the normed latent), then, for the rows from `lo`, the queries
    /// absorbed into ones against those rows, attention whose values are the rows' latent part,
    /// and each head's output through `v_b` into `s.att`. As `Model::mla_attention` on the CPU.
    #[allow(clippy::too_many_arguments)]
    fn mla(
        &self,
        model: &Model,
        b: &mut Batch<'_>,
        s: &Scratch,
        kv: &Kv,
        l: usize,
        g: &GpuLayer,
        layer: &Layer,
        a: &MlaLayer,
        n: usize,
        lo: usize,
        pos: usize,
    ) {
        let c = &model.cfg;
        let mla = c.mla.expect("an MLA layer has an MLA config");
        let (nh, lat, rd, nope, vh) = (c.n_head, mla.kv_lora, mla.rope, mla.nope, mla.v_head);
        let (row, hd, m) = (lat + rd, nope + rd, n - lo);
        let rope = |n_heads, n_tokens, pos| RopeArgs {
            n_tokens,
            n_heads,
            head_dim: row,
            rope_dim: rd,
            pos,
            theta: c.rope_theta,
            neox: false,
            freq_factors: self.rope_freqs.as_ref(),
        };
        if let (1, Some(strides), None) = (m, g.head_strides, &a.q_a) {
            return self.mla_token(model, b, s, kv, l, g, layer, a, n, pos, strides);
        }
        // `kv_a` gives the latent, then the key dims that are rotated.
        mm(b, &layer.wk, At(&s.xb, 0), At(&s.k, 0), n);
        let in_row = |off| Heads { row, head: 0, off };
        b.copy_heads(At(&s.k, 0), in_row(lat), At(&s.v, 0), in_row(0), n, 1, rd);
        b.free = true;
        let norm = g.kv_norm.as_ref().expect("an MLA layer has a latent norm");
        b.rmsnorm_strided(At(&s.k, 0), At(&s.v, rd), norm, n, lat, row, c.rms_eps);
        b.free = false;
        b.rope(At(&s.v, 0), &rope(1, n, pos));
        b.store_kv(At(&s.v, 0), &kv.k[l], pos * row, n * row);
        if m == 0 {
            return;
        }

        let xq = At(&s.xb, lo * c.n_embd);
        match (&a.q_a, &g.q_a_norm) {
            (Some((q_a, _)), Some(norm)) => {
                mm(b, q_a, xq, At(&s.tmp, 0), m);
                b.rmsnorm(At(&s.tmp, 0), At(&s.tmp, 0), norm, m, q_a.rows, c.rms_eps);
                mm(b, &layer.wq, At(&s.tmp, 0), At(&s.q, 0), m);
            }
            _ => mm(b, &layer.wq, xq, At(&s.q, 0), m),
        }
        // Each head's query: its rotated dims, then `k_b` times the others. A head's own
        // matrix takes its rows of every token, laid out head after head.
        let q_at = |off| Heads {
            row: nh * hd,
            head: hd,
            off,
        };
        let qr_at = |off| Heads {
            row: nh * row,
            head: row,
            off,
        };
        let by_head = |w| Heads {
            row: w,
            head: m * w,
            off: 0,
        };
        b.copy_heads(
            At(&s.q, 0),
            q_at(0),
            At(&s.hx, 0),
            by_head(nope),
            m,
            nh,
            nope,
        );
        b.free = true;
        b.copy_heads(At(&s.q, 0), q_at(nope), At(&s.qr, 0), qr_at(0), m, nh, rd);
        b.free = false;
        let ids = At(&self.head_ids, 0);
        match g.head_strides {
            Some([stride, _]) if m == 1 => {
                let w = &a.k_b[0];
                let (x, y) = (At(&s.hx, 0), At(&s.hy, 0));
                b.matvec_id(
                    w.ty, w.rows, w.cols, w.offset, stride, nh, ids, x, nope, y, lat, nh,
                );
            }
            _ => {
                for (h, k_b) in a.k_b.iter().enumerate() {
                    mm(b, k_b, At(&s.hx, h * m * nope), At(&s.hy, h * m * lat), m);
                    b.free = true; // heads write their own rows
                }
            }
        }
        b.free = false;
        b.copy_heads(
            At(&s.hy, 0),
            by_head(lat),
            At(&s.qr, 0),
            qr_at(rd),
            m,
            nh,
            lat,
        );
        b.rope(At(&s.qr, 0), &rope(nh, m, pos + lo));

        // Several rows: 8 heads of a token a threadgroup. One row, or dims that kernel lacks:
        // the decode kernel a row at a time, whose rows within one chunk of positions write
        // their results themselves, so only those past it (sharing `kv.part`) wait.
        if m > 1 && Batch::has_attention_mla(rd, lat, nh) {
            let p = BatchAttnParams {
                n_head: nh as u32,
                n_kv: 1,
                head_dim: row as u32,
                pos: (pos + lo) as u32,
                kv_dim: row as u32,
                scale: c.kq_scale(),
            };
            b.attention_mla(At(&s.qr, 0), &kv.k[l], At(&s.ao, 0), m, &p);
        }
        for t in (0..m).filter(|_| m == 1 || !Batch::has_attention_mla(rd, lat, nh)) {
            let n_pos = pos + lo + t + 1;
            let p = AttnParams {
                n_head: nh as u32,
                n_kv: 1,
                head_dim: row as u32,
                n_pos: n_pos as u32,
                kv_dim: row as u32,
                scale: c.kq_scale(),
            };
            b.free = t > 0 && n_pos <= ATTN_CHUNK;
            let (q, out) = (At(&s.qr, t * nh * row), At(&s.ao, t * nh * row));
            b.attention(q, &kv.k[l], &kv.k[l], out, &kv.part, &p);
        }
        b.free = false;
        // Each head's weighted latent (past the key dims) through its `v_b`.
        b.copy_heads(
            At(&s.ao, 0),
            qr_at(rd),
            At(&s.hx, 0),
            by_head(lat),
            m,
            nh,
            lat,
        );
        match g.head_strides {
            Some([_, stride]) if m == 1 => {
                let w = &a.v_b[0];
                let (x, y) = (At(&s.hx, 0), At(&s.hy, 0));
                b.matvec_id(
                    w.ty, w.rows, w.cols, w.offset, stride, nh, ids, x, lat, y, vh, nh,
                );
            }
            _ => {
                for (h, v_b) in a.v_b.iter().enumerate() {
                    mm(b, v_b, At(&s.hx, h * m * lat), At(&s.hy, h * m * vh), m);
                    b.free = true;
                }
            }
        }
        b.free = false;
        let att_at = Heads {
            row: nh * vh,
            head: vh,
            off: 0,
        };
        b.copy_heads(At(&s.hy, 0), by_head(vh), At(&s.att, 0), att_at, m, nh, vh);
    }

    /// Uploads `xs` (rows of n_embd), runs them, and copies the rows (and logits) back.
    fn pass(
        &self,
        model: &Model,
        kv: &Kv,
        s: &Scratch,
        xs: &mut [f32],
        pos: usize,
        logits: Option<&mut [f32]>,
    ) -> bool {
        let n = xs.len() / model.cfg.n_embd;
        let logits = logits.filter(|_| self.covers_all);
        let rows = logits.as_ref().map_or(0, |l| l.len() / model.output.rows);
        // SAFETY: callers hold the scratch lock and no GPU work is in flight.
        unsafe { s.x.as_mut_slice()[..xs.len()].copy_from_slice(xs) };
        self.reading_ahead(model, n, || self.run(model, kv, s, n, pos, rows));
        // SAFETY: `run` waited for the GPU.
        unsafe {
            xs.copy_from_slice(&s.x.as_slice()[..xs.len()]);
            if let Some(out) = logits {
                out.copy_from_slice(&s.logits.as_slice()[..out.len()]);
                return true;
            }
        }
        false
    }
}

impl Accelerator for Metal {
    fn name(&self) -> &str {
        self.gpu.name()
    }

    fn layers(&self) -> usize {
        self.q4
            .as_ref()
            .map_or(self.layers.len(), qwen4::Q4Gpu::len)
    }

    fn usage(&self) -> Vec<f32> {
        self.cache.as_ref().map_or(Vec::new(), ExpertCache::usage)
    }

    fn set_usage(&self, usage: &[f32]) {
        if let Some(c) = &self.cache {
            c.set_usage(usage);
        }
    }

    fn warm(&self, model: &Model) -> bool {
        let ffns = ffns(model);
        (self.cache.as_ref()).is_some_and(|c| {
            c.fill(&self.gpu, model.gguf(), |l| match ffns[l] {
                Ffn::Moe { experts, .. } => experts,
                _ => unreachable!("only MoE layers have experts"),
            })
        })
    }

    fn prompt_slice(&self) -> usize {
        match self.cache {
            Some(_) => STREAM_SLICE,
            None => BATCH_CHUNK,
        }
    }

    fn logit_rows(&self) -> usize {
        usize::MAX
    }

    fn new_state(&self, max_ctx: usize) -> Box<dyn Any + Send> {
        if self.q4.is_some() {
            return Box::new(qwen4::new_state(self, max_ctx));
        }
        Box::new(Kv::new(self, KV_INITIAL.min(max_ctx), max_ctx))
    }

    fn forward_streams(
        &self,
        model: &Model,
        state: &mut (dyn Any + Send),
        xs: &mut Vec<f32>,
        ple: Option<TableRows<'_>>,
        pos: usize,
        logits: Option<&mut [f32]>,
        marks: &[usize],
    ) -> bool {
        let n = xs.len() / model.cfg.n_embd;
        let mut lane = [Lane { state, pos, n }];
        qwen4::forward(self, model, &mut lane, xs, ple, logits, marks)
    }

    fn batches(&self) -> bool {
        self.q4.is_some() && self.covers_all
    }

    fn forward_lanes(
        &self,
        model: &Model,
        lanes: &mut [Lane<'_>],
        xs: &mut Vec<f32>,
        ple: Option<TableRows<'_>>,
        logits: &mut [f32],
    ) {
        assert!(self.batches());
        qwen4::forward(self, model, lanes, xs, ple, Some(logits), &[]);
    }

    fn checkpoint(&self, state: &mut (dyn Any + Send), pos: usize, guess: bool) {
        let st: &mut qwen4::State4 = state
            .downcast_mut()
            .expect("state created by this accelerator");
        st.checkpoint(pos, guess);
    }

    fn saves_state(&self) -> bool {
        true
    }

    fn save_rows(
        &self,
        model: &Model,
        state: &(dyn Any + Send),
        at: Range<usize>,
        out: &mut Vec<u8>,
    ) {
        match state.downcast_ref::<qwen4::State4>() {
            Some(st) => st.save_rows(model, at, out),
            None => state
                .downcast_ref::<Kv>()
                .expect("state created by this accelerator")
                .save_rows(at, out),
        }
    }

    fn load_rows(
        &self,
        model: &Model,
        state: &mut (dyn Any + Send),
        at: Range<usize>,
        r: &mut Reader<'_>,
    ) -> Option<()> {
        if let Some(st) = state.downcast_mut::<qwen4::State4>() {
            return st.load_rows(self, model, at, r);
        }
        state
            .downcast_mut::<Kv>()
            .expect("state created by this accelerator")
            .load_rows(self, at, r)
    }

    fn save_recurrent(&self, state: &(dyn Any + Send), at: usize, out: &mut Vec<u8>) {
        if let Some(st) = state.downcast_ref::<qwen4::State4>() {
            st.save_recurrent(at, out);
        }
    }

    fn load_recurrent(
        &self,
        state: &mut (dyn Any + Send),
        pos: usize,
        r: &mut Reader<'_>,
    ) -> Option<()> {
        match state.downcast_mut::<qwen4::State4>() {
            Some(st) => st.load_recurrent(pos, r),
            None => Some(()),
        }
    }

    fn forward(
        &self,
        model: &Model,
        state: &mut (dyn Any + Send),
        x: &mut [f32],
        pos: usize,
        logits: Option<&mut [f32]>,
    ) -> bool {
        let kv: &mut Kv = state
            .downcast_mut()
            .expect("state created by this accelerator");
        kv.reserve(self, pos + 1);
        let s = self.scratch.lock().unwrap_or_else(|p| p.into_inner());
        self.pass(model, kv, &s, x, pos, logits)
    }

    fn forward_batch(
        &self,
        model: &Model,
        state: &mut (dyn Any + Send),
        xs: &mut [f32],
        pos: usize,
        logits: Option<&mut [f32]>,
    ) -> bool {
        let n_embd = model.cfg.n_embd;
        if !self.batchable || xs.len() == n_embd {
            return forward_each(self, model, state, xs, pos, logits);
        }
        let kv: &mut Kv = state
            .downcast_mut()
            .expect("state created by this accelerator");
        let n = xs.len() / n_embd;
        kv.reserve(self, pos + n);
        let vocab = model.output.rows;
        let mut logits = logits.filter(|_| self.covers_all);
        let rows = logits.as_ref().map_or(0, |l| l.len() / vocab);
        let mut guard = self.batch.lock().unwrap_or_else(|p| p.into_inner());
        // Sized for the longest chunk seen: an MoE layer's rows per token and chosen expert
        // come to 59 MB for 512 tokens of Qwen3-30B-A3B. Logits likewise, for the most rows
        // asked for (152k floats a row).
        let need = n.min(BATCH_CHUNK);
        let need_rows = rows.clamp(1, BATCH_CHUNK);
        if guard
            .as_ref()
            .is_none_or(|s| s.cap < need || s.logit_rows < need_rows)
        {
            let (cap, have) = guard.as_ref().map_or((0, 0), |s| (s.cap, s.logit_rows));
            let vocab = if self.covers_all { vocab } else { 0 };
            *guard = None; // its memory first
            *guard = Some(Scratch::new(
                &self.gpu,
                &model.cfg,
                self.max_ff,
                vocab,
                need.max(cap),
                need_rows.max(have),
            ));
        }
        let s = guard.as_ref().expect("allocated above");
        let mut done = false;
        for (i, chunk) in xs.chunks_mut(BATCH_CHUNK * n_embd).enumerate() {
            let start = i * BATCH_CHUNK;
            let r = rows_in(start, start + chunk.len() / n_embd, n, rows);
            let l = match logits.take() {
                Some(l) if r > 0 => {
                    let (this, rest) = l.split_at_mut(r * vocab);
                    logits = Some(rest);
                    Some(this)
                }
                l => {
                    logits = l;
                    None
                }
            };
            done = self.pass(model, kv, s, chunk, pos + start, l);
        }
        done
    }
}

/// The byte distance between consecutive matrices of `heads`, when it is the same throughout
/// and their shapes and type match.
fn uniform_stride(heads: &[Weight]) -> Option<usize> {
    let first = heads.first()?;
    let stride = heads
        .get(1)
        .map_or(0, |w| w.offset.wrapping_sub(first.offset));
    heads
        .iter()
        .enumerate()
        .all(|(h, w)| {
            (w.ty, w.rows, w.cols) == (first.ty, first.rows, first.cols)
                && w.offset == first.offset + h * stride
        })
        .then_some(stride)
}

/// Whether `moe_topk` routes like `route` for this model: a softmax's top k, no bias, groups
/// or scale (DeepSeek V3's sigmoid and groups take the CPU-routed path).
fn gpu_routes(c: &Config, bias: Option<&[f32]>) -> bool {
    c.gating == Gating::Softmax && bias.is_none() && c.n_group <= 1 && c.expert_scale == 1.0
}

/// The matrices one layer's offload reads, the routed experts' only if `experts`.
fn layer_weights(layer: &Layer, experts: bool) -> Vec<&Weight> {
    let mut weights = vec![&layer.wq, &layer.wk, &layer.wv, &layer.wo];
    if let Some(a) = &layer.mla {
        weights.extend(a.q_a.as_ref().map(|(w, _)| w));
        weights.extend(a.k_b.iter().chain(&a.v_b));
    }
    weights.extend(ffn_weights(&layer.ffn, experts));
    weights
}

fn ffn_weights(ffn: &Ffn, experts: bool) -> Vec<&Weight> {
    if let Ffn::Gelu { up, down, .. } = ffn {
        return vec![up, down];
    }
    let mut weights = Vec::new();
    if let Ffn::Moe { router, shared, .. } = ffn {
        weights.push(router);
        weights.extend(shared.as_ref().map(|(g, _)| g));
    }
    for e in experts_of(ffn, experts) {
        weights.extend([&e.gate, &e.up, &e.down]);
    }
    weights
}

/// Each layer's matrices, the routed experts' only if `experts`.
fn all_layer_weights(model: &Model, experts: bool) -> Vec<Vec<&Weight>> {
    match &model.qwen4 {
        Some(w) => qwen4::layer_weights(w, experts),
        None => (model.layers.iter())
            .map(|l| layer_weights(l, experts))
            .collect(),
    }
}

/// The matrices of the output head (and what comes before it).
fn head_weights(model: &Model) -> Vec<&Weight> {
    let mut weights = vec![&model.output];
    if let Some(w) = &model.qwen4 {
        weights.extend(qwen4::head_weights(w));
    }
    weights
}

/// The matrices the GPU reads when the first `n` layers are offloaded (plus the output head
/// when that is all of them).
fn offloaded_weights(model: &Model, n: usize) -> Vec<&Weight> {
    let mut weights: Vec<&Weight> = all_layer_weights(model, true)
        .into_iter()
        .take(n)
        .flatten()
        .collect();
    if n == model.cfg.n_layer {
        weights.extend(head_weights(model));
    }
    weights
}

/// The byte distance between consecutive experts' gate, up and down matrices, when the experts
/// are evenly spaced slices of stacked tensors of types with id kernels (needed for routing on
/// the GPU). Experts of a type without them (NVFP4, BF16) take the CPU-routed path.
fn gpu_expert_strides(gpu: &Gpu, ffn: &Ffn) -> Option<[usize; 3]> {
    match ffn {
        Ffn::Moe { experts, .. }
            if [experts[0].gate, experts[0].up, experts[0].down]
                .iter()
                .all(|w| gpu.has_matvec_id(w.ty)) =>
        {
            expert_strides(experts)
        }
        _ => None,
    }
}

/// The file byte range covering `weights`.
fn span(weights: &[&Weight]) -> Range<usize> {
    let start = weights.iter().map(|w| w.offset).min().unwrap_or(0);
    let end = weights
        .iter()
        .map(|w| w.offset + w.rows * w.ty.row_bytes(w.cols))
        .max()
        .unwrap_or(0);
    start..end.max(start)
}

/// The file byte ranges covering `weights`: runs of them in file order, a new run where the
/// gap to the next exceeds [`rli_core::metal::MAX_GAP`], so a layer whose tensors are far
/// apart (Qwen4's files mix every layer's small tensors, and put the n-gram table between a
/// layer's experts) doesn't wrap what lies between them.
fn runs(weights: &[&Weight]) -> Vec<Range<usize>> {
    let mut sorted = weights.to_vec();
    sorted.sort_by_key(|w| w.offset);
    let mut out: Vec<Range<usize>> = Vec::new();
    for w in sorted {
        let r = span(&[w]);
        match out.last_mut() {
            Some(l) if r.start <= l.end + rli_core::metal::MAX_GAP => l.end = l.end.max(r.end),
            _ => out.push(r),
        }
    }
    out
}

/// The file ranges the GPU wraps when the first `n` layers are offloaded: per layer and file,
/// the [`runs`] of its tensors (so a stacked expert tensor, or experts at a stride, are never
/// split across buffers; a split model can have a layer's tensors in two files), and the
/// output head with all of them. Without `experts`, the routed experts are left out.
fn offload_units(model: &Model, n: usize, experts: bool) -> Vec<Range<usize>> {
    // Matrices made at load are past the files' end, in a buffer of their own.
    let files: Vec<Range<usize>> = model
        .gguf()
        .files()
        .iter()
        .map(|&(b, m)| b..b + m.len())
        .collect();
    let mut units: Vec<Range<usize>> = all_layer_weights(model, experts)
        .into_iter()
        .take(n)
        .flat_map(|w| {
            files
                .iter()
                .flat_map(|f| {
                    let inside: Vec<&Weight> = w
                        .iter()
                        .copied()
                        .filter(|w| f.contains(&w.offset))
                        .collect();
                    runs(&inside)
                })
                .collect::<Vec<_>>()
        })
        .collect();
    if n == model.cfg.n_layer {
        // Within one file each (a split model's head and its hyper-connection may not be).
        let head = head_weights(model);
        units.extend(files.iter().flat_map(|f| {
            let inside: Vec<&Weight> = head
                .iter()
                .copied()
                .filter(|w| f.contains(&w.offset))
                .collect();
            runs(&inside)
        }));
    }
    units
}

/// Room left in Metal's recommended working set for the KV cache, scratch buffers and the
/// window server when choosing how many layers to offload.
const WORKING_SET_MARGIN: usize = 1 << 30;

/// The same when the experts are streamed, whose slots macOS can't take back for other programs.
/// On a 24 GB Mac it leaves Qwen4-35B-A3B 6200 of its 10240 experts: 6800 ran
/// prompts and replies about 8% faster but pushed 1.7 GB of other programs into swap.
const STREAM_MARGIN: usize = 5 << 30;

/// The most leading layers whose weights fit Metal's recommended working set (less
/// [`WORKING_SET_MARGIN`]) in buffers of at most `maxBufferLength`, or `None` without a device.
///
/// An MoE model whose weights are more than the working set itself gets none: the GPU holds a
/// layer's experts in memory whole, the CPU only those in use, and what the GPU holds the others
/// are read from disk again for. Over real text Qwen4-35B-A3B (21 GB) on a 24 GB Mac decoded at
/// 4.5 tok/s with 29 of 40 layers, 8-10 with 22 and 12 with none; a coding agent's later
/// sessions took 100-185 s, 76-97 and 66-72 (its first, all prompt, 254, 301 and 319). Of a dense
/// model that large, half the weights left to the CPU count against the budget.
/// A model within the working set keeps its CPU layers cached: Qwen3-30B-A3B (18.5 GB) decodes
/// at 34.8 tok/s with the 47 layers that fit, 29.4 with 46.
pub fn fitting_layers(model: &Model) -> Option<usize> {
    use rli_core::metal::{file_spans, max_buffer_len, working_set_len, wrapped_len};
    let working_set = working_set_len()?;
    let (max, budget) = (
        max_buffer_len()?,
        working_set.saturating_sub(WORKING_SET_MARGIN),
    );
    let files: Vec<(usize, usize)> = model
        .gguf()
        .files()
        .iter()
        .map(|&(b, m)| (b, m.len()))
        .collect();
    let bytes = |w: &Weight| w.rows * w.ty.row_bytes(w.cols);
    let cpu = |n: usize| -> usize {
        let layers = all_layer_weights(model, true).into_iter().skip(n).flatten();
        layers.chain(head_weights(model)).map(bytes).sum()
    };
    let spills = cpu(0) > working_set;
    if spills && model.cfg.n_expert > 0 {
        return Some(0);
    }
    let cpu = |n: usize| {
        if spills && n < model.cfg.n_layer {
            cpu(n)
        } else {
            0
        }
    };
    let fits = |n| {
        file_spans(&files, &offload_units(model, n, true), max).is_ok_and(|spans| {
            spans.iter().map(|(_, s)| wrapped_len(s)).sum::<usize>() + cpu(n) / 2 <= budget
        })
    };
    Some(
        (0..=model.cfg.n_layer)
            .rev()
            .find(|&n| fits(n))
            .unwrap_or(0),
    )
}

pub fn attach(model: &mut Model, layers: usize) -> Result<(), BackendError> {
    attach_with(model, layers, None, None)
}

/// [`attach`] with the weights wrapped in buffers of at most `max_buffer` bytes, so tests can
/// split a small model across several buffers.
#[doc(hidden)]
pub fn attach_capped(
    model: &mut Model,
    layers: usize,
    max_buffer: usize,
) -> Result<(), BackendError> {
    attach_with(model, layers, Some(max_buffer), None)
}

/// Every MoE layer's FFN, and the other layers' (which have no experts to stream).
fn ffns(model: &Model) -> Vec<&Ffn> {
    match &model.qwen4 {
        Some(w) => w.layers.iter().map(|l| &l.ffn).collect(),
        None => model.layers.iter().map(|l| &l.ffn).collect(),
    }
}

/// The expert slots a model too large for the GPU's memory gets by default: what its other
/// weights leave of Metal's recommended working set, less [`STREAM_MARGIN`]. `None` if the
/// model's experts can't be streamed, or a layer's don't fit. `gb` sizes them instead.
pub fn expert_slots(model: &Model, gb: Option<usize>) -> Option<usize> {
    use rli_core::metal::{file_spans, max_buffer_len, working_set_len, wrapped_len};
    let bytes = experts::slot_bytes(ffns(model).into_iter(), Gpu::id_kernels)?;
    let max = max_buffer_len()?;
    let files: Vec<(usize, usize)> = model
        .gguf()
        .files()
        .iter()
        .map(|&(b, m)| (b, m.len()))
        .collect();
    let units = offload_units(model, model.cfg.n_layer, false);
    let fixed: usize = file_spans(&files, &units, max)
        .ok()?
        .iter()
        .map(|(_, s)| wrapped_len(s))
        .sum();
    let room = match gb {
        Some(gb) => gb.saturating_mul(1_000_000_000),
        None => working_set_len()?.checked_sub(STREAM_MARGIN + fixed)?,
    };
    let slots = (room.min(max) / bytes).min(model.cfg.n_layer * model.cfg.n_expert);
    (slots >= model.cfg.n_expert).then_some(slots)
}

/// Offloads every layer, with `slots` experts in memory at a time and the rest read from the
/// file as they are chosen.
pub fn attach_streaming(model: &mut Model, slots: usize) -> Result<(), BackendError> {
    let all = model.cfg.n_layer * model.cfg.n_expert;
    if experts::slot_bytes(ffns(model).into_iter(), Gpu::id_kernels).is_none() {
        return Err(BackendError(
            "this model has no experts that can be streamed to the GPU".into(),
        ));
    }
    if slots < model.cfg.n_expert {
        return Err(BackendError(format!(
            "room for {slots} experts; streaming needs a layer's, {}",
            model.cfg.n_expert
        )));
    }
    attach_with(model, model.cfg.n_layer, None, Some(slots.min(all)))
}

fn attach_with(
    model: &mut Model,
    layers: usize,
    cap: Option<usize>,
    slots: Option<usize>,
) -> Result<(), BackendError> {
    let c = model.cfg.clone();
    let n = layers.min(c.n_layer);
    let covers_all = n == c.n_layer;
    let weights = offloaded_weights(model, n);
    let units = offload_units(model, n, slots.is_none());
    let data_len = model.gguf().data_len();
    // SAFETY: the GPU views the model's own mappings, and `Model` drops its accelerator before
    // them (field order), so the views never outlive them.
    let mut gpu =
        unsafe { Gpu::new_files(&model.gguf().files(), &units, cap) }.map_err(BackendError)?;
    if weights.iter().any(|w| w.offset >= data_len) {
        gpu.add_owned(data_len, &model.owned);
    }
    let mut cache = slots.map(|slots| {
        let base = (data_len + model.owned.len()).next_multiple_of(1 << 14);
        ExpertCache::new(ffns(model).into_iter(), base, slots, c.n_expert_used)
    });
    if let Some(c) = &mut cache {
        gpu.add_slab(c.base(), c.len()).map_err(BackendError)?;
        // Where a token is routed on the GPU at all (`moe_decode`).
        let on_gpu = ffns(model).into_iter().all(|f| match f {
            Ffn::Moe { bias, .. } => {
                gpu_routes(&model.cfg, bias.as_deref()) && gpu_expert_strides(&gpu, f).is_some()
            }
            _ => true,
        });
        if on_gpu {
            c.enable_waiting(&mut gpu);
        }
    }
    for w in weights.iter().filter(|w| w.ty == GgmlType::NVFP4) {
        gpu.set_scale(w.offset, w.scale);
    }
    if let Some(w) = weights
        .iter()
        .find(|w| !gpu.supports(w.ty) || w.cols % 32 != 0)
    {
        return Err(BackendError(format!(
            "{:?} weights ({} cols) have no Metal kernel; run more layers on the CPU (lower --gpu-layers)",
            w.ty, w.cols
        )));
    }
    // `moe_topk` marks the experts it took in one 64-bit word per lane.
    if c.n_expert > 32 * 64 {
        return Err(BackendError(format!(
            "{} experts; Metal routes at most 2048",
            c.n_expert
        )));
    }
    // The value residual's first-layer values live in one pass's scratch.
    let hybrid = model.cfg.arch == crate::config::Arch::MiniGptHybrid;
    if !covers_all && (hybrid || model.layers.iter().any(|l| l.v_mix.is_some())) {
        return Err(BackendError(
            "the value residual needs every layer on the GPU (raise --gpu-layers)".into(),
        ));
    }
    // Qwen4's kernels: a DeltaNet thread per key dim, the indexer's keys four values at a time,
    // and its prompts' attention without the one-token fallback other models have.
    if let Some(q) = &c.qwen4
        && (q.dk > 256
            || !q.idx_dim.is_multiple_of(4)
            || !c.head_dim.is_multiple_of(8)
            || c.head_dim > 256)
    {
        return Err(BackendError(format!(
            "Qwen4 with key heads of {}, indexer keys of {} and attention heads of {}: no Metal kernel",
            q.dk, q.idx_dim, c.head_dim
        )));
    }
    // The widest FFN among the layers, and nothing else that has n_embd columns: an MoE layer's
    // gate and up scratch has a row that wide per token and chosen expert. Counting the output
    // head made it 622 MB on Qwen3-30B-A3B, and DeltaNet's projection, 24 times an expert's
    // width, 800 MB per 1024 tokens on Qwen4-35B-A3B.
    let max_ff = (ffns(model).into_iter().take(n))
        .flat_map(|f| match f {
            Ffn::Gelu { up, .. } => vec![up.rows],
            _ => experts_of(f, true).iter().map(|e| e.gate.rows).collect(),
        })
        .max()
        .unwrap_or(0)
        .max(c.n_ff);
    gpu.keep_resident();
    let opt = |v: &Option<Vec<f32>>| v.as_ref().map(|v| gpu.upload(v));
    let gpu_layers = model
        .layers
        .iter()
        .take(n)
        .map(|l| GpuLayer {
            attn_norm: gpu.upload(&l.attn_norm),
            ffn_norm: gpu.upload(&l.ffn_norm),
            attn_norm_b: opt(&l.attn_norm_b),
            ffn_norm_b: opt(&l.ffn_norm_b),
            bo: opt(&l.bo),
            b_up: match &l.ffn {
                Ffn::Gelu { b_up, .. } => Some(gpu.upload(b_up)),
                _ => None,
            },
            b_down: match &l.ffn {
                Ffn::Gelu { b_down, .. } => Some(gpu.upload(b_down)),
                _ => None,
            },
            bq: opt(&l.bq),
            bk: opt(&l.bk),
            bv: opt(&l.bv),
            q_norm: opt(&l.q_norm),
            k_norm: opt(&l.k_norm),
            kv_norm: l.mla.as_ref().map(|a| gpu.upload(&a.kv_norm)),
            q_a_norm: l
                .mla
                .as_ref()
                .and_then(|a| a.q_a.as_ref())
                .map(|(_, w)| gpu.upload(w)),
            head_strides: l.mla.as_ref().and_then(|a| {
                let ok = |w: &[Weight]| uniform_stride(w).filter(|_| gpu.has_matvec_id(w[0].ty));
                Some([ok(&a.k_b)?, ok(&a.v_b)?])
            }),
            expert_strides: gpu_expert_strides(&gpu, &l.ffn),
        })
        .collect();
    let logits = if covers_all { model.output.rows } else { 0 };
    let scratch = Scratch::new(&gpu, &c, max_ff, logits, 1, 1);
    let batchable = c.head_dim.is_multiple_of(8) && c.head_dim <= 256;
    let q4 = model.qwen4.is_some().then(|| qwen4::attach(&gpu, model, n));
    let accel = Metal {
        q4,
        cache,
        batchable,
        kv_half: !model.precise,
        max_ff,
        batch: Mutex::new(None),
        output_norm: gpu.upload(&model.output_norm),
        output_norm_b: opt(&model.output_norm_b),
        rope_freqs: opt(&model.rope_freqs),
        layers: gpu_layers,
        covers_all,
        kv_dim: c.kv_dim(),
        n_head: c.n_head,
        head_dim: c.mla.map_or(c.head_dim, |m| m.kv_lora + m.rope),
        mla: c.mla.is_some(),
        head_ids: {
            let ids = gpu.alloc(c.n_head);
            // SAFETY: freshly allocated, not yet used by the GPU.
            unsafe { ids.write_u32(0, &(0..c.n_head as u32).collect::<Vec<_>>()) };
            ids
        },
        scratch: Mutex::new(scratch),
        gpu,
    };
    model.set_accelerator(Box::new(accel));
    Ok(())
}
