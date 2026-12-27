//! minigpt-hybrid (minimal-llm's Qwen4-mini) against a port of its CPU reference,
//! `minigpt-pure/src/hybrid_cpu.rs` (`Model::step`), on small random weights. The weights are
//! made in the reference's own form and written as its exporter is to write them (minimal-llm's
//! `reports/RLI_HYBRID_GGUF_LAYOUT.md`): value heads reordered so that rli's `h % n_k` finds
//! the key head the model's `h / 2` does, q/k/v/z and b/a fused, −exp(a_log), each attention
//! head's query rows then its gate's. So this checks that layout as well as the forward pass;
//! the exporter's own fixture checks that both sides read it alike:
//! `exporter_fixture_matches_hybrid_cpu`, which needs minimal-llm's `data/hybrid_fixture` and so
//! runs only when asked, `RLI_HYBRID_FIXTURE=<dir> cargo test --release -p rli-models --test
//! hybrid -- --ignored`.

use rli_gguf::writer::Writer;
use rli_gguf::{Gguf, Value};
use rli_models::Model;

const D: usize = 32;
const DK: usize = 16;
const NK: usize = 2;
const NV: usize = 4;
const NH: usize = 4;
const NKV: usize = 2;
const HD: usize = 16;
const ROPE: usize = 8;
const THETA: f64 = 1e7;
const E: usize = 6;
const TOP: usize = 2;
const F: usize = 32;
const LAYERS: usize = 5;
const EVERY: usize = 2;
const V: usize = 64;
const EOS: u32 = 63;
const NGRAM: usize = 3;
const PER: usize = 2;
const PDIM: usize = 8;
const TAPS: usize = 4;
const NG_LAYER: usize = 1;
const SIZES: [u64; 4] = [97, 89, 83, 79];
const CONV: usize = 4;
const EPS: f32 = 1e-6;
const KD: usize = NK * DK;
const VD: usize = NV * DK;
const NIN: usize = (NGRAM - 1) * PER * PDIM;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn vec(&mut self, n: usize, mean: f32, scale: f32) -> Vec<f32> {
        (0..n)
            .map(|_| mean + ((self.next() % 2001) as f32 / 1000.0 - 1.0) * scale)
            .collect()
    }
}

fn is_attn(l: usize) -> bool {
    (l + 1).is_multiple_of(EVERY)
}

// ------------------------------------------------------------------ the reference

struct Gdn {
    wq: Vec<f32>,
    wk: Vec<f32>,
    wv: Vec<f32>,
    wz: Vec<f32>,
    wa: Vec<f32>,
    wb: Vec<f32>,
    /// Per channel, CONV taps, the last the current token.
    cq: Vec<f32>,
    ck: Vec<f32>,
    cv: Vec<f32>,
    a_log: Vec<f32>,
    dt: Vec<f32>,
    norm: Vec<f32>,
    wo: Vec<f32>,
}

struct Att {
    wq: Vec<f32>,
    wk: Vec<f32>,
    wv: Vec<f32>,
    wg: Vec<f32>,
    wo: Vec<f32>,
    qn: Vec<f32>,
    kn: Vec<f32>,
}

enum Mix {
    G(Gdn),
    A(Att),
}

struct Moe {
    router: Vec<f32>,
    bias: Vec<f32>,
    gate: Vec<Vec<f32>>,
    up: Vec<Vec<f32>>,
    down: Vec<Vec<f32>>,
    sg: Vec<f32>,
    su: Vec<f32>,
    sd: Vec<f32>,
    s_gate: Vec<f32>,
}

struct Block {
    ln: [Vec<f32>; 2],
    mix: Mix,
    moe: Moe,
    lam: Option<[f32; 2]>,
}

struct Ref {
    emb: Vec<f32>,
    head: Vec<f32>,
    lnf: Vec<f32>,
    table: Vec<f32>,
    key: Vec<f32>,
    value: Vec<f32>,
    nk: Vec<f32>,
    nq: Vec<f32>,
    nc: Vec<f32>,
    /// Per channel, TAPS taps, the last the current token.
    conv: Vec<f32>,
    mult: Vec<u64>,
    offsets: Vec<u64>,
    blocks: Vec<Block>,
}

fn random() -> Ref {
    let mut r = Rng(0x2545_f491_4f6c_dd1d);
    let mut m = |rows: usize, cols: usize| r.vec(rows * cols, 0.0, 0.3);
    let mut blocks = Vec::new();
    let mut r2 = Rng(0x9e37_79b9_7f4a_7c15);
    for l in 0..LAYERS {
        let mix = if is_attn(l) {
            Mix::A(Att {
                wq: m(NH * HD, D),
                wk: m(NKV * HD, D),
                wv: m(NKV * HD, D),
                wg: m(NH * HD, D),
                wo: m(D, NH * HD),
                qn: r2.vec(HD, 1.0, 0.3),
                kn: r2.vec(HD, 1.0, 0.3),
            })
        } else {
            Mix::G(Gdn {
                wq: m(KD, D),
                wk: m(KD, D),
                wv: m(VD, D),
                wz: m(VD, D),
                wa: m(NV, D),
                wb: m(NV, D),
                cq: m(KD, CONV),
                ck: m(KD, CONV),
                cv: m(VD, CONV),
                a_log: r2.vec(NV, 0.5, 1.0),
                dt: r2.vec(NV, -2.0, 1.0),
                norm: r2.vec(DK, 1.0, 0.3),
                wo: m(D, VD),
            })
        };
        let moe = Moe {
            router: m(E, D),
            bias: r2.vec(E, 0.0, 0.5),
            gate: (0..E).map(|_| m(F, D)).collect(),
            up: (0..E).map(|_| m(F, D)).collect(),
            down: (0..E).map(|_| m(D, F)).collect(),
            sg: m(F, D),
            su: m(F, D),
            sd: m(D, F),
            s_gate: m(1, D),
        };
        // Receivers: every layer after the first of its kind.
        let first = (0..l).all(|j| is_attn(j) != is_attn(l));
        let lam = (!first).then(|| {
            let v = r2.vec(2, 0.5, 0.3);
            [v[0], v[1]]
        });
        blocks.push(Block {
            ln: [r2.vec(D, 1.0, 0.3), r2.vec(D, 1.0, 0.3)],
            mix,
            moe,
            lam,
        });
    }
    let offsets = SIZES
        .iter()
        .scan(0, |o, &s| {
            *o += s;
            Some(*o - s)
        })
        .collect();
    let rows: u64 = SIZES.iter().sum();
    let mult = (0..NGRAM).map(|_| r2.next() | 1).collect();
    Ref {
        emb: m(V, D),
        head: m(V, D),
        lnf: r2.vec(D, 1.0, 0.3),
        table: m(rows as usize, PDIM),
        key: m(D, NIN),
        value: m(D, NIN),
        nk: r2.vec(D, 1.0, 0.3),
        nq: r2.vec(D, 1.0, 0.3),
        nc: r2.vec(D, 1.0, 0.3),
        conv: m(D, TAPS),
        mult,
        offsets,
        blocks,
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn mul(w: &[f32], x: &[f32]) -> Vec<f32> {
    w.chunks_exact(x.len()).map(|r| dot(r, x)).collect()
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

fn rms(x: &[f32], w: &[f32]) -> Vec<f32> {
    x.chunks(w.len())
        .flat_map(|r| {
            let s = 1.0 / (dot(r, r) / w.len() as f32 + EPS).sqrt();
            r.iter().zip(w).map(move |(v, w)| v * s * w)
        })
        .collect()
}

fn l2norm(x: &mut [f32], scale: f32) {
    for h in x.chunks_mut(DK) {
        let s = scale / (dot(h, h) + EPS).sqrt();
        h.iter_mut().for_each(|v| *v *= s);
    }
}

/// The short conv at one token: `hist` the last CONV − 1 inputs, oldest first.
fn conv(x: &[f32], hist: &[f32], w: &[f32]) -> Vec<f32> {
    let ch = x.len();
    (0..ch)
        .map(|c| {
            let w = &w[c * CONV..][..CONV];
            w[CONV - 1] * x[c] + (0..CONV - 1).map(|j| w[j] * hist[j * ch + c]).sum::<f32>()
        })
        .collect()
}

fn shift(hist: &mut [f32], x: &[f32]) {
    let at = hist.len() - x.len();
    hist.copy_within(x.len().., 0);
    hist[at..].copy_from_slice(x);
}

fn rope(x: &mut [f32], t: usize) {
    let half = ROPE / 2;
    for i in 0..half {
        let ang = t as f64 * THETA.powf(-2.0 * i as f64 / ROPE as f64);
        let (c, s) = (ang.cos() as f32, ang.sin() as f32);
        for h in x.chunks_mut(HD) {
            let (a, b) = (h[i], h[i + half]);
            (h[i], h[i + half]) = (a * c - b * s, b * c + a * s);
        }
    }
}

enum St {
    G {
        s: Vec<f32>,
        q: Vec<f32>,
        k: Vec<f32>,
        v: Vec<f32>,
    },
    A {
        k: Vec<f32>,
        v: Vec<f32>,
    },
}

struct Sess {
    /// Per token and layer: the chosen experts with their weights, and the margin.
    routes: Vec<(Vec<(usize, f32)>, f32)>,
    ids: Vec<u32>,
    layers: Vec<St>,
    ple: Vec<f32>,
}

impl Ref {
    fn session(&self) -> Sess {
        let layers = (0..LAYERS)
            .map(|l| match is_attn(l) {
                true => St::A {
                    k: Vec::new(),
                    v: Vec::new(),
                },
                false => St::G {
                    s: vec![0.0; NV * DK * DK],
                    q: vec![0.0; (CONV - 1) * KD],
                    k: vec![0.0; (CONV - 1) * KD],
                    v: vec![0.0; (CONV - 1) * VD],
                },
            })
            .collect();
        Sess {
            routes: Vec::new(),
            ids: Vec::new(),
            layers,
            ple: vec![0.0; (TAPS - 1) * NGRAM * D],
        }
    }

    /// `NgramHash::rows` of the last token.
    fn ngram_rows(&self, ids: &[u32]) -> Vec<usize> {
        let i = ids.len() - 1;
        let mut ctx = [ids[i]; NGRAM];
        let mut cut = false;
        for s in 1..NGRAM {
            let tok = if s <= i && !cut { ids[i - s] } else { EOS };
            cut = cut || s > i || tok == EOS;
            ctx[s] = if cut { EOS } else { tok };
        }
        let mut out = Vec::new();
        for len in 2..=NGRAM {
            let mixed = ctx[..len]
                .iter()
                .zip(&self.mult)
                .fold(0u64, |m, (&t, &k)| m ^ (t as u64).wrapping_mul(k));
            for _ in 0..PER {
                let h = out.len();
                out.push((mixed % SIZES[h] + self.offsets[h]) as usize);
            }
        }
        out
    }

    fn ngram(&self, ids: &[u32], hist: &mut [f32], x: &mut [f32]) {
        let e: Vec<f32> = self
            .ngram_rows(ids)
            .iter()
            .flat_map(|&r| self.table[r * PDIM..][..PDIM].to_vec())
            .collect();
        let (key, mut gated) = (rms(&mul(&self.key, &e), &self.nk), mul(&self.value, &e));
        let sc = dot(&key, &rms(x, &self.nq)) / (D as f32).sqrt();
        let sign = if sc > 0.0 {
            1.0
        } else if sc < 0.0 {
            -1.0
        } else {
            0.0
        };
        let gate = sigmoid(sign * sc.abs().max(1e-6).sqrt());
        gated.iter_mut().for_each(|v| *v *= gate);
        let normed = rms(&gated, &self.nc);
        for c in 0..D {
            let w = &self.conv[c * TAPS..][..TAPS];
            let mut pre = w[TAPS - 1] * normed[c];
            for k in 0..TAPS - 1 {
                pre += w[k] * hist[k * NGRAM * D + c];
            }
            x[c] += gated[c] + silu(pre);
        }
        shift(hist, &normed);
    }

    fn step(&self, s: &mut Sess, id: u32) -> Vec<f32> {
        s.ids.push(id);
        let mut x = self.emb[id as usize * D..][..D].to_vec();
        let mut v0: [Vec<f32>; 2] = [Vec::new(), Vec::new()];
        for (l, (b, st)) in self.blocks.iter().zip(&mut s.layers).enumerate() {
            if l == NG_LAYER {
                self.ngram(&s.ids, &mut s.ple, &mut x);
            }
            let kind = usize::from(is_attn(l));
            let n = rms(&x, &b.ln[0]);
            let mix_v = |v: &mut [f32], v0: &mut Vec<f32>| match b.lam {
                None if v0.is_empty() => *v0 = v.to_vec(),
                None => {}
                Some([a, c]) => v
                    .iter_mut()
                    .zip(v0.iter())
                    .for_each(|(v, &z)| *v = a * *v + c * z),
            };
            let y = match (&b.mix, st) {
                (Mix::G(p), St::G { s, q, k, v }) => {
                    gdn(p, &n, s, [q, k, v], |v| mix_v(v, &mut v0[kind]))
                }
                (Mix::A(p), St::A { k, v }) => attn(p, &n, k, v, |v| mix_v(v, &mut v0[kind])),
                _ => unreachable!(),
            };
            x.iter_mut().zip(&y).for_each(|(x, y)| *x += y);
            let n = rms(&x, &b.ln[1]);
            s.routes.push(choose(&b.moe, &n));
            let y = moe(&b.moe, &n);
            x.iter_mut().zip(&y).for_each(|(x, y)| *x += y);
        }
        mul(&self.head, &rms(&x, &self.lnf))
    }
}

fn gdn(
    p: &Gdn,
    x: &[f32],
    s: &mut [f32],
    [hq, hk, hv]: [&mut Vec<f32>; 3],
    mix: impl FnOnce(&mut [f32]),
) -> Vec<f32> {
    let (qr, kr, vr) = (mul(&p.wq, x), mul(&p.wk, x), mul(&p.wv, x));
    let (mut q, mut k, mut v) = (
        conv(&qr, hq, &p.cq),
        conv(&kr, hk, &p.ck),
        conv(&vr, hv, &p.cv),
    );
    shift(hq, &qr);
    shift(hk, &kr);
    shift(hv, &vr);
    for t in [&mut q, &mut k, &mut v] {
        t.iter_mut().for_each(|v| *v = silu(*v));
    }
    mix(&mut v);
    l2norm(&mut q, 1.0 / (DK as f32).sqrt());
    l2norm(&mut k, 1.0);
    let (a, b) = (mul(&p.wa, x), mul(&p.wb, x));
    let mut o = vec![0.0; VD];
    for (h, sh) in s.chunks_mut(DK * DK).enumerate() {
        // The model's sharing: consecutive value heads read one key head.
        let kh = h / (NV / NK);
        let (qh, khv) = (&q[kh * DK..][..DK], &k[kh * DK..][..DK]);
        let sp = a[h] + p.dt[h];
        let sp = if sp > 20.0 { sp } else { sp.exp().ln_1p() };
        let (decay, beta) = ((-p.a_log[h].exp() * sp).exp(), sigmoid(b[h]));
        for (i, row) in sh.chunks_mut(DK).enumerate() {
            let e = beta * (v[h * DK + i] - decay * dot(row, khv));
            row.iter_mut()
                .zip(khv)
                .for_each(|(r, &k)| *r = decay * *r + e * k);
            o[h * DK + i] = dot(row, qh);
        }
    }
    let mut y = rms(&o, &p.norm);
    y.iter_mut()
        .zip(mul(&p.wz, x))
        .for_each(|(y, z)| *y *= sigmoid(z));
    mul(&p.wo, &y)
}

fn attn(
    p: &Att,
    x: &[f32],
    ks: &mut Vec<f32>,
    vs: &mut Vec<f32>,
    mix: impl FnOnce(&mut [f32]),
) -> Vec<f32> {
    let t = ks.len() / (NKV * HD);
    let (mut q, mut k, mut v) = (
        rms(&mul(&p.wq, x), &p.qn),
        rms(&mul(&p.wk, x), &p.kn),
        mul(&p.wv, x),
    );
    mix(&mut v);
    rope(&mut q, t);
    rope(&mut k, t);
    ks.extend(k);
    vs.extend(v);
    let mut y = vec![0.0; NH * HD];
    for (h, (qh, yh)) in q.chunks(HD).zip(y.chunks_mut(HD)).enumerate() {
        let at = |j: usize| (j * NKV + h / (NH / NKV)) * HD;
        let mut a: Vec<f32> = (0..=t)
            .map(|j| dot(qh, &ks[at(j)..][..HD]) / (HD as f32).sqrt())
            .collect();
        let mx = a.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        a.iter_mut().for_each(|s| *s = (*s - mx).exp());
        let z: f32 = a.iter().sum();
        for (j, s) in a.iter().enumerate() {
            yh.iter_mut()
                .zip(&vs[at(j)..][..HD])
                .for_each(|(y, v)| *y += s / z * v);
        }
    }
    y.iter_mut()
        .zip(mul(&p.wg, x))
        .for_each(|(y, g)| *y *= sigmoid(g));
    mul(&p.wo, &y)
}

/// The chosen experts with their weights, and by how much the last one beat the next.
fn choose(p: &Moe, x: &[f32]) -> (Vec<(usize, f32)>, f32) {
    let l = mul(&p.router, x);
    let rank = |e: usize| l[e] + p.bias[e];
    let mut sel: Vec<usize> = (0..E).collect();
    sel.sort_by(|&a, &c| rank(c).total_cmp(&rank(a)));
    let margin = rank(sel[TOP - 1]) - rank(sel[TOP]);
    sel.truncate(TOP);
    let mx = sel.iter().map(|&e| l[e]).fold(f32::NEG_INFINITY, f32::max);
    let z: f32 = sel.iter().map(|&e| (l[e] - mx).exp()).sum();
    let chosen = sel.iter().map(|&e| (e, (l[e] - mx).exp() / z)).collect();
    (chosen, margin)
}

fn moe(p: &Moe, x: &[f32]) -> Vec<f32> {
    let expert = |g: &[f32], u: &[f32], d: &[f32]| {
        let (g, u) = (mul(g, x), mul(u, x));
        let h: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| silu(g) * u).collect();
        mul(d, &h)
    };
    let mut out = vec![0.0; D];
    for (e, w) in choose(p, x).0 {
        let y = expert(&p.gate[e], &p.up[e], &p.down[e]);
        out.iter_mut().zip(&y).for_each(|(o, y)| *o += w * y);
    }
    let y = expert(&p.sg, &p.su, &p.sd);
    let w = sigmoid(dot(x, &p.s_gate));
    out.iter_mut().zip(&y).for_each(|(o, y)| *o += w * y);
    out
}

// ------------------------------------------------------------------ the GGUF

/// Rows `n` at a time from `w`, in the order of `blocks`.
fn row_blocks(w: &[f32], cols: usize, n: usize, blocks: &[usize]) -> Vec<f32> {
    blocks
        .iter()
        .flat_map(|&b| w[b * n * cols..][..n * cols].to_vec())
        .collect()
}

/// The model as its exporter writes it, without the metadata key `skip`.
fn write(r: &Ref, name: &str, skip: &str) -> std::path::PathBuf {
    let path =
        std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("hybrid_{name}.gguf"));
    let a = "minigpt-hybrid";
    let key = |k: &str| format!("{a}.{k}");
    let u = |v: usize| Value::U32(v as u32);
    let us = |v: &[u64]| Value::Array(v.iter().map(|&x| Value::U64(x)).collect());
    let mut w = Writer::new();
    w.kv("general.architecture", Value::String(a.into()));
    let mut kvs = vec![
        (key("rope.freq_base"), Value::F32(THETA as f32)),
        (key("norm_epsilon"), Value::F32(EPS)),
        (key("ngram.sizes"), us(&SIZES)),
        (key("ngram.offsets"), us(&r.offsets)),
        (key("ngram.mult"), us(&r.mult)),
    ];
    for (k, v) in [
        ("vocab_size", V),
        ("embedding_length", D),
        ("block_count", LAYERS),
        ("attention_every", EVERY),
        ("gdn.qk_heads", NK),
        ("gdn.v_heads", NV),
        ("gdn.key_length", DK),
        ("gdn.value_length", DK),
        ("gdn.conv_kernel", CONV),
        ("attention.head_count", NH),
        ("attention.head_count_kv", NKV),
        ("attention.key_length", HD),
        ("rope.dimension_count", ROPE),
        ("expert_count", E),
        ("expert_used_count", TOP),
        ("expert_feed_forward_length", F),
        ("ngram.n", NGRAM),
        ("ngram.layer", NG_LAYER),
        ("ngram.heads", (NGRAM - 1) * PER),
        ("ngram.dim", PDIM),
        ("ngram.taps", TAPS),
        ("eos_token_id", EOS as usize),
    ] {
        kvs.push((key(k), u(v)));
    }
    for (k, v) in kvs.into_iter().filter(|(k, _)| k != skip) {
        w.kv(&k, v);
    }
    // [rows, cols] as the layout writes them; GGUF's dims are the reverse.
    let mut t = |name: &str, shape: &[usize], data: &[f32]| {
        let dims: Vec<u64> = shape.iter().rev().map(|&x| x as u64).collect();
        assert_eq!(data.len(), shape.iter().product::<usize>(), "{name}");
        w.tensor_f32(name, &dims, data);
    };
    t("token_embd.weight", &[V, D], &r.emb);
    t("output.weight", &[V, D], &r.head);
    t("output_norm.weight", &[D], &r.lnf);
    let rows: u64 = SIZES.iter().sum();
    t(
        "per_layer_token_embd.weight",
        &[rows as usize, PDIM],
        &r.table,
    );
    let p = |s: &str| format!("blk.{NG_LAYER}.{s}");
    t(&p("ple_key.weight"), &[D, NIN], &r.key);
    t(&p("ple_value.weight"), &[D, NIN], &r.value);
    t(&p("ple_norm_key.weight"), &[D], &r.nk);
    t(&p("ple_norm_query.weight"), &[D], &r.nq);
    t(&p("ple_norm_conv.weight"), &[D], &r.nc);
    t(&p("ple_conv1d.weight"), &[D, TAPS], &r.conv);
    // Stored value head p is the model's head h with p = (h % r)·NK + h / r.
    let ratio = NV / NK;
    let mut heads = vec![0; NV];
    for h in 0..NV {
        heads[(h % ratio) * NK + h / ratio] = h;
    }
    for (l, b) in r.blocks.iter().enumerate() {
        let p = |s: &str| format!("blk.{l}.{s}");
        t(&p("attn_norm.weight"), &[D], &b.ln[0]);
        t(&p("ffn_norm.weight"), &[D], &b.ln[1]);
        if let Some(m) = b.lam {
            t(&p("attn_v_mix"), &[2], &m);
        }
        match &b.mix {
            Mix::G(g) => {
                let qkvz = [
                    g.wq.clone(),
                    g.wk.clone(),
                    row_blocks(&g.wv, D, DK, &heads),
                    row_blocks(&g.wz, D, DK, &heads),
                ]
                .concat();
                t(&p("attn_qkv_gate.weight"), &[2 * KD + 2 * VD, D], &qkvz);
                let ba = [
                    row_blocks(&g.wb, D, 1, &heads),
                    row_blocks(&g.wa, D, 1, &heads),
                ]
                .concat();
                t(&p("ssm_beta_alpha.weight"), &[2 * NV, D], &ba);
                let cv = row_blocks(&g.cv, CONV, DK, &heads);
                t(
                    &p("ssm_conv1d.weight"),
                    &[2 * KD + VD, CONV],
                    &[g.cq.clone(), g.ck.clone(), cv].concat(),
                );
                let ssm_a: Vec<f32> = heads.iter().map(|&h| -g.a_log[h].exp()).collect();
                t(&p("ssm_a"), &[NV], &ssm_a);
                let dt: Vec<f32> = heads.iter().map(|&h| g.dt[h]).collect();
                t(&p("ssm_dt.bias"), &[NV], &dt);
                t(&p("ssm_norm.weight"), &[DK], &g.norm);
                let out: Vec<f32> =
                    g.wo.as_chunks::<VD>()
                        .0
                        .iter()
                        .flat_map(|row| row_blocks(&row[..], 1, DK, &heads))
                        .collect();
                t(&p("ssm_out.weight"), &[D, VD], &out);
            }
            Mix::A(at) => {
                let qg: Vec<f32> = (0..NH)
                    .flat_map(|h| {
                        [
                            &at.wq[h * HD * D..][..HD * D],
                            &at.wg[h * HD * D..][..HD * D],
                        ]
                        .concat()
                    })
                    .collect();
                t(&p("attn_q.weight"), &[2 * NH * HD, D], &qg);
                t(&p("attn_k.weight"), &[NKV * HD, D], &at.wk);
                t(&p("attn_v.weight"), &[NKV * HD, D], &at.wv);
                t(&p("attn_output.weight"), &[D, NH * HD], &at.wo);
                t(&p("attn_q_norm.weight"), &[HD], &at.qn);
                t(&p("attn_k_norm.weight"), &[HD], &at.kn);
            }
        }
        let m = &b.moe;
        t(&p("ffn_gate_inp.weight"), &[E, D], &m.router);
        t(&p("exp_probs_b.bias"), &[E], &m.bias);
        t(&p("ffn_gate_exps.weight"), &[E, F, D], &m.gate.concat());
        t(&p("ffn_up_exps.weight"), &[E, F, D], &m.up.concat());
        t(&p("ffn_down_exps.weight"), &[E, D, F], &m.down.concat());
        t(&p("ffn_gate_shexp.weight"), &[F, D], &m.sg);
        t(&p("ffn_up_shexp.weight"), &[F, D], &m.su);
        t(&p("ffn_down_shexp.weight"), &[D, F], &m.sd);
        t(&p("ffn_gate_inp_shexp.weight"), &[D], &m.s_gate);
    }
    w.write(&path).expect("write model");
    path
}

fn load(path: &std::path::Path) -> Model {
    let mut m = Model::load(Gguf::open(path).expect("open")).expect("load");
    m.precise = true;
    m
}

/// Starts after an end-of-text as a prompt does; two more inside cut the n-grams.
fn prompt() -> Vec<u32> {
    let mut r = Rng(0x1234_5678_9abc_def1);
    (0..40)
        .map(|i| match i {
            0 | 11 | 25 => EOS,
            _ => (r.next() % (V as u64 - 1)) as u32,
        })
        .collect()
}

/// Largest difference over the largest magnitude of `want`.
fn rel_err(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    let top = want.iter().fold(0f32, |a, v| a.max(v.abs()));
    got.iter()
        .zip(want)
        .fold(0f32, |a, (g, w)| a.max((g - w).abs()))
        / top
}

fn reference(r: &Ref, ids: &[u32]) -> Vec<f32> {
    let mut s = r.session();
    ids.iter().flat_map(|&i| r.step(&mut s, i)).collect()
}

#[test]
fn a_prompt_pass_matches_the_reference_at_every_position() {
    let r = random();
    let m = load(&write(&r, "batch", ""));
    let ids = prompt();
    let want = reference(&r, &ids);
    let mut s = m.new_session(256);
    let got = m.forward_rows(&mut s, &ids, ids.len()).expect("logits");
    let err = rel_err(&got, &want);
    assert!(err < 1e-4, "relative error {err:e}");
}

#[test]
fn decoding_a_token_at_a_time_matches_the_reference() {
    let r = random();
    let m = load(&write(&r, "decode", ""));
    let ids = prompt();
    let want = reference(&r, &ids);
    let mut s = m.new_session(256);
    // A prompt pass, then one token per pass, as generation runs.
    let mut got = m.forward_rows(&mut s, &ids[..7], 7).expect("logits");
    for &id in &ids[7..] {
        got.extend(m.forward(&mut s, id, true).expect("logits"));
    }
    let err = rel_err(&got, &want);
    assert!(err < 1e-4, "relative error {err:e}");
}

#[test]
fn the_trace_holds_the_reference_choices() {
    let r = random();
    let m = load(&write(&r, "trace", ""));
    m.set_trace(true);
    let mut want = r.session();
    let mut s = m.new_session(256);
    for id in prompt() {
        r.step(&mut want, id);
        m.forward(&mut s, id, true);
    }
    let got = m.take_trace();
    assert_eq!(got.len(), prompt().len() * LAYERS);
    for (i, (g, (chosen, margin))) in got.iter().zip(&want.routes).enumerate() {
        assert_eq!(g.chosen.len(), TOP);
        for (a, b) in g.chosen.iter().zip(chosen) {
            assert_eq!(a.0, b.0, "choice {i}");
            assert!((a.1 - b.1).abs() < 1e-4, "choice {i}: {} {}", a.1, b.1);
        }
        let d = (g.margin.expect("a margin") - margin).abs();
        assert!(d < 1e-3, "choice {i}: margin off by {d}");
    }
    assert!(m.take_trace().is_empty(), "taken once");
}

#[test]
fn tracing_leaves_the_logits_alone() {
    let r = random();
    let mut m = load(&write(&r, "trace_logits", ""));
    m.precise = false;
    let run = |m: &Model| {
        let mut s = m.new_session(256);
        let mut out = m.forward_rows(&mut s, &prompt(), 1).expect("logits");
        out.extend(m.forward(&mut s, 5, true).expect("logits"));
        out
    };
    let without = run(&m);
    m.set_trace(true);
    assert_eq!(without, run(&m));
    assert!(!m.take_trace().is_empty());
}

#[test]
fn a_value_mix_on_a_first_layer_is_refused() {
    let mut r = random();
    r.blocks[0].lam = Some([0.5, 0.5]);
    let path = write(&r, "bad_mix", "");
    let err = Model::load(Gguf::open(&path).expect("open"))
        .err()
        .expect("refused");
    assert!(err.to_string().contains("attn_v_mix"), "{err}");
}

#[test]
fn missing_metadata_is_refused() {
    let r = random();
    for k in [
        "attention_every",
        "ngram.mult",
        "norm_epsilon",
        "vocab_size",
        "gdn.value_length",
    ] {
        let path = write(&r, &format!("without_{k}"), &format!("minigpt-hybrid.{k}"));
        let err = Model::load(Gguf::open(&path).expect("open")).err();
        assert!(err.is_some(), "loaded without {k}");
    }
}

#[test]
fn a_truncated_session_continues_like_a_fresh_one() {
    let r = random();
    let m = load(&write(&r, "truncate", ""));
    let ids = prompt();
    let want = reference(&r, &ids);
    let mut s = m.new_session(256);
    m.forward_rows(&mut s, &ids[..30], 0);
    // Back to before the second end-of-text, which the recurrent state can't undo by itself.
    s.truncate(20, m.cfg.kv_dim());
    let got = m.forward_rows(&mut s, &ids[20..], 20).expect("logits");
    let err = rel_err(&got, &want[20 * V..]);
    assert!(err < 1e-4, "relative error {err:e}");
}

/// minimal-llm's fixture (`minigpt-pure hybrid-fixture`): `tiny.gguf` from its exporter, with the
/// real tokenizer, and `tiny_ref.jsonl`, per prompt the ids, the top-5 logits after every token and
/// 32 greedy tokens from hybrid_cpu.rs. A prompt starting `<chat>` is a user turn of its chat format.
#[test]
#[ignore = "needs minimal-llm's fixture in RLI_HYBRID_FIXTURE"]
fn exporter_fixture_matches_hybrid_cpu() {
    let dir = std::env::var("RLI_HYBRID_FIXTURE").expect("RLI_HYBRID_FIXTURE");
    let engine = rli_models::Engine::load(format!("{dir}/tiny.gguf")).expect("load fixture");
    assert_eq!(engine.template, rli_models::ChatTemplate::Hybrid);
    let refs = std::fs::read_to_string(format!("{dir}/tiny_ref.jsonl")).expect("tiny_ref.jsonl");
    // The CPU, then every layer on Metal where it is built.
    for gpu in [false, cfg!(all(feature = "metal", target_os = "macos"))] {
        let mut model = Model::load(Gguf::open(format!("{dir}/tiny.gguf")).unwrap()).unwrap();
        model.precise = true;
        if gpu {
            let layers = model.cfg.n_layer;
            rli_models::backend::attach(&mut model, layers).expect("attach Metal");
        }
        check_fixture(&engine, &model, &refs, if gpu { "Metal" } else { "CPU" });
    }
}

fn check_fixture(engine: &rli_models::Engine, model: &Model, refs: &str, on: &str) {
    let v = model.vocab_size();
    let mut n = 0;
    for line in refs.lines() {
        let r: serde_json::Value = serde_json::from_str(line).unwrap();
        let prompt = r["prompt"].as_str().unwrap();
        let u32s = |k: &str| -> Vec<u32> {
            (r[k].as_array().unwrap().iter())
                .map(|x| x.as_u64().unwrap() as u32)
                .collect()
        };
        let (ids, greedy) = (u32s("ids"), u32s("greedy"));
        let encoded = match prompt.strip_prefix("<chat>") {
            Some(q) => engine.chat_tokens(&[rli_models::Message::new("user", q)]),
            None => engine.tokenizer.encode(prompt, true, false),
        };
        assert_eq!(encoded, ids, "ids of {prompt:?}");

        let mut s = model.new_session(512);
        let logits = model.forward_rows(&mut s, &ids, ids.len()).unwrap();
        for (pos, (row, top5)) in logits
            .chunks_exact(v)
            .zip(r["top5"].as_array().unwrap())
            .enumerate()
        {
            let top5: Vec<(usize, f32)> = (top5.as_array().unwrap().iter())
                .map(|p| {
                    (
                        p[0].as_u64().unwrap() as usize,
                        p[1].as_f64().unwrap() as f32,
                    )
                })
                .collect();
            let scale = top5.iter().fold(0f32, |a, t| a.max(t.1.abs()));
            for &(id, want) in &top5 {
                let err = (row[id] - want).abs() / scale;
                assert!(
                    err < 1e-4,
                    "{prompt:?} position {pos}, token {id}: {} vs {want}",
                    row[id]
                );
            }
            assert_eq!(
                argmax(row),
                top5[0].0 as u32,
                "{on}: {prompt:?} position {pos}"
            );
        }
        let mut got = vec![argmax(&logits[(ids.len() - 1) * v..])];
        while got.len() < greedy.len() {
            let l = model.forward(&mut s, *got.last().unwrap(), true).unwrap();
            got.push(argmax(&l));
        }
        assert_eq!(got, greedy, "{on}: greedy tokens after {prompt:?}");
        n += 1;
    }
    assert!(n > 0, "no prompts in tiny_ref.jsonl");
}

fn argmax(l: &[f32]) -> u32 {
    (0..l.len()).max_by(|&a, &b| l[a].total_cmp(&l[b])).unwrap() as u32
}

/// The same model with every layer on Metal: a prompt pass, then a token at a time.
#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn metal_matches_the_reference() {
    let r = random();
    let mut m = load(&write(&r, "metal", ""));
    rli_models::backend::attach(&mut m, LAYERS).expect("attach Metal");
    let ids = prompt();
    let want = reference(&r, &ids);
    let mut s = m.new_session(256);
    let got = m.forward_rows(&mut s, &ids, ids.len()).expect("logits");
    let err = rel_err(&got, &want);
    assert!(err < 1e-4, "prompt pass: relative error {err:e}");

    let mut s = m.new_session(256);
    let mut got = m.forward_rows(&mut s, &ids[..7], 7).expect("logits");
    for &id in &ids[7..] {
        got.extend(m.forward(&mut s, id, true).expect("logits"));
    }
    let err = rel_err(&got, &want);
    assert!(err < 1e-4, "decoding: relative error {err:e}");
}

/// Sessions at different positions in one pass on Metal.
#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn metal_sessions_in_one_pass_match_the_reference() {
    let r = random();
    let mut m = load(&write(&r, "metal_lanes", ""));
    rli_models::backend::attach(&mut m, LAYERS).expect("attach Metal");
    let ids = prompt();
    let want = reference(&r, &ids);
    let starts = [3, 12, 7];
    let mut open: Vec<_> = (starts.iter())
        .map(|&n| {
            let mut s = m.new_session(256);
            m.forward_batch(&mut s, &ids[..n], false);
            s
        })
        .collect();
    let mut at = starts;
    let takes = [1, 2, 5];
    while (0..3).all(|i| at[i] + takes[i] <= ids.len()) {
        let mut lanes: Vec<_> = (open.iter_mut().enumerate())
            .map(|(i, s)| (s, &ids[at[i]..at[i] + takes[i]], takes[i]))
            .collect();
        let got = m.forward_many(&mut lanes);
        for i in 0..3 {
            let want = &want[at[i] * V..(at[i] + takes[i]) * V];
            let err = rel_err(&got[i], want);
            assert!(err < 1e-4, "session {i} at {}: {err:e}", at[i]);
            at[i] += takes[i];
        }
    }
}

/// Expert streaming and partial offload have no hybrid kernels; they refuse rather than run.
#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn metal_refuses_what_it_cannot_run() {
    let r = random();
    let mut m = load(&write(&r, "metal_partial", ""));
    let err = rli_models::backend::attach(&mut m, LAYERS - 1).expect_err("partial offload");
    assert!(err.to_string().contains("every layer"), "{err}");
    let err = rli_models::backend::attach_experts(&mut m, 2).expect_err("streaming");
    assert!(err.to_string().contains("expert streaming"), "{err}");
}
