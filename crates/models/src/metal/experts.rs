//! The experts of a model too large for the GPU's memory, streamed: a slab of equal slots holds
//! those in use, an expert a slot, and the rest are read from the file as tokens choose them.
//!
//! A prompt pass is routed on the CPU (`Metal::moe`), which waits for the GPU once a layer, so
//! nothing in flight reads a slot when [`ExpertCache::hold`] gives it to another expert. A
//! token's pass is routed on the GPU, which waits inside a kernel for the experts that aren't
//! in memory ([`ExpertCache::serve`]): ending the command buffer at each layer took as long
//! again as the layers (Qwen4-35B-A3B on an M4: 88 ms a token, and 40 without). Which expert goes is decided by how many tokens chose each, recent ones counting more: least
//! recently used would keep nothing, since a prompt pass goes through the layers in order and
//! uses more experts than there are slots.

use crate::model::{Expert, Ffn, Weight};
use rayon::prelude::*;
use rli_core::metal::{Gpu, Mail};
use rli_gguf::Gguf;
use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Mutex, MutexGuard};
use std::time::Duration;

/// Tokens after which a token's choice of an expert counts half.
const HALF_LIFE: f64 = 2048.0;
/// Passes of up to this many tokens are a reply's: one token, with any guessed after it.
const REPLY_PASS: usize = 32;
/// How many of a prompt's tokens a reply's counts as. A reply uses other experts than the prompt
/// before it, whose thousands of tokens otherwise keep theirs in memory for most of the reply.
const REPLY_WEIGHT: f64 = 16.0;
/// A prompt pass reads an expert of the next layer ahead if about this many of its tokens should
/// choose it, going by the tokens before.
const AHEAD_MIN: f64 = 0.5;
/// Where matrices start in a slot: a multiple of this many bytes.
const ALIGN: usize = 64;
const NONE: u32 = u32::MAX;
/// Experts read by one [`ExpertCache::fill`]: some 50 ms, for which a request may have to wait.
const FILL: usize = 64;

pub(super) struct ExpertCache {
    /// The weight offset of the first slot.
    base: usize,
    stride: usize,
    slots: usize,
    /// An expert's matrices as they lie in slot 0.
    first: Expert,
    n_expert: usize,
    /// How many experts a token chooses in a layer.
    k: usize,
    /// Which layers have experts.
    moe: Vec<bool>,
    /// For tokens routed on the GPU; `None` where it can't wait for the CPU in a kernel.
    mail: Option<Mail>,
    state: Mutex<State>,
    /// The thread that reads experts ahead, during a pass of [`ExpertCache::reading_ahead`].
    ahead: Mutex<Option<Ahead>>,
}

struct Ahead {
    jobs: Sender<Vec<(Expert, u32)>>,
    done: Receiver<()>,
    /// A job was sent and its end not yet waited for.
    reading: bool,
}

struct State {
    /// The slot of each expert (layer by layer), or [`NONE`].
    slot: Vec<u32>,
    /// The expert in each slot, or [`NONE`].
    holds: Vec<u32>,
    /// Each expert's choices so far, the one at token `t` counting 2^(t / HALF_LIFE).
    score: Vec<f64>,
    tokens: f64,
    /// What the score of an expert that every token chose would be.
    total: f64,
    /// The pass each expert was last used in: its slot isn't free during it.
    used: Vec<u64>,
    pass: u64,
    /// The number of the last request a token may have made, and of the last answered.
    seq: u32,
    answered: u32,
    /// The layers the token under way asked for experts in.
    asked: Vec<bool>,
}

impl State {
    /// Counts `used`, as [`ExpertCache::hold`] takes it for a pass of `n` tokens, for expert
    /// `first + e` each. Every layer counts the same tokens, so a layer's share of them passes.
    fn count(&mut self, first: usize, used: impl Iterator<Item = (usize, usize)>, n: usize) {
        let times = if n <= REPLY_PASS { REPLY_WEIGHT } else { 1.0 };
        let tokens = times * n as f64 / self.asked.len() as f64;
        self.tokens += tokens;
        if self.tokens > 512.0 * HALF_LIFE {
            let scale = (-self.tokens / HALF_LIFE).exp2();
            self.score.iter_mut().for_each(|s| *s *= scale);
            self.total *= scale;
            self.tokens = 0.0;
        }
        let weight = (self.tokens / HALF_LIFE).exp2();
        self.total += weight * tokens;
        for (e, count) in used {
            self.score[first + e] += weight * times * count as f64;
        }
    }

    /// Slots for `need` experts: the empty ones, then the least chosen experts', except those the
    /// pass uses and those to `keep`.
    fn free(&self, need: usize, keep: impl Fn(u32) -> bool) -> Vec<u32> {
        let mut free: Vec<(f64, u32)> = Vec::new();
        if need > 0 {
            free.extend(
                (self.holds.iter().zip(0..)).filter_map(|(&k, slot)| match k {
                    NONE => Some((-1.0, slot)),
                    k if self.used[k as usize] == self.pass || keep(k) => None,
                    k => Some((self.score[k as usize], slot)),
                }),
            );
        }
        if need < free.len() {
            free.select_nth_unstable_by(need, |a, b| a.0.total_cmp(&b.0));
            free.truncate(need);
        }
        free.into_iter().map(|(_, slot)| slot).collect()
    }
}

/// The experts a layer's pass uses, held in slots.
pub(super) struct Held {
    /// Each used expert's slot, in the order asked for.
    pub(super) slots: Vec<u32>,
    /// Which of them still have to be read ([`ExpertCache::read`]).
    pub(super) missing: Vec<bool>,
}

/// The size of a slot for these experts, and where each matrix starts in it.
fn layout(e: &Expert) -> ([usize; 3], usize) {
    let up = e.gate.n_bytes().next_multiple_of(ALIGN);
    let down = up + e.up.n_bytes().next_multiple_of(ALIGN);
    (
        [0, up, down],
        down + e.down.n_bytes().next_multiple_of(ALIGN),
    )
}

fn shape(e: &Expert) -> [(rli_core::GgmlType, usize, usize); 3] {
    [&e.gate, &e.up, &e.down].map(|w| (w.ty, w.rows, w.cols))
}

/// The bytes of a slot for the experts of `ffns`, when every MoE layer's have the same shapes and
/// types, with the kernels that read them by slot.
pub(super) fn slot_bytes<'a>(
    ffns: impl Iterator<Item = &'a Ffn>,
    has_id_kernel: impl Fn(rli_core::GgmlType) -> bool,
) -> Option<usize> {
    let mut all = ffns.flat_map(|f| match f {
        Ffn::Moe { experts, .. } => experts.as_slice(),
        _ => &[],
    });
    let first = all.next()?;
    let ok = shape(first).iter().all(|&(ty, ..)| has_id_kernel(ty))
        && all.all(|e| shape(e) == shape(first));
    ok.then(|| layout(first).1)
}

impl ExpertCache {
    /// `slots` slots from weight offset `base` on, for the experts of `ffns` (as
    /// [`slot_bytes`] accepted them), which must be at least one layer's.
    pub(super) fn new<'a>(
        ffns: impl Iterator<Item = &'a Ffn>,
        base: usize,
        slots: usize,
        k: usize,
    ) -> ExpertCache {
        let mut moe = Vec::new();
        let mut found = None;
        for f in ffns {
            moe.push(matches!(f, Ffn::Moe { .. }));
            if let Ffn::Moe { experts, .. } = f {
                found = found.or(Some((experts[0], experts.len())));
            }
        }
        let layers = moe.len();
        let (e, n_expert) = found.expect("an MoE layer");
        assert!(slots >= n_expert);
        let (at, stride) = layout(&e);
        let place = |w: Weight, at| Weight {
            offset: base + at,
            ..w
        };
        ExpertCache {
            base,
            stride,
            slots,
            first: Expert {
                gate: place(e.gate, at[0]),
                up: place(e.up, at[1]),
                down: place(e.down, at[2]),
            },
            n_expert,
            k,
            moe,
            mail: None,
            state: Mutex::new(State {
                slot: vec![NONE; layers * n_expert],
                holds: vec![NONE; slots],
                score: vec![0.0; layers * n_expert],
                tokens: 0.0,
                total: 0.0,
                used: vec![0; layers * n_expert],
                pass: 0,
                seq: 0,
                answered: 0,
                asked: vec![false; layers],
            }),
            ahead: Mutex::new(None),
        }
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }

    fn ahead(&self) -> MutexGuard<'_, Option<Ahead>> {
        self.ahead.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Runs a prompt pass with a thread beside it for [`ExpertCache::read_ahead`].
    pub(super) fn reading_ahead(&self, gpu: &Gpu, file: &Gguf, pass: impl FnOnce()) {
        /// Ends the thread, whose jobs end with their sender, also when the pass panics.
        struct End<'a>(&'a ExpertCache);
        impl Drop for End<'_> {
            fn drop(&mut self) {
                *self.0.ahead() = None;
            }
        }
        std::thread::scope(|scope| {
            let ((jobs, todo), (finished, done)) = (channel::<Vec<(Expert, u32)>>(), channel());
            *self.ahead() = Some(Ahead {
                jobs,
                done,
                reading: false,
            });
            let _end = End(self);
            scope.spawn(move || {
                for job in todo {
                    let job: Vec<(&Expert, u32)> = job.iter().map(|(e, slot)| (e, *slot)).collect();
                    // SAFETY: the slots `read_ahead` gave these experts. Nothing reads them, nor
                    // are they given again, before `hold` has waited for this.
                    unsafe { self.read(gpu, file, &job) };
                    if finished.send(()).is_err() {
                        return;
                    }
                }
            });
            pass();
        });
    }

    /// Starts reading the experts of `layer`, the next one, that a pass of `n` tokens will likely
    /// choose and that aren't in memory, while the GPU works on the layer [`ExpertCache::hold`]
    /// was last called for. To be called in a pass of [`ExpertCache::reading_ahead`].
    pub(super) fn read_ahead(&self, layer: usize, experts: &[Expert], n: usize) {
        let mut ahead = self.ahead();
        let Some(ahead) = ahead.as_mut().filter(|a| !a.reading) else {
            return;
        };
        let mut st = self.state();
        let st = &mut *st;
        let first = layer * self.n_expert;
        // A score is out of `total`, the tokens before weighted as it is.
        let enough = AHEAD_MIN * st.total / n as f64;
        let likely: Vec<usize> = (first..first + self.n_expert)
            .filter(|&key| st.slot[key] == NONE && st.score[key] > 0.0 && st.score[key] >= enough)
            .collect();
        let mine = first as u32..(first + self.n_expert) as u32;
        let slots = st.free(likely.len(), |key| mine.contains(&key));
        let job: Vec<(Expert, u32)> = (likely.iter().zip(slots))
            .map(|(&key, slot)| {
                self.place(st, key, slot);
                (experts[key - first], slot)
            })
            .collect();
        ahead.reading = !job.is_empty() && ahead.jobs.send(job).is_ok();
    }

    pub(super) fn slots(&self) -> usize {
        self.slots
    }

    /// The distance between slots, which is that between their matrices.
    pub(super) fn stride(&self) -> usize {
        self.stride
    }

    /// The matrices of the expert in `slot`.
    pub(super) fn expert(&self, slot: u32) -> Expert {
        let at = |w: Weight| Weight {
            offset: w.offset + slot as usize * self.stride,
            ..w
        };
        let Expert { gate, up, down } = self.first;
        Expert {
            gate: at(gate),
            up: at(up),
            down: at(down),
        }
    }

    /// Puts expert `key` in `slot` in place of the one there.
    fn place(&self, st: &mut State, key: usize, slot: u32) {
        let old = std::mem::replace(&mut st.holds[slot as usize], key as u32);
        if old != NONE {
            st.slot[old as usize] = NONE;
            self.tell(old as usize, NONE);
        }
        st.slot[key] = slot;
        self.tell(key, slot);
    }

    /// Gives each of `used` a slot: experts of `layer` and how many of the pass's `n` tokens
    /// chose them. No GPU work may be in flight. Waits for what is being read ahead.
    pub(super) fn hold(&self, layer: usize, used: &[(usize, usize)], n: usize) -> Held {
        if let Some(a) = self.ahead().as_mut()
            && std::mem::take(&mut a.reading)
        {
            a.done.recv().expect("the thread reading ahead");
        }
        let mut st = self.state();
        let st = &mut *st;
        st.pass += 1;
        let first = layer * self.n_expert;
        st.count(first, used.iter().copied(), n);
        let key = |e: usize| first + e;
        for &(e, _) in used {
            st.used[key(e)] = st.pass;
        }
        let missing: Vec<bool> = used.iter().map(|&(e, _)| st.slot[key(e)] == NONE).collect();
        let need = missing.iter().filter(|&&m| m).count();
        let slots = st.free(need, |_| false);
        let absent = used.iter().zip(&missing).filter(|(_, m)| **m);
        for ((&(e, _), _), slot) in absent.zip(slots) {
            self.place(st, key(e), slot);
        }
        let slots = used.iter().map(|&(e, _)| st.slot[key(e)]).collect();
        Held { slots, missing }
    }

    /// Each expert's share of the tokens so far, recent ones counting more.
    pub(super) fn usage(&self) -> Vec<f32> {
        let st = self.state();
        (st.score.iter().map(|s| (s / st.total.max(1.0)) as f32)).collect()
    }

    /// Takes `usage`, as [`ExpertCache::usage`] gave it, for that of tokens just before these.
    pub(super) fn set_usage(&self, usage: &[f32]) {
        let mut st = self.state();
        if usage.len() != st.score.len() || !usage.iter().all(|u| u.is_finite() && *u >= 0.0) {
            return;
        }
        st.score = usage.iter().map(|&u| f64::from(u) * HALF_LIFE).collect();
        (st.total, st.tokens) = (HALF_LIFE, 0.0);
    }

    /// Reads some of the experts that aren't in memory into empty slots, the most used first and
    /// else as many of each layer (`experts` gives a layer's); false once no slot is empty. No GPU
    /// work may be in flight.
    pub(super) fn fill<'a>(
        &self,
        gpu: &Gpu,
        file: &Gguf,
        experts: impl Fn(usize) -> &'a [Expert],
    ) -> bool {
        let mut st = self.state();
        let st = &mut *st;
        let empty: Vec<u32> = (st.holds.iter().zip(0..))
            .filter_map(|(&k, slot)| (k == NONE).then_some(slot))
            .take(FILL)
            .collect();
        let of_layers = |e| (0..self.moe.len()).map(move |l| (l, e));
        let key = |(l, e): (usize, usize)| l * self.n_expert + e;
        let mut absent: Vec<(usize, usize)> = (0..self.n_expert)
            .flat_map(of_layers)
            .filter(|&at| self.moe[at.0] && st.slot[key(at)] == NONE)
            .collect();
        absent.sort_by(|&a, &b| st.score[key(b)].total_cmp(&st.score[key(a)]));
        absent.truncate(empty.len());
        let job: Vec<(&Expert, u32)> = (absent.iter().zip(empty))
            .map(|(&(l, e), slot)| {
                self.place(st, l * self.n_expert + e, slot);
                (&experts(l)[e], slot)
            })
            .collect();
        // SAFETY: the slots were empty, and the lock on `state` keeps `hold` from giving them.
        unsafe { self.read(gpu, file, &job) };
        !job.is_empty()
    }

    /// Reads experts into their slots from the file, side by side.
    ///
    /// # Safety
    /// The slots are [`ExpertCache::hold`]'s for these experts, each once, and no GPU work in
    /// flight reads them.
    pub(super) unsafe fn read(&self, gpu: &Gpu, file: &Gguf, experts: &[(&Expert, u32)]) {
        let parts: Vec<(Weight, Weight)> = experts
            .iter()
            .flat_map(|&(e, slot)| {
                let to = self.expert(slot);
                [(e.gate, to.gate), (e.up, to.up), (e.down, to.down)]
            })
            .collect();
        parts.par_iter().with_max_len(1).for_each(|(from, to)| {
            // SAFETY: distinct slots, ours alone per the caller contract.
            let out = unsafe { gpu.slab_bytes(to.offset, to.n_bytes()) };
            // As fatal as a fault on the mapping, which is how the other weights are read.
            file.read(from.offset, out)
                .unwrap_or_else(|e| panic!("reading the model file: {e}"));
        });
    }

    /// Lets tokens be routed on the GPU, if this system's Metal can wait for the CPU.
    pub(super) fn enable_waiting(&mut self, gpu: &mut Gpu) {
        if gpu.enable_waiting().is_err() {
            return;
        }
        let (n, k) = (self.moe.len() * self.n_expert, self.k);
        let map = gpu.alloc(n);
        map.words().iter().for_each(|w| w.store(NONE, Relaxed));
        self.mail = Some(Mail {
            map,
            mail: gpu.alloc(4 + 3 * k),
            staging: gpu.alloc((k * self.stride).div_ceil(4)),
            staged: gpu.alloc(k),
            log: gpu.alloc(self.moe.len() * k),
        });
    }

    pub(super) fn mail(&self) -> Option<&Mail> {
        self.mail.as_ref()
    }

    /// Tells the GPU where an expert is now.
    fn tell(&self, key: usize, slot: u32) {
        if let Some(m) = &self.mail {
            m.map.words()[key].store(slot, Relaxed);
        }
    }

    /// The number for the next layer of a token to ask with.
    pub(super) fn next_request(&self) -> u32 {
        let mut st = self.state();
        st.seq = st.seq.wrapping_add(1).max(1);
        st.seq
    }

    /// Answers the GPU if it waits for experts, reading them from the file; else sleeps for a
    /// moment. `experts` gives a layer's. To be called until the token's work is done.
    pub(super) fn serve<'a>(&self, file: &Gguf, experts: impl Fn(usize) -> &'a [Expert]) {
        let m = self.mail.as_ref().expect("enable_waiting");
        let (mail, k) = (m.mail.words(), self.k);
        let seq = mail[0].load(Acquire);
        {
            let mut st = self.state();
            if seq == st.answered {
                drop(st);
                std::thread::sleep(Duration::from_micros(20));
                return;
            }
            st.answered = seq;
        }
        let layer = mail[3].load(Relaxed) as usize;
        let used: Vec<(usize, usize)> = (mail[4..4 + k].iter())
            .map(|e| (e.load(Relaxed) as usize, 1))
            .collect();
        let held = self.hold(layer, &used, 1);
        self.state().asked[layer] = true;
        let experts = experts(layer);
        let mut parts = Vec::new();
        let mut place = 0;
        for (i, &(e, _)) in used.iter().enumerate() {
            let staged = if held.missing[i] {
                let ([gate, up, down], e) = (layout(&experts[e]).0, &experts[e]);
                let at = place as usize * self.stride;
                parts.extend([(e.gate, at + gate), (e.up, at + up), (e.down, at + down)]);
                place += 1;
                place - 1
            } else {
                NONE
            };
            mail[4 + k + i].store(held.slots[i], Relaxed);
            mail[4 + 2 * k + i].store(staged, Relaxed);
        }
        parts.par_iter().with_max_len(1).for_each(|&(from, at)| {
            // SAFETY: distinct parts of staging, which the GPU reads only once answered.
            let out = unsafe { m.staging.bytes_mut(at, from.n_bytes()) };
            file.read(from.offset, out)
                .unwrap_or_else(|e| panic!("reading the model file: {e}"));
        });
        mail[1].store(seq, Release);
    }

    /// Counts the experts a finished token chose in the layers that asked for none.
    pub(super) fn settle(&self) {
        let m = self.mail.as_ref().expect("enable_waiting");
        assert!(
            m.mail.words()[2].load(Acquire) == 0,
            "Metal gave up waiting for experts"
        );
        let mut st = self.state();
        let st = &mut *st;
        let log = m.log.words().chunks_exact(self.k);
        for (layer, (chosen, _)) in log.zip(&self.moe).enumerate().filter(|(_, (_, moe))| **moe) {
            let first = layer * self.n_expert;
            // `hold` has counted those of a layer that asked.
            if !std::mem::take(&mut st.asked[layer]) {
                let chosen = chosen.iter().map(|e| (e.load(Relaxed) as usize, 1));
                st.count(first, chosen, 1);
            }
        }
    }

    /// The bytes of the slab.
    pub(super) fn len(&self) -> usize {
        self.slots * self.stride
    }

    pub(super) fn base(&self) -> usize {
        self.base
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rli_core::GgmlType;

    fn layer(n_expert: usize) -> Ffn {
        let w = Weight {
            ty: GgmlType::F32,
            rows: 4,
            cols: 4,
            offset: 0,
            scale: 1.0,
        };
        let (gate, up, down) = (w, w, w);
        Ffn::Moe {
            router: w,
            experts: vec![Expert { gate, up, down }; n_expert],
            shared: None,
            ungated: None,
            bias: None,
        }
    }

    /// Passes over both layers in turn, with room for one's experts and two of the other's: the
    /// two most chosen of each stay, though others were used since.
    #[test]
    fn hold_keeps_the_most_chosen_experts_over_the_latest() {
        let ffns = [layer(4), layer(4)];
        let cache = ExpertCache::new(ffns.iter(), 0, 6, 2);
        let used = [(0, 9), (1, 9), (2, 1), (3, 1)];
        for pass in 0..4 {
            for l in 0..2 {
                let held = cache.hold(l, &used, 10);
                let mut slots = held.slots.clone();
                slots.sort_unstable();
                slots.dedup();
                assert_eq!(slots.len(), 4, "a slot each");
                assert_eq!(held.missing[0], pass == 0, "pass {pass}, layer {l}");
            }
        }
    }

    /// A reply's experts push out those a longer prompt chose more often.
    #[test]
    fn hold_lets_a_reply_replace_the_prompts_experts() {
        let ffns = [layer(6)];
        let cache = ExpertCache::new(ffns.iter(), 0, 6, 2);
        let mut st = cache.state();
        st.holds.truncate(4); // fewer slots than a layer's experts, so that some must go
        drop(st);
        cache.hold(0, &[(0, 9), (1, 9), (2, 10), (3, 10)], 40);
        // One token with 12 guesses, then one alone.
        cache.hold(0, &[(4, 1), (5, 1)], 13);
        cache.hold(0, &[(0, 1), (1, 1)], 1);
        let held = cache.hold(0, &[(4, 1), (5, 1)], 1);
        assert_eq!(held.missing, [false, false]);
    }

    /// What a process was used for ranks the experts for the next one, reading ahead included.
    #[test]
    fn usage_is_taken_over_by_another_cache() {
        let ffns = [layer(4), layer(4)];
        let cache = ExpertCache::new(ffns.iter(), 0, 6, 2);
        for _ in 0..3 {
            cache.hold(0, &[(1, 40), (2, 20)], 40);
            cache.hold(1, &[(3, 40)], 40);
        }
        let usage = cache.usage();
        let next = ExpertCache::new(ffns.iter(), 0, 6, 2);
        next.set_usage(&usage);
        for (a, b) in usage.iter().zip(next.usage()) {
            assert!((a - b).abs() < 1e-6, "{usage:?}");
        }
        assert!(
            (usage[1] - 1.0).abs() < 0.1 && (usage[2] - 0.5).abs() < 0.1,
            "{usage:?}"
        );
        next.set_usage(&usage[1..]); // another model's
        next.set_usage(&[f32::NAN; 8]);
        assert!((next.usage()[1] - usage[1]).abs() < 1e-6);
    }
}
