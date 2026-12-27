//! Shares one engine between replies that are written at the same time. A pass uses all of the
//! machine (and buffers that every session shares), so passes run one at a time; between them the
//! engine goes to whoever has used it least. Where the model takes several sessions a pass, the
//! replies being written can share one ([`Turn::share`]).

use crate::model::Session;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// How long a pass waits for the replies that were in the one before it to pick their next
/// tokens. One that takes longer (its client is slow) isn't waited for again until it is back.
const GATHER: Duration = Duration::from_millis(5);

#[derive(Default)]
pub(crate) struct Turns {
    state: Mutex<State>,
    changed: Condvar,
}

#[derive(Default)]
struct State {
    held: bool,
    /// How much time the last one to get a turn had used then. Whoever comes later, or comes
    /// back from a pause, counts as having used that much: a pause saves up nothing.
    clock: Duration,
    seats: Vec<Seat>,
    next_id: u64,
}

struct Seat {
    id: u64,
    used: Duration,
    waiting: bool,
    share: Share,
}

/// A reply's part of a pass: its session, the tokens it takes in, and how many rows of logits it
/// wants.
pub(crate) struct Job {
    pub(crate) sess: Session,
    pub(crate) tokens: Vec<u32>,
    pub(crate) rows: usize,
}

/// Its session again and the logits, or `None` if the pass panicked.
type Shared = Option<(Session, Vec<f32>)>;

/// Where a seat is in [`Turn::share`].
#[derive(Default)]
enum Share {
    /// Not about to share a pass.
    #[default]
    No,
    /// Picking its next token.
    Soon,
    Ready(Job),
    Running,
    Done(Shared),
}

/// One reply's place among those that run; dropping it gives the place up.
pub(crate) struct Turn<'a> {
    turns: &'a Turns,
    id: u64,
    since: Option<Instant>,
}

impl State {
    fn seat(&mut self, id: u64) -> &mut Seat {
        let mut seats = self.seats.iter_mut();
        seats.find(|s| s.id == id).expect("a seat until dropped")
    }

    fn sit(&mut self) -> u64 {
        self.next_id += 1;
        self.seats.push(Seat {
            id: self.next_id,
            used: self.clock,
            waiting: false,
            share: Share::No,
        });
        self.next_id
    }

    /// Who is next: of those waiting, the one that has used least, the earliest if several have.
    fn next(&self) -> Option<u64> {
        let waiting = self.seats.iter().filter(|s| s.waiting);
        waiting.min_by_key(|s| (s.used, s.id)).map(|s| s.id)
    }
}

impl Turns {
    /// A panic while it was locked leaves nothing half done.
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }

    fn wait<'a>(&self, st: MutexGuard<'a, State>) -> MutexGuard<'a, State> {
        self.changed.wait(st).unwrap_or_else(|p| p.into_inner())
    }

    /// A place among the replies, without a turn yet.
    pub(crate) fn join(&self) -> Turn<'_> {
        Turn {
            turns: self,
            id: self.state().sit(),
            since: None,
        }
    }

    /// A turn once there are no replies at all, for work that can wait.
    pub(crate) fn when_idle(&self) -> Turn<'_> {
        let mut st = self.state();
        while !st.seats.is_empty() {
            st = self.wait(st);
        }
        let id = st.sit();
        drop(st);
        let mut turn = Turn {
            turns: self,
            id,
            since: None,
        };
        turn.take();
        turn
    }
}

impl Turn<'_> {
    /// Waits for the engine; nothing to do if this has it.
    pub(crate) fn take(&mut self) {
        if self.since.is_some() {
            return;
        }
        let mut st = self.turns.state();
        let clock = st.clock;
        let seat = st.seat(self.id);
        seat.used = seat.used.max(clock);
        seat.waiting = true;
        seat.share = Share::No;
        while st.held || st.next() != Some(self.id) {
            st = self.turns.wait(st);
        }
        let seat = st.seat(self.id);
        seat.waiting = false;
        st.clock = seat.used;
        st.held = true;
        self.since = Some(Instant::now());
    }

    /// Lets the others have the engine; nothing to do if this doesn't have it.
    pub(crate) fn release(&mut self) {
        let Some(since) = self.since.take() else {
            return;
        };
        let mut st = self.turns.state();
        st.seat(self.id).used += since.elapsed();
        st.held = false;
        drop(st);
        self.turns.changed.notify_all();
    }

    /// Has `run` do `job` in one pass with those of the other replies that are ready, each charged
    /// its part of the time. Whichever's turn it is runs them all; the rest wait here for theirs.
    pub(crate) fn share(
        &mut self,
        job: Job,
        run: impl FnOnce(&mut [Job]) -> Vec<Vec<f32>>,
    ) -> Shared {
        assert!(self.since.is_none(), "sharing while it has the engine");
        let mut st = self.turns.state();
        let clock = st.clock;
        let seat = st.seat(self.id);
        seat.used = seat.used.max(clock);
        seat.waiting = true;
        seat.share = Share::Ready(job);
        self.turns.changed.notify_all();
        loop {
            let seat = st.seat(self.id);
            if matches!(seat.share, Share::Done(_)) {
                return seat.shared();
            }
            if matches!(seat.share, Share::Ready(_)) && !st.held && st.next() == Some(self.id) {
                break;
            }
            st = self.turns.wait(st);
        }
        st.held = true;
        st.clock = st.seat(self.id).used;
        let until = Instant::now() + GATHER;
        while st.seats.iter().any(|s| matches!(s.share, Share::Soon)) {
            let left = until.saturating_duration_since(Instant::now());
            if left.is_zero() {
                break;
            }
            let waited = self.turns.changed.wait_timeout(st, left);
            st = waited.unwrap_or_else(|p| p.into_inner()).0;
        }
        let (mut ids, mut jobs) = (Vec::new(), Vec::new());
        for s in &mut st.seats {
            match std::mem::take(&mut s.share) {
                Share::Ready(job) => {
                    s.share = Share::Running;
                    s.waiting = false;
                    ids.push(s.id);
                    jobs.push(job);
                }
                // Too late for this one.
                Share::Soon => {}
                other => s.share = other,
            }
        }
        drop(st);
        let since = Instant::now();
        // A panic must reach the others too: they wait for this.
        let logits = catch_unwind(AssertUnwindSafe(|| run(&mut jobs))).ok();
        let used = since.elapsed() / ids.len() as u32;
        let mut logits = logits.map(Vec::into_iter);
        let mut st = self.turns.state();
        for (id, job) in ids.into_iter().zip(jobs) {
            let seat = st.seat(id);
            seat.used += used;
            let of = |l: &mut std::vec::IntoIter<Vec<f32>>| l.next().expect("logits per job");
            seat.share = Share::Done(logits.as_mut().map(of).map(|l| (job.sess, l)));
        }
        st.held = false;
        self.turns.changed.notify_all();
        st.seat(self.id).shared()
    }
}

impl Seat {
    fn shared(&mut self) -> Shared {
        match std::mem::replace(&mut self.share, Share::Soon) {
            Share::Done(shared) => shared,
            _ => unreachable!("a pass that is done"),
        }
    }
}

impl Drop for Turn<'_> {
    fn drop(&mut self) {
        self.release();
        self.turns.state().seats.retain(|s| s.id != self.id);
        self.turns.changed.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
    use std::thread::{scope, sleep};

    const MS: Duration = Duration::from_millis(1);

    fn waiting(t: &Turns) -> usize {
        t.state().seats.iter().filter(|s| s.waiting).count()
    }

    #[test]
    fn only_one_has_the_engine_at_a_time() {
        let (turns, inside) = (Turns::default(), AtomicUsize::new(0));
        scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    let mut t = turns.join();
                    for _ in 0..200 {
                        t.take();
                        assert_eq!(inside.fetch_add(1, SeqCst), 0);
                        inside.fetch_sub(1, SeqCst);
                        t.release();
                    }
                });
            }
        });
        assert!(turns.state().seats.is_empty());
    }

    #[test]
    fn a_short_pass_goes_before_the_next_long_one() {
        let turns = Turns::default();
        let order = Mutex::new(Vec::new());
        let mut long = turns.join();
        long.take();
        scope(|s| {
            s.spawn(|| {
                let mut short = turns.join();
                for _ in 0..3 {
                    short.take();
                    order.lock().unwrap().push("short");
                    short.release();
                }
            });
            while waiting(&turns) == 0 {
                sleep(MS);
            }
            sleep(50 * MS);
            long.release();
            // The short one is out of line for a moment between its passes.
            sleep(20 * MS);
            long.take();
            order.lock().unwrap().push("long");
            long.release();
        });
        assert_eq!(*order.lock().unwrap(), ["short", "short", "short", "long"]);
    }

    #[test]
    fn a_pause_saves_up_no_time() {
        let turns = Turns::default();
        let (mut paused, mut busy) = (turns.join(), turns.join());
        busy.take();
        sleep(20 * MS);
        busy.release();
        busy.take();
        busy.release();
        let clock = turns.state().clock;
        assert!(clock >= 20 * MS);
        paused.take();
        let id = paused.id;
        assert!(turns.state().seat(id).used >= clock);
    }

    #[test]
    fn a_panic_gives_the_engine_back() {
        let turns = Turns::default();
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut t = turns.join();
            t.take();
            panic!("in a pass");
        }));
        assert!(r.is_err());
        turns.join().take();
    }

    #[test]
    fn idle_work_waits_for_every_reply_to_end() {
        let (turns, ran) = (Turns::default(), AtomicBool::new(false));
        let mut reply = turns.join();
        scope(|s| {
            s.spawn(|| {
                let _turn = turns.when_idle();
                ran.store(true, SeqCst);
            });
            reply.take();
            reply.release();
            sleep(20 * MS);
            assert!(!ran.load(SeqCst), "between two passes of a reply");
            drop(reply);
        });
        assert!(ran.load(SeqCst));
    }

    fn job(n: usize) -> Job {
        Job {
            sess: Session::placeholder(n),
            tokens: vec![n as u32],
            rows: 1,
        }
    }

    /// The logits of a job: its token.
    fn echo(jobs: &mut [Job]) -> Vec<Vec<f32>> {
        jobs.iter().map(|j| vec![j.tokens[0] as f32]).collect()
    }

    #[test]
    fn replies_share_passes_and_each_gets_its_own_logits() {
        let (turns, passes, inside) = (Turns::default(), AtomicUsize::new(0), AtomicUsize::new(0));
        let start = std::sync::Barrier::new(4);
        scope(|s| {
            for r in 0..4 {
                let (turns, passes, inside, start) = (&turns, &passes, &inside, &start);
                s.spawn(move || {
                    let mut t = turns.join();
                    start.wait();
                    for i in 0..50 {
                        let n = r * 100 + i;
                        let (sess, l) = t
                            .share(job(n), |jobs| {
                                assert_eq!(inside.fetch_add(1, SeqCst), 0);
                                passes.fetch_add(1, SeqCst);
                                sleep(MS);
                                inside.fetch_sub(1, SeqCst);
                                echo(jobs)
                            })
                            .expect("no panic");
                        assert_eq!((sess.max_ctx, l), (n, vec![n as f32]));
                    }
                });
            }
        });
        // 200 jobs; a few passes go without one that was late.
        let passes = passes.into_inner();
        assert!((50..120).contains(&passes), "{passes} passes");
    }

    #[test]
    fn one_that_has_left_or_is_slow_is_not_waited_for() {
        let turns = Turns::default();
        let (mut a, mut b) = (turns.join(), turns.join());
        scope(|s| {
            s.spawn(|| b.share(job(1), echo).expect("no panic"));
            a.share(job(0), echo).expect("no panic");
        });
        // `b` picks its token, slowly: waited for once.
        a.share(job(0), echo).expect("no panic");
        assert!(matches!(turns.state().seat(b.id).share, Share::No));
        b.share(job(1), echo).expect("no panic");
        drop(b);
        let one = |jobs: &mut [Job]| {
            assert_eq!(jobs.len(), 1);
            echo(jobs)
        };
        a.share(job(0), one).expect("no panic");
    }

    #[test]
    fn a_pass_that_panics_fails_for_all_in_it_and_the_next_one_runs() {
        let turns = Turns::default();
        let start = std::sync::Barrier::new(2);
        scope(|s| {
            for _ in 0..2 {
                s.spawn(|| {
                    let mut t = turns.join();
                    start.wait();
                    assert!(t.share(job(0), |_| panic!("on purpose")).is_none());
                    // Else this one's next job may be in the other's failing pass.
                    start.wait();
                    assert!(t.share(job(0), echo).is_some());
                });
            }
        });
    }

    #[test]
    fn a_shared_pass_and_a_turn_never_overlap() {
        let (turns, inside) = (Turns::default(), AtomicUsize::new(0));
        let alone = || {
            assert_eq!(inside.fetch_add(1, SeqCst), 0);
            inside.fetch_sub(1, SeqCst);
        };
        scope(|s| {
            for r in 0..4 {
                let (turns, alone) = (&turns, &alone);
                s.spawn(move || {
                    let mut t = turns.join();
                    for _ in 0..100 {
                        if r < 2 {
                            t.take();
                            alone();
                            t.release();
                        } else {
                            let run = |jobs: &mut [Job]| {
                                alone();
                                echo(jobs)
                            };
                            t.share(job(r), run).expect("no panic");
                        }
                    }
                });
            }
        });
    }
}
