//! Shares one engine between replies that are written at the same time. A pass uses all of the
//! machine (and buffers that every session shares), so passes run one at a time; between them the
//! engine goes to whoever has used it least.

use std::sync::{Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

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
}
