//! Several sessions in one pass (`Model::forward_many`) get the logits each gets alone.

use rli_models::{Engine, Session};
use std::path::Path;

/// Past this many tokens the fixture's attention is sparse.
const LENGTHS: [usize; 4] = [3, 30, 11, 47];

fn load() -> Engine {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let mut e = Engine::load(dir.join("tiny_qwen4.gguf")).expect("load fixture");
    e.model.precise = true;
    e
}

/// The fixture's context.
const CTX: usize = 256;

/// Token `i` of session `s`.
fn token(e: &Engine, s: usize, i: usize) -> u32 {
    let vocab = e.tokenizer.vocab_size();
    (5 + (i * i + 7 * s + i) % (vocab - 5)) as u32
}

fn tokens(e: &Engine, s: usize, at: std::ops::Range<usize>) -> Vec<u32> {
    at.map(|i| token(e, s, i)).collect()
}

fn close(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    let worst = (got.iter().zip(want)).fold(0.0f32, |w, (a, b)| w.max((a - b).abs()));
    assert!(worst < 2e-3, "{what}: {worst} from the logits alone");
}

/// The logits of the last `rows` of session `s`'s tokens up to `end`, from one pass of its own.
fn alone(e: &Engine, s: usize, end: usize, rows: usize) -> Vec<f32> {
    let all = tokens(e, s, 0..end);
    let mut sess = e.new_session(CTX);
    let logits = e.model.forward_rows(&mut sess, &all, rows);
    logits.expect("logits requested")
}

fn sessions(e: &Engine) -> Vec<Session> {
    let start = |(s, &n): (usize, &usize)| {
        let mut sess = e.new_session(CTX);
        e.model.forward_batch(&mut sess, &tokens(e, s, 0..n), false);
        sess
    };
    LENGTHS.iter().enumerate().map(start).collect()
}

/// Passes that take `takes[s]` tokens of session `s` each, wanting the last `rows[s]` rows.
fn check(e: &Engine, takes: [usize; 4], rows: [usize; 4], what: &str) {
    let mut open = sessions(e);
    let mut at = LENGTHS;
    for pass in 0..12 {
        if (0..4).any(|s| at[s] + takes[s] > CTX) {
            break;
        }
        let new: Vec<_> = (0..4)
            .map(|s| tokens(e, s, at[s]..at[s] + takes[s]))
            .collect();
        let mut lanes: Vec<_> = (open.iter_mut().zip(&new))
            .zip(rows)
            .map(|((sess, new), rows)| (sess, &new[..], rows))
            .collect();
        let got = e.model.forward_many(&mut lanes);
        for s in 0..4 {
            at[s] += takes[s];
            assert_eq!(open[s].len(), at[s]);
            let want = alone(e, s, at[s], rows[s]);
            close(&got[s], &want, &format!("{what}, pass {pass}, session {s}"));
        }
    }
}

fn check_all(e: &Engine, what: &str) {
    check(e, [1; 4], [1; 4], &format!("{what}, a token each"));
    check(e, [1, 4, 2, 5], [1, 4, 1, 5], &format!("{what}, several"));
    // More than a pass takes, and one too long to share.
    check(e, [12, 3, 13, 18], [2; 4], &format!("{what}, many"));
    guesses(e, what);
}

/// Guesses that are taken back leave the sessions beside them alone.
fn guesses(e: &Engine, what: &str) {
    let mut open = sessions(e);
    let mut at = LENGTHS;
    let kv_dim = e.model.cfg.kv_dim();
    for pass in 0..6 {
        let right: Vec<_> = (0..4)
            .map(|s| tokens(e, s, at[s]..at[s] + 1 + s % 3))
            .collect();
        let new: Vec<_> = (right.iter().enumerate())
            .map(|(s, r)| match s {
                0 => r.clone(),
                _ => [&r[..], &[9, 9]].concat(),
            })
            .collect();
        let mut lanes: Vec<_> = (open.iter_mut().zip(&new))
            .map(|(sess, new)| (sess, &new[..], new.len()))
            .collect();
        let got = e.model.forward_many(&mut lanes);
        for s in 0..4 {
            let n = right[s].len();
            at[s] += n;
            open[s].truncate(at[s], kv_dim);
            let want = alone(e, s, at[s], n);
            let got = &got[s][..want.len()];
            close(got, &want, &format!("{what}, guesses {pass}, session {s}"));
        }
    }
}

#[test]
fn sessions_in_one_pass_get_the_logits_they_get_alone() {
    let e = load();
    assert!(!e.model.batches(), "the CPU takes one at a time");
    check_all(&e, "CPU");
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn sessions_in_one_pass_on_metal_get_the_logits_they_get_alone() {
    let mut e = load();
    rli_models::backend::attach(&mut e.model, usize::MAX).expect("attach");
    assert!(e.model.batches());
    check_all(&e, "Metal");

    let mut e = load();
    rli_models::backend::attach(&mut e.model, 3).expect("attach");
    assert!(!e.model.batches(), "a layer is left to the CPU");
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn sessions_in_one_pass_share_a_small_expert_cache() {
    let mut e = load();
    let slots = e.model.cfg.n_expert;
    rli_models::backend::attach_experts(&mut e.model, slots).expect("attach");
    check_all(&e, "streamed experts");
}
