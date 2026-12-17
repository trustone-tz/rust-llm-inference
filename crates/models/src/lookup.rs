//! Guesses at a reply's next tokens from the text before them: where its last tokens have stood
//! before, what followed them there. Cheap enough to try for every token, and often right in
//! what a coding agent writes: edits, summaries and calls that repeat what was read.

use std::collections::HashMap;

/// Tokens that must match. In a session of opencode's (15177 tokens of replies), simulated with
/// Qwen4-35B-A3B's pass times on an M4, 6 and 8 did best of 3 to 12.
const MATCH: usize = 8;

#[derive(Default)]
pub(crate) struct Lookup {
    text: Vec<u32>,
    /// Where the text goes on after the latest of each run of `MATCH` tokens.
    after: HashMap<[u32; MATCH], usize>,
    /// How far into `text` those runs end.
    indexed: usize,
}

impl Lookup {
    /// Up to `n` tokens that may follow `tokens` and then `batch`. From one call to the next,
    /// that text only grows.
    pub(crate) fn guess(&mut self, tokens: &[u32], batch: &[u32], n: usize) -> &[u32] {
        self.text.truncate(tokens.len());
        self.text.extend_from_slice(&tokens[self.text.len()..]);
        self.text.extend_from_slice(batch);
        let end = self.text.len();
        // All but the run the text ends in, which would be found in place of an earlier one.
        for at in self.indexed.max(MATCH)..end {
            let run = self.text[at - MATCH..at].try_into().expect("MATCH tokens");
            self.after.insert(run, at);
        }
        self.indexed = end;
        let Some(last) = self.text.last_chunk::<MATCH>() else {
            return &[];
        };
        match self.after.get(last) {
            Some(&at) => &self.text[at..end.min(at + n)],
            None => &[],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guesses_what_followed_the_latest_match() {
        let run: Vec<u32> = (10..18).collect();
        let mut text = run.clone();
        text.extend([1, 2, 3]);
        text.extend(&run);
        text.extend([4, 5, 6]);
        let mut l = Lookup::default();
        assert!(l.guess(&text, &run[..7], 4).is_empty());
        text.extend(&run[..7]);
        assert_eq!(l.guess(&text, &run[7..], 2), [4, 5]);
        text.push(17);
        assert_eq!(l.guess(&text, &[4], 4), [5, 6, 10, 11]);
    }

    #[test]
    fn a_run_that_repeats_itself_is_guessed_to_go_on() {
        let mut l = Lookup::default();
        assert_eq!(l.guess(&[7; 12], &[7], 5), [7]);
    }
}
