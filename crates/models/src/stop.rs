//! Finds stop strings in generated text as it arrives, holding back only what could still turn
//! into a match, so text ahead of a stop string is never delayed by more than that. Also tells a
//! reply that goes round in a loop.

use std::borrow::Cow;

pub(crate) struct StopMatcher<'a> {
    stops: &'a [String],
    held: String,
}

impl<'a> StopMatcher<'a> {
    pub(crate) fn new(stops: &'a [String]) -> Self {
        Self {
            stops,
            held: String::new(),
        }
    }

    /// Adds `text`. Returns what can be emitted now, and whether a stop string was completed, in
    /// which case nothing after the match is ever emitted. When two stop strings complete in the
    /// same text, the earlier one wins.
    pub(crate) fn push<'t>(&mut self, text: &'t str) -> (Cow<'t, str>, bool) {
        if self.stops.is_empty() {
            return (Cow::Borrowed(text), false);
        }
        self.held.push_str(text);
        let hit = self
            .stops
            .iter()
            .filter_map(|s| self.held.find(s.as_str()))
            .min();
        if let Some(pos) = hit {
            self.held.truncate(pos);
            return (Cow::Owned(std::mem::take(&mut self.held)), true);
        }
        let keep = self.partial_match_start();
        let rest = self.held.split_off(keep);
        (Cow::Owned(std::mem::replace(&mut self.held, rest)), false)
    }

    /// Text still held when generation ended without completing a match.
    pub(crate) fn finish(&mut self) -> String {
        std::mem::take(&mut self.held)
    }

    /// Where the longest tail of `held` that begins some stop string starts.
    fn partial_match_start(&self) -> usize {
        self.held
            .char_indices()
            .map(|(i, _)| i)
            .find(|&i| {
                let tail = &self.held[i..];
                self.stops.iter().any(|s| s.starts_with(tail))
            })
            .unwrap_or(self.held.len())
    }
}

/// The longest piece, in tokens, whose repetition counts as a loop: a verse or a few lines.
const LOOP_PIECE: usize = 64;
/// How long a loop has to be, and how often its piece has to stand there. Below that a reply may well
/// mean it: "say it five times", the rows of a small table.
const LOOP_TOKENS: usize = 96;
const LOOP_TIMES: usize = 4;

/// Whether `reply` ends in one piece repeated over and over, token for token.
pub(crate) fn loops(reply: &[u32]) -> bool {
    (1..=LOOP_PIECE.min(reply.len())).any(|piece| {
        let need = LOOP_TOKENS.max(LOOP_TIMES * piece);
        reply.len() >= need && {
            let tail = &reply[reply.len() - need..];
            tail[piece..] == tail[..need - piece]
        }
    })
}

/// The same for a piece whose numbers change, in bytes with every number as one digit. Stricter, since
/// tables and numbered lists look like that too: a times table has 10 to 20 lines.
const COUNT_PIECE: usize = 256;
const COUNT_BYTES: usize = 512;
const COUNT_TIMES: usize = 24;

/// Whether `reply` ends in one piece repeated over and over with only its numbers changing ("lines 1-1",
/// "lines 2-1", ...). Never for a piece without a letter: data may be long lists of numbers.
pub(crate) fn counts_on(reply: &str) -> bool {
    let most = COUNT_BYTES.max(COUNT_TIMES * COUNT_PIECE);
    // Backwards, so that only the reply's end is read, each time a token comes.
    let mut tail = Vec::with_capacity(most);
    for b in reply.bytes().rev() {
        let digit = b.is_ascii_digit();
        if digit && tail.last() == Some(&b'0') {
            continue;
        }
        tail.push(if digit { b'0' } else { b });
        if tail.len() == most {
            break;
        }
    }
    (1..=COUNT_PIECE).any(|piece| {
        let need = COUNT_BYTES.max(COUNT_TIMES * piece);
        tail.len() >= need
            && tail[piece..need] == tail[..need - piece]
            && tail[..piece]
                .iter()
                .any(|b| b.is_ascii_alphabetic() || !b.is_ascii())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Tokens of a reply that begins like any other.
    fn after_text(rest: impl IntoIterator<Item = u32>) -> Vec<u32> {
        (1000..1050).chain(rest).collect()
    }

    fn repeated(piece: std::ops::Range<u32>, times: usize) -> Vec<u32> {
        after_text(std::iter::repeat_n(piece, times).flatten())
    }

    #[test]
    fn loops_finds_a_repeated_line_and_a_repeated_verse() {
        assert!(loops(&repeated(0..12, 8)));
        assert!(loops(&repeated(0..60, 4)));
        // Cut anywhere in the piece.
        assert!(loops(&repeated(0..12, 9)[..50 + 101]));
    }

    #[test]
    fn loops_lets_a_few_repetitions_and_changing_lines_be() {
        assert!(!loops(&[]));
        assert!(!loops(&repeated(0..12, 7)));
        assert!(!loops(&repeated(0..60, 3)));
        // "line 1", "line 2", ...: the same but for one token.
        assert!(!loops(&after_text((0..40).flat_map(|n| [
            1,
            2,
            3,
            100 + n,
            4
        ]))));
    }

    fn lines(n: usize, line: impl Fn(usize) -> String) -> String {
        "The file has these lines:".to_owned() + &(1..=n).map(line).collect::<String>()
    }

    #[test]
    fn counts_on_finds_a_line_repeated_with_other_numbers() {
        // Novaki after reading a file of one line, until the token limit.
        let reply = |n| {
            lines(n, |i| {
                format!("\n{i}. Read file shopping, lines {}-1", i / 2)
            })
        };
        assert!(counts_on(&reply(30)));
        // Cut anywhere in the line, a number included.
        let text = reply(130);
        assert!((text.len() - 40..=text.len()).all(|end| counts_on(&text[..end])));
        assert!(counts_on(&lines(30, |i| format!(
            "\nMstari wa {i}: habari—njema"
        ))));
    }

    #[test]
    fn counts_on_lets_tables_and_lists_be() {
        assert!(!counts_on(""));
        assert!(!counts_on(&lines(20, |i| format!(
            "\n7 multiplied by {i} equals {}",
            7 * i
        ))));
        assert!(!counts_on(&lines(50, |i| format!("\nItem {i}"))));
        // Numbers alone, however many.
        assert!(!counts_on(&lines(400, |i| format!("{i}, "))));
        assert!(!counts_on(&lines(400, |i| format!("\n{i};{}.5", i * 3))));
        // The words change.
        let words = ["rice", "sugar", "tea", "salt", "milk", "oil", "flour"];
        assert!(!counts_on(&lines(100, |i| {
            format!("\n{i}. Buy {} and {}", words[i % 7], words[i * i % 5])
        })));
    }

    /// Pushes `chunks`, returning the emitted text after each and whether a match was completed.
    fn run(stops: &[&str], chunks: &[&str]) -> (Vec<String>, bool) {
        let stops: Vec<String> = stops.iter().map(|s| s.to_string()).collect();
        let mut m = StopMatcher::new(&stops);
        let mut out = Vec::new();
        for c in chunks {
            let (ready, hit) = m.push(c);
            out.push(ready.into_owned());
            if hit {
                return (out, true);
            }
        }
        out.push(m.finish());
        (out, false)
    }

    #[test]
    fn without_stops_text_passes_through_unchanged_and_unbuffered() {
        let (out, hit) = run(&[], &["ab", "cd"]);
        assert_eq!(
            (out, hit),
            (vec!["ab".into(), "cd".into(), "".into()], false)
        );
    }

    #[test]
    fn match_inside_one_chunk_cuts_the_text() {
        let (out, hit) = run(&["STOP"], &["abSTOPcd"]);
        assert_eq!((out, hit), (vec!["ab".to_owned()], true));
    }

    #[test]
    fn match_split_across_chunks_is_held_back_then_dropped() {
        let (out, hit) = run(&["STOP"], &["abST", "O", "Pcd"]);
        assert_eq!(
            (out, hit),
            (vec!["ab".to_owned(), "".into(), "".into()], true)
        );
    }

    #[test]
    fn partial_match_that_fails_is_released() {
        let (out, hit) = run(&["STOP"], &["abST", "x"]);
        assert_eq!(out, ["ab", "STx", ""]);
        assert!(!hit);
    }

    #[test]
    fn partial_match_is_released_when_generation_ends() {
        let (out, hit) = run(&["STOP"], &["abST"]);
        assert_eq!(out, ["ab", "ST"]);
        assert!(!hit);
    }

    #[test]
    fn text_that_cannot_start_a_stop_is_not_delayed() {
        let (out, _) = run(&["STOP"], &["hello ", "world"]);
        assert_eq!(out, ["hello ", "world", ""]);
    }

    #[test]
    fn failed_partial_match_can_begin_another() {
        // "aab": the first "a" fails, but the second can still begin the match.
        let (out, hit) = run(&["ab"], &["a", "a", "b"]);
        assert_eq!(out, ["", "a", ""]);
        assert!(hit);
    }

    #[test]
    fn earliest_of_several_matches_wins() {
        let (out, hit) = run(&["cd", "ab"], &["xabycdz"]);
        assert_eq!((out, hit), (vec!["x".to_owned()], true));
    }

    #[test]
    fn overlapping_stops_end_at_the_first_one_completed() {
        // "bc" completes while "abcd" still needs a "d": the reply can't wait on it.
        let (out, hit) = run(&["abcd", "bc"], &["ab", "c"]);
        assert_eq!(out, ["", "a"]);
        assert!(hit);
    }

    #[test]
    fn match_at_the_very_start_emits_nothing() {
        let (out, hit) = run(&["ab"], &["abc"]);
        assert_eq!((out, hit), (vec![String::new()], true));
    }

    #[test]
    fn multi_byte_text_splits_only_on_character_boundaries() {
        let (out, hit) = run(&["日本語"], &["é日", "本", "語ü"]);
        assert_eq!(out, ["é", "", ""]);
        assert!(hit);
        let (out, hit) = run(&["日本語"], &["é日本", "x"]);
        assert_eq!(out, ["é", "日本x", ""]);
        assert!(!hit);
    }
}
