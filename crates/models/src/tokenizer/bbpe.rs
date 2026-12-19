//! minimal-llm's byte-level BPE (`minigpt-data/src/bbpe.rs`), the tokenizer of its Qwen4-mini
//! models (`minigpt-hybrid`), whose GGUF holds the tokenizer file's text. Pieces are raw bytes,
//! the 256 single bytes among them; a merge's rank is its id, and the adjacent pair whose union
//! has the lowest rank merges first, the leftmost on a tie. Special tokens follow the pieces and
//! never come from text. Text is pre-split as Llama 3 does with single digits, or `word-punct`:
//! a word also takes the closing punctuation right after it.

use std::cmp::Reverse;
use std::collections::HashMap;

use rli_gguf::{Error, Result};

pub(super) struct Bbpe {
    pub pieces: Vec<Vec<u8>>,
    pub specials: Vec<String>,
    word_punct: bool,
    rank: HashMap<Vec<u8>, u32>,
}

/// Reads the tokenizer file: `bbpe 1 <vocab> <specials> [llama3 | word-punct]`, a line of hex
/// per piece, then a line per special token's name.
pub(super) fn parse(text: &str) -> Result<Bbpe> {
    let bad = |m: String| Error::Format(format!("bbpe tokenizer: {m}"));
    let mut lines = text.lines();
    let fields: Vec<&str> = lines.next().unwrap_or("").split(' ').collect();
    let (vocab, n_special, split) = match fields.as_slice() {
        ["bbpe", "1", v, s, rest @ ..] if rest.len() <= 1 => {
            let num = |x: &str| {
                x.parse::<usize>()
                    .map_err(|_| bad(format!("bad header {fields:?}")))
            };
            (num(v)?, num(s)?, rest.first().copied().unwrap_or("llama3"))
        }
        _ => return Err(bad("not a `bbpe 1` file".into())),
    };
    let word_punct = match split {
        "llama3" => false,
        "word-punct" => true,
        other => return Err(bad(format!("unknown split {other:?}"))),
    };
    let n_pieces = vocab
        .checked_sub(n_special)
        .filter(|_| vocab <= u32::MAX as usize)
        .ok_or_else(|| bad(format!("{n_special} specials in a vocabulary of {vocab}")))?;
    let mut pieces = Vec::with_capacity(n_pieces.min(1 << 20));
    for _ in 0..n_pieces {
        let l = lines.next().ok_or_else(|| bad("truncated".into()))?;
        let p: Option<Vec<u8>> = (0..l.len())
            .step_by(2)
            .map(|i| l.get(i..i + 2).and_then(|h| u8::from_str_radix(h, 16).ok()))
            .collect();
        pieces.push(
            p.filter(|p| !p.is_empty())
                .ok_or_else(|| bad(format!("bad piece {l:?}")))?,
        );
    }
    let specials: Vec<String> = lines.map(str::to_string).collect();
    if specials.len() != n_special {
        return Err(bad(format!(
            "{} specials, the header says {n_special}",
            specials.len()
        )));
    }
    // A later duplicate takes the piece's rank, as in bbpe.rs.
    let rank: HashMap<Vec<u8>, u32> = pieces
        .iter()
        .enumerate()
        .map(|(i, p)| (p.clone(), i as u32))
        .collect();
    if let Some(b) = (0..=255u8).find(|b| !rank.contains_key(&[*b][..])) {
        return Err(bad(format!("byte {b:#04x} is not a piece")));
    }
    Ok(Bbpe {
        pieces,
        specials,
        word_punct,
        rank,
    })
}

impl Bbpe {
    pub fn encode(&self, text: &str, out: &mut Vec<u32>) {
        for chunk in pre_split(text, self.word_punct) {
            let chunk = chunk.as_bytes();
            let starts: Vec<usize> = (0..chunk.len()).collect();
            for span in super::merge_spans(&starts, chunk.len(), |r| {
                self.rank.get(&chunk[r]).map(|&id| Reverse(id))
            }) {
                out.push(self.rank[&chunk[span]]);
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Class {
    Letter,
    Number,
    Space,
    Newline,
    Other,
}

/// Rust's Alphabetic / Numeric / White_Space, as bbpe.rs uses for `\p{L}` / `\p{N}` / `\s`.
fn class(c: char) -> Class {
    if c == '\r' || c == '\n' {
        Class::Newline
    } else if c.is_whitespace() {
        Class::Space
    } else if c.is_alphabetic() {
        Class::Letter
    } else if c.is_numeric() {
        Class::Number
    } else {
        Class::Other
    }
}

/// bbpe.rs's `pre_split`: the Llama 3 pattern with `\p{N}{1}` for `\p{N}{1,3}`,
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`,
/// and with `word_punct` a run of letters also takes the `.,;:!?)"` after it.
pub(super) fn pre_split(text: &str, word_punct: bool) -> Vec<&str> {
    let cs: Vec<(usize, char)> = text.char_indices().collect();
    let at = |k: usize| cs.get(k).map_or(text.len(), |c| c.0);
    let class_at = |k: usize| cs.get(k).map(|c| class(c.1));
    let is = |k: usize, c: Class| class_at(k) == Some(c);
    let space = |k: usize| matches!(class_at(k), Some(Class::Space | Class::Newline));
    let lower = |k: usize| cs.get(k).map(|c| c.1.to_ascii_lowercase());
    let letters_from = |mut j: usize| {
        while is(j, Class::Letter) {
            j += 1;
        }
        if word_punct {
            while cs.get(j).is_some_and(|c| ".,;:!?)\"".contains(c.1)) {
                j += 1;
            }
        }
        j
    };
    let mut out = Vec::new();
    let mut k = 0;
    while k < cs.len() {
        let contraction = match (lower(k + 1), lower(k + 2)) {
            _ if cs[k].1 != '\'' => None,
            (Some('s' | 't' | 'm' | 'd'), _) => Some(2),
            (Some('r'), Some('e')) | (Some('v'), Some('e')) | (Some('l'), Some('l')) => Some(3),
            _ => None,
        };
        let end = if let Some(n) = contraction {
            k + n
        } else if is(k, Class::Letter) {
            letters_from(k)
        } else if matches!(class_at(k), Some(Class::Space | Class::Other))
            && is(k + 1, Class::Letter)
        {
            letters_from(k + 1)
        } else if is(k, Class::Number) {
            k + 1
        } else if is(k, Class::Other) || (cs[k].1 == ' ' && is(k + 1, Class::Other)) {
            let mut j = if is(k, Class::Other) { k } else { k + 1 };
            while is(j, Class::Other) {
                j += 1;
            }
            while is(j, Class::Newline) {
                j += 1;
            }
            j
        } else {
            // Whitespace: through the last newline of the run; else all but the last
            // character before a non-space (that one leads the next chunk); else the run.
            let mut j = k;
            let mut last_nl = None;
            while space(j) {
                if is(j, Class::Newline) {
                    last_nl = Some(j);
                }
                j += 1;
            }
            match last_nl {
                Some(n) => n + 1,
                None if j < cs.len() && j - k > 1 => j - 1,
                None => j,
            }
        };
        out.push(&text[at(k)..at(end)]);
        k = end;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// bbpe.rs's own pre-split cases.
    #[test]
    fn pre_split_follows_llama3_with_single_digits() {
        let s = |t| pre_split(t, false);
        assert_eq!(s("Hello world"), ["Hello", " world"]);
        assert_eq!(
            s("I'm here, they'LL go"),
            ["I", "'m", " here", ",", " they", "'LL", " go"]
        );
        assert_eq!(s("in 2024!"), ["in", " ", "2", "0", "2", "4", "!"]);
        assert_eq!(s("x = (a+b)\n"), ["x", " =", " (", "a", "+b", ")\n"]);
        assert_eq!(
            s("def f():\n    return 1\n\n"),
            ["def", " f", "():\n", "   ", " return", " ", "1", "\n\n"]
        );
        assert_eq!(s("\tindented"), ["\tindented"]);
        assert_eq!(s("end   "), ["end", "   "]);
        assert_eq!(s("a \n b"), ["a", " \n", " b"]);
        assert_eq!(s("naïve café"), ["naïve", " café"]);
    }

    #[test]
    fn word_punct_keeps_closing_punctuation_on_words_only() {
        assert_eq!(
            pre_split("It ended. Yes, (really)! don't 3.5 x;\n", true),
            [
                "It", " ended.", " Yes,", " (", "really)!", " don", "'t", " ", "3", ".", "5",
                " x;", "\n"
            ]
        );
    }

    #[test]
    fn pre_split_covers_the_text() {
        let t = "ok \u{1F600} bad utf8.\r\n\r\n  x, (y)! 'Re ٣٤ 𝟗";
        for wp in [false, true] {
            assert_eq!(pre_split(t, wp).concat(), t);
        }
    }

    fn tiny() -> Bbpe {
        let mut f = String::from("bbpe 1 265 3 word-punct\n");
        for b in 0..=255u8 {
            f += &format!("{b:02x}\n");
        }
        // "th", "he", "the", "e.", " t", " the"
        for p in ["7468", "6865", "746865", "652e", "2074", "20746865"] {
            f += p;
            f.push('\n');
        }
        f += "<|endoftext|>\n<|user|>\n<|end_of_turn|>\n";
        parse(&f).unwrap()
    }

    #[test]
    fn merges_by_lowest_rank_then_leftmost() {
        let t = tiny();
        let mut ids = Vec::new();
        // "the." is one chunk: "th" (256) before "he" (257), then "the" (258); "e." never forms.
        t.encode("the. the", &mut ids);
        assert_eq!(ids, [258, b'.' as u32, 261]);
        ids.clear();
        t.encode("hhe", &mut ids);
        assert_eq!(ids, [b'h' as u32, 257]);
    }

    #[test]
    fn rejects_a_vocabulary_missing_a_byte() {
        let f = "bbpe 1 3 1\n00\n01\n<|endoftext|>\n";
        assert!(parse(f).is_err());
        assert!(parse("bbpe 2 1 0\n").is_err());
        assert!(parse("bbpe 1 300 1 bogus\n").is_err());
    }
}
