//! Puts each numbered-list item on its own line when the model ran them together on one line
//! ("1. a 2. b 3. c"), as a streaming text filter: it holds back only a trailing piece that could
//! still grow into a marker, so text ahead of a marker is never delayed by more than that. A marker
//! is one to three digits, a dot, then a space; four or more digits (a year, an id) is not one.
//! Bullets already arrive line-broken, so only numbered markers are touched, and only the second and
//! later ones, which leaves a lone "... at 3. Later" in prose alone.

pub(crate) struct ListFormatter {
    held: String,
    /// A numbered marker has already been emitted, so the next inline one begins a new line.
    seen_marker: bool,
    /// The last character handed out, to tell a line start at a chunk boundary.
    prev: Option<char>,
}

impl ListFormatter {
    pub(crate) fn new() -> Self {
        Self {
            held: String::new(),
            seen_marker: false,
            prev: None,
        }
    }

    /// Adds `text` and returns what can be emitted now, with newlines inserted before inline
    /// numbered markers. Holds back only a trailing piece that could still become a marker.
    pub(crate) fn push(&mut self, text: &str) -> String {
        self.held.push_str(text);
        let keep = incomplete_suffix(&self.held);
        let safe = self.held.len() - keep;
        let rest = self.held.split_off(safe);
        let region = std::mem::replace(&mut self.held, rest);
        let out = self.rewrite(&region);
        if let Some(c) = region.chars().last() {
            self.prev = Some(c);
        }
        out
    }

    /// Whatever is held when generation ends can no longer complete a marker; emit it as-is.
    pub(crate) fn finish(&mut self) -> String {
        std::mem::take(&mut self.held)
    }

    fn rewrite(&mut self, region: &str) -> String {
        let b = region.as_bytes();
        let mut out = String::with_capacity(region.len() + 4);
        let mut i = 0;
        while i < b.len() {
            // A marker never starts in the middle of a longer number (a year, an id): the char
            // before it must not be a digit.
            let prev = if i > 0 {
                Some(b[i - 1] as char)
            } else {
                self.prev
            };
            let after_digit = matches!(prev, Some(c) if c.is_ascii_digit());
            if let Some(end) = marker_at(b, i).filter(|_| !after_digit) {
                let at_line_start = matches!(out.chars().last().or(self.prev), None | Some('\n'));
                if self.seen_marker && !at_line_start {
                    if matches!(out.chars().last(), Some(' ') | Some('\t')) {
                        out.pop();
                    }
                    out.push('\n');
                }
                self.seen_marker = true;
                out.push_str(&region[i..end]);
                i = end;
            } else {
                let n = utf8_len(b[i]);
                out.push_str(&region[i..i + n]);
                i += n;
            }
        }
        out
    }
}

/// Length of the trailing piece of `s` that must be held back so the next chunk can still place a
/// marker correctly: a partial `\d{1,3}\.?` that could complete into a `\d{1,3}\. ` marker, plus any
/// whitespace in front of it — held so the space before a marker that completes next chunk can be
/// turned into the line break. Anything else holds back nothing.
fn incomplete_suffix(s: &str) -> usize {
    let b = s.as_bytes();
    // Start of a trailing partial marker `\d{1,3}\.?`, if the tail is one.
    let mut m = b.len();
    {
        let mut i = b.len();
        if i > 0 && b[i - 1] == b'.' {
            i -= 1;
        }
        let mut digits = 0;
        while i > 0 && b[i - 1].is_ascii_digit() {
            i -= 1;
            digits += 1;
        }
        // One to three digits, and not the tail of a longer number (4+ digits, a year or id).
        let longer = i > 0 && b[i - 1].is_ascii_digit();
        if (1..=3).contains(&digits) && !longer {
            m = i;
        }
    }
    // Extend back over whitespace before the (possibly empty) partial marker.
    let mut i = m;
    while i > 0 && (b[i - 1] == b' ' || b[i - 1] == b'\t') {
        i -= 1;
    }
    s.len() - i
}

/// If `b[i..]` begins with a `\d{1,3}\. ` marker, the index just past its trailing space.
fn marker_at(b: &[u8], i: usize) -> Option<usize> {
    let mut j = i;
    let mut d = 0;
    while j < b.len() && b[j].is_ascii_digit() && d < 3 {
        j += 1;
        d += 1;
    }
    if d == 0 {
        return None;
    }
    if j < b.len() && b[j].is_ascii_digit() {
        return None; // four or more digits: not a marker
    }
    if b.get(j) != Some(&b'.') {
        return None;
    }
    j += 1;
    if b.get(j) != Some(&b' ') {
        return None;
    }
    Some(j + 1)
}

fn utf8_len(b: u8) -> usize {
    if b < 0x80 {
        1
    } else if b >> 5 == 0b110 {
        2
    } else if b >> 4 == 0b1110 {
        3
    } else if b >> 3 == 0b11110 {
        4
    } else {
        1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Feeds `chunks` one at a time, the way the engine streams tokens, and returns the whole
    /// emitted text (push results plus the final finish).
    fn run(chunks: &[&str]) -> String {
        let mut f = ListFormatter::new();
        let mut out = String::new();
        for c in chunks {
            out.push_str(&f.push(c));
        }
        out.push_str(&f.finish());
        out
    }

    #[test]
    fn inline_numbered_list_gets_line_broken() {
        assert_eq!(
            run(&["1. Boil water. 2. Add tea. 3. Steep."]),
            "1. Boil water.\n2. Add tea.\n3. Steep."
        );
    }

    #[test]
    fn already_line_broken_is_unchanged() {
        let s = "1. Boil water.\n2. Add tea.\n3. Steep.";
        assert_eq!(run(&[s]), s);
    }

    #[test]
    fn first_marker_after_intro_stays_then_others_break() {
        assert_eq!(
            run(&["Steps: 1. Boil 2. Add 3. Steep"]),
            "Steps: 1. Boil\n2. Add\n3. Steep"
        );
    }

    #[test]
    fn lone_number_in_prose_is_left_alone() {
        let s = "I left at 3. Later I went to bed.";
        assert_eq!(run(&[s]), s);
    }

    #[test]
    fn year_is_not_a_marker() {
        // Two sentences, second opens with a year: four digits, never a list marker.
        let s = "It began in 1990. 2024. was a turning point.";
        assert_eq!(run(&[s]), s);
    }

    #[test]
    fn marker_split_across_chunks() {
        assert_eq!(
            run(&["1. one ", "2", ". two ", "3. three"]),
            "1. one\n2. two\n3. three"
        );
    }

    #[test]
    fn digits_then_marker_across_chunks_keeps_content() {
        // Underlying text is "1. have 5 2. next" — the content "5" must survive, break before "2. ".
        assert_eq!(run(&["1. have 5", " 2. next"]), "1. have 5\n2. next");
    }

    #[test]
    fn bullets_are_untouched() {
        let s = "- red\n- blue\n- yellow";
        assert_eq!(run(&[s]), s);
    }

    #[test]
    fn two_digit_items_break() {
        assert_eq!(
            run(&["9. nine 10. ten 11. eleven"]),
            "9. nine\n10. ten\n11. eleven"
        );
    }

    #[test]
    fn utf8_content_is_preserved() {
        assert_eq!(
            run(&["1. chai ☕ moto 2. maji"]),
            "1. chai ☕ moto\n2. maji"
        );
    }
}
