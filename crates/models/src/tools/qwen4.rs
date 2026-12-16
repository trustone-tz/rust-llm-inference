//! The grammar of Qwen4's calls, for [`Constraint`](super::Constraint):
//!   ["\n"] <function=NAME> "\n" (<parameter=KEY> "\n" VALUE </parameter> "\n")* </function> ["\n"]
//! NAME is a listed function and KEY one of its parameters not given yet. VALUE is unescaped text
//! of any kind, tags included, so it ends only where `parse_qwen4` ends it: at a `</parameter>`
//! with `<parameter=` or the call's end after it. Until then whatever comes is the value's, and
//! nothing a file being written holds is refused.

use super::{Tool, Trie};
use serde_json::Value;

const OPEN: &[u8] = b"<function=";
const VALUE_END: &[u8] = b"</parameter>";
const PARAM: &[u8] = b"<parameter=";
const CALL_END: &[u8] = b"</function>";

#[derive(Debug)]
pub(super) struct Params {
    /// Each ends in `>`, so none is a prefix of another.
    keys: Trie,
    /// Every key's bit.
    all: u64,
    /// The schema doesn't name every key it takes.
    open: bool,
    /// The call can't go without parameters.
    required: bool,
}

impl Params {
    fn new(tool: &Tool) -> Self {
        let schema = tool
            .raw
            .as_ref()
            .and_then(|r| r.pointer("/function/parameters"));
        let get = |k: &str| schema.and_then(|s| s.get(k));
        let keys: Vec<&String> = get("properties")
            .and_then(Value::as_object)
            .map_or_else(Vec::new, |p| p.keys().collect());
        let others = ["patternProperties", "$ref", "allOf", "anyOf", "oneOf"];
        let open = get("properties").is_none()
            || get("additionalProperties").is_some_and(|a| a != &Value::Bool(false))
            || others.iter().any(|k| get(k).is_some())
            || keys.len() > 64;
        let required = get("required").and_then(Value::as_array).is_some_and(|r| {
            r.iter()
                .any(|r| open || keys.iter().any(|k| r == k.as_str()))
        });
        let words: Vec<String> = keys.iter().map(|k| format!("{k}>")).collect();
        Self {
            keys: Trie::new(&words),
            all: words.iter().take(64).fold(0, |all, _| all << 1 | 1),
            open,
            required,
        }
    }

    fn has_more(&self, used: u64) -> bool {
        self.open || self.all & !used != 0
    }
}

#[derive(Debug)]
pub(super) struct Calls {
    /// Each ends in `>`.
    names: Trie,
    tools: Vec<Params>,
}

/// Part of `<parameter=`, or of `</function>` if `end`.
#[derive(Clone, Copy, Debug, Default, Hash, PartialEq, Eq)]
pub(super) struct Tag {
    end: bool,
    pos: u8,
}

/// The function, and the parameters given so far.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(super) struct At {
    tool: u16,
    used: u64,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(super) enum St {
    /// Just after `<tool_call>`: an optional newline, then `<function=`.
    Start,
    Open(u8),
    Name(u32),
    NameEnd(At),
    /// The first parameter, or the end of a call without any.
    First(At, Tag),
    Key(At, u32),
    /// A key the schema doesn't name; `true` once it has a byte.
    AnyKey(At, bool),
    KeyEnd(At),
    /// In a value, after this much of `</parameter>`.
    Value(At, u8),
    /// After a `</parameter>`, which is the value's unless a tag follows.
    After(At, Tag),
    /// After `</function>`: `</tool_call>`. What precedes it may still be a value's text.
    End(Option<At>),
    /// After the newline that follows a call without parameters.
    EndNl,
}

impl St {
    /// Any text may follow, tags and all.
    pub(super) fn in_value(self) -> bool {
        matches!(self, St::Value(..))
    }

    /// Nothing is refused before the next `<`, so tokens without one need no walk.
    pub(super) fn free_to_tag(self) -> bool {
        match self {
            St::Value(..) | St::End(Some(_)) => true,
            St::After(_, t) => t.end || t.pos == 0,
            _ => false,
        }
    }

    pub(super) fn can_close(self) -> bool {
        matches!(self, St::End(_) | St::EndNl)
    }
}

impl Calls {
    pub(super) fn new(tools: &[Tool]) -> Self {
        let names: Vec<String> = tools.iter().map(|t| format!("{}>", t.name)).collect();
        Self {
            names: Trie::new(&names),
            tools: tools.iter().map(Params::new).collect(),
        }
    }

    /// One byte further into a tag. `None` if `b` isn't in either, or no parameter is left.
    fn tag(&self, at: At, t: Tag, b: u8) -> Option<Tag> {
        let end = t.end || (t.pos == 1 && b == b'/');
        let text = if end { CALL_END } else { PARAM };
        if text[t.pos as usize] != b {
            return None;
        }
        if t.pos == 1 && !end && !self.tools[at.tool as usize].has_more(at.used) {
            return None;
        }
        Some(Tag {
            end,
            pos: t.pos + 1,
        })
    }

    fn key(&self, at: At) -> St {
        if self.tools[at.tool as usize].open {
            St::AnyKey(at, false)
        } else {
            St::Key(at, 0)
        }
    }

    fn value(at: At, pos: u8, b: u8) -> St {
        if VALUE_END[pos as usize] != b {
            return St::Value(at, u8::from(b == b'<'));
        }
        if pos as usize + 1 == VALUE_END.len() {
            St::After(at, Tag::default())
        } else {
            St::Value(at, pos + 1)
        }
    }

    pub(super) fn step(&self, s: St, b: u8) -> Option<St> {
        Some(match s {
            St::Start if b == b'\n' => St::Open(0),
            St::Start => return self.step(St::Open(0), b),
            St::Open(pos) if OPEN[pos as usize] != b => return None,
            St::Open(pos) if pos as usize + 1 == OPEN.len() => St::Name(0),
            St::Open(pos) => St::Open(pos + 1),
            St::Name(node) => {
                let n = self.names.step(node, b)?;
                match self.names.nodes[n as usize].leaf {
                    Some(tool) => St::NameEnd(At { tool, used: 0 }),
                    None => St::Name(n),
                }
            }
            St::NameEnd(at) if b == b'\n' => St::First(at, Tag::default()),
            St::KeyEnd(at) if b == b'\n' => St::Value(at, 0),
            St::NameEnd(_) | St::KeyEnd(_) => return None,
            St::First(at, t) => {
                let t = self.tag(at, t, b)?;
                if t.end && self.tools[at.tool as usize].required {
                    return None;
                }
                match t.end {
                    true if t.pos as usize == CALL_END.len() => St::End(None),
                    false if t.pos as usize == PARAM.len() => self.key(at),
                    _ => St::First(at, t),
                }
            }
            St::Key(at, node) => {
                let keys = &self.tools[at.tool as usize].keys;
                let n = keys.step(node, b)?;
                let node = &keys.nodes[n as usize];
                if node.reach & !at.used == 0 {
                    return None;
                }
                match node.leaf {
                    Some(k) => St::KeyEnd(At {
                        used: at.used | 1 << k,
                        ..at
                    }),
                    None => St::Key(at, n),
                }
            }
            St::AnyKey(at, true) if b == b'>' => St::KeyEnd(at),
            St::AnyKey(_, _) if matches!(b, b'<' | b'>' | ..=b' ') => return None,
            St::AnyKey(at, _) => St::AnyKey(at, true),
            St::Value(at, pos) => Self::value(at, pos, b),
            St::After(at, t) if t.pos == 0 && b.is_ascii_whitespace() => St::After(at, t),
            // With every parameter given, only the end can follow: a tag for another would end
            // the value for the parser too, and leave it a call it can't read.
            St::After(at, t)
                if t == (Tag { end: false, pos: 1 })
                    && b == PARAM[1]
                    && !self.tools[at.tool as usize].has_more(at.used) =>
            {
                return None;
            }
            St::After(at, t) => match self.tag(at, t, b) {
                Some(t) if t.end && t.pos as usize == CALL_END.len() => St::End(Some(at)),
                Some(t) if !t.end && t.pos as usize == PARAM.len() => self.key(at),
                Some(t) => St::After(at, t),
                // `<` and `</` may go on as the value's own `</parameter>`.
                None => Self::value(at, if t.pos <= 2 { t.pos } else { 0 }, b),
            },
            St::End(None) if b == b'\n' => St::EndNl,
            St::End(None) | St::EndNl => return None,
            St::End(s) if b.is_ascii_whitespace() => St::End(s),
            // `</tool_call>` is a token; spelled out it would end the block unnoticed here.
            St::End(Some(_)) if b == b'<' => return None,
            St::End(Some(at)) => St::Value(at, 0),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Constraint, Grammar, TokenTable, ToolFormat, parse_any_tools, parse_call};
    use super::*;
    use serde_json::json;

    fn tools() -> Vec<Tool> {
        let tool = |name: &str, parameters: Value| json!({"type": "function", "function": {"name": name, "parameters": parameters}});
        parse_any_tools(&json!([
            tool("read", json!({"type": "object", "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["path"]})),
            tool("edit", json!({"type": "object", "properties": {"path": {"type": "string"}, "new": {"type": "string"}}, "required": ["path", "new"], "additionalProperties": false})),
            tool("list", json!({"type": "object", "properties": {}})),
            tool("any", json!({"type": "object", "properties": {"a": {}}, "additionalProperties": {}})),
        ]))
        .unwrap()
    }

    /// Bytes 0 to 255, pieces that cross the grammar's parts, then a stop token and the tags.
    const PIECES: [&str; 14] = [
        "<function=",
        "read>",
        "read",
        "edit>\n",
        "<parameter=",
        "path>\n",
        "new",
        ">\n",
        "</parameter>\n",
        "\n</parameter>",
        "</function>",
        "</",
        "evil>\n",
        ">\n</",
    ];

    const STOP: u32 = 256 + PIECES.len() as u32;
    const CALL: u32 = STOP + 1;
    const CLOSE: u32 = STOP + 2;
    const THINK: u32 = STOP + 3;

    fn table() -> TokenTable {
        let mut v: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
        v.extend(PIECES.iter().map(|p| p.as_bytes().to_vec()));
        v.extend([const { Vec::new() }; 4]);
        let mut t = TokenTable::from_bytes(v, Some(CALL), Some(CLOSE));
        for (id, s) in [
            (CALL, "<tool_call>"),
            (CLOSE, "</tool_call>"),
            (THINK, "<think>"),
        ] {
            t.tags.insert(id, s.as_bytes().to_vec());
        }
        t
    }

    /// Writes `body` a token at a time, the longest that fits first, checking that the mask
    /// allows each, then the close: the rest of `body` at the first it doesn't. Tags are tokens
    /// if `tags`.
    fn refused(t: &TokenTable, body: &str, tags: bool) -> Option<String> {
        let g = Grammar::qwen4(&tools());
        let mut c = Constraint::new(&g, t);
        c.advance(CALL);
        let mut rest = body.as_bytes();
        while !rest.is_empty() {
            let (id, len) = (0..=THINK)
                .map(|id| match t.tags.get(&id) {
                    Some(b) if tags => (id, b),
                    _ => (id, &t.bytes[id as usize]),
                })
                .filter(|(_, b)| !b.is_empty() && rest.starts_with(b))
                .map(|(id, b)| (id, b.len()))
                .max_by_key(|&(_, len)| len)
                .unwrap();
            let mut logits = vec![0.0; THINK as usize + 1];
            c.mask(&mut logits);
            if !logits[id as usize].is_finite() {
                return Some(String::from_utf8_lossy(rest).into_owned());
            }
            assert!(
                !logits[STOP as usize].is_finite(),
                "may stop before {rest:?}"
            );
            c.advance(id);
            assert!(c.in_call(), "lost track before {rest:?}");
            rest = &rest[len..];
        }
        let mut logits = vec![0.0; THINK as usize + 1];
        c.mask(&mut logits);
        c.advance(CLOSE);
        // Inside a value the tag is text, and the call goes on.
        (!logits[CLOSE as usize].is_finite() || c.in_call()).then(String::new)
    }

    #[test]
    fn calls_as_the_template_writes_them_pass() {
        let t = table();
        for body in [
            "\n<function=read>\n<parameter=path>\na.py\n</parameter>\n</function>\n",
            "<function=read>\n<parameter=limit>\n20\n</parameter>\n<parameter=path>\na.py\n</parameter>\n</function>",
            "\n<function=list>\n</function>\n",
            "\n<function=any>\n<parameter=other-key>\n1\n</parameter>\n</function>\n",
            "\n<function=any>\n</function>\n",
            "\n<function=read>\n<parameter=path>\n\n</parameter>\n</function>\n",
        ] {
            assert_eq!(refused(&t, body, true), None, "{body}");
            assert!(parse_call(body, ToolFormat::Qwen4, &tools()).is_some());
        }
    }

    #[test]
    fn malformed_calls_are_refused_where_they_go_wrong() {
        let t = table();
        for (body, at) in [
            ("read>\n<path>\na.py\n</path>\n</read>", "read>\n<path>"),
            ("\n<function=evil>\n", "evil>"),
            ("\n<function=read>\n<parameter=new>\n", "new"),
            ("\n<function=read>\n</function>\n", "</"),
            ("\n<function=list>\n<parameter=path>\n", "<parameter="),
            (
                "\n<function=read>\n<parameter=path>\na\n</parameter>\n<parameter=path>\n",
                "path>",
            ),
            (
                "\n<function=read>\n<parameter=path>\na\n</parameter>\n</tool_call>",
                "</tool_call>",
            ),
            ("\n<function=read>\n<parameter=path>\na\n", ""),
        ] {
            let rest = refused(&t, body, true).unwrap_or_else(|| panic!("{body} passed"));
            assert!(rest.starts_with(at), "{body}: refused at {rest:?}");
            assert!(!at.is_empty() || rest.is_empty());
        }
    }

    #[test]
    fn a_value_holds_any_text_tags_included() {
        let t = table();
        for value in [
            "if a < b && c > d { \"x\\n\" }",
            "<tool_call>\n<function=read>\n</tool_call> <think>",
            "a\n</parameter>\nb",
            "</parameter></parameter> <b>",
            "</parameter>\n</para</parameter",
            "</parameter>\n</function>\nmore",
            "habari \u{1f600} \u{fffd}",
        ] {
            let body = format!(
                "\n<function=edit>\n<parameter=new>\n{value}\n</parameter>\n<parameter=path>\na\n</parameter>\n</function>\n"
            );
            for tags in [true, false] {
                assert_eq!(refused(&t, &body, tags), None, "{value}");
            }
            let call = parse_call(&body, ToolFormat::Qwen4, &tools()).unwrap();
            let args: Value = serde_json::from_str(&call.arguments).unwrap();
            assert_eq!(args, json!({"new": value, "path": "a"}));
        }
    }

    #[test]
    fn tokens_without_a_tag_are_never_refused_where_they_are_not_walked() {
        let (t, calls) = (table(), Calls::new(&tools()));
        for tool in 0..4 {
            for used in 0..4 {
                let at = At { tool, used };
                let mut states: Vec<St> = (0..12).map(|p| St::Value(at, p)).collect();
                states.push(St::End(Some(at)));
                states.push(St::After(at, Tag::default()));
                states.extend((2..11).map(|pos| St::After(at, Tag { end: true, pos })));
                for s in states {
                    assert!(s.free_to_tag());
                    for b in t.bytes.iter().filter(|b| !b.contains(&b'<')) {
                        let end = b.iter().try_fold(s, |s, &b| calls.step(s, b));
                        assert!(end.is_some(), "{s:?} refuses {b:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn random_choices_only_produce_calls_that_parse() {
        let (t, tools) = (table(), tools());
        let g = Grammar::qwen4(&tools);
        let mut closed = 0;
        for seed in 1..=600u64 {
            let mut r = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let mut c = Constraint::new(&g, &t);
            c.advance(CALL);
            let mut out = Vec::new();
            for _ in 0..400 {
                let mut logits = vec![0.0f32; THINK as usize + 1];
                c.mask(&mut logits);
                let mut best = (f32::NEG_INFINITY, 0);
                for (id, l) in logits.iter().enumerate() {
                    r ^= r << 13;
                    r ^= r >> 7;
                    r ^= r << 17;
                    // The pieces and the close token often enough that calls end.
                    let bias = if id >= 256 { 0.98 } else { 0.0 };
                    let score = l + bias + (r % 1000) as f32 / 1000.0;
                    if score > best.0 {
                        best = (score, id as u32);
                    }
                }
                let id = best.1;
                assert!(
                    best.0.is_finite(),
                    "dead end: {}",
                    String::from_utf8_lossy(&out)
                );
                c.advance(id);
                if !c.in_call() {
                    assert_eq!(id, CLOSE);
                    closed += 1;
                    let text = String::from_utf8_lossy(&out);
                    let call = parse_call(&text, ToolFormat::Qwen4, &tools)
                        .unwrap_or_else(|| panic!("{text}"));
                    let args: Value = serde_json::from_str(&call.arguments).unwrap();
                    let tool = tools.iter().find(|t| t.name == call.name).unwrap();
                    let p = Params::new(tool);
                    let known = &tool.raw.as_ref().unwrap()["function"]["parameters"]["properties"];
                    for k in args.as_object().unwrap().keys() {
                        assert!(p.open || known.get(k).is_some(), "{text}");
                    }
                    break;
                }
                out.extend(t.bytes_of(id));
            }
        }
        assert!(closed > 100, "only {closed} calls closed");
    }
}
