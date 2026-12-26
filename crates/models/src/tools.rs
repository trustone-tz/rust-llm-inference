//! OpenAI-style function tools for templates in the Hermes format Qwen2.5 and Qwen3 were trained
//! on: definitions go into the system turn inside `<tools></tools>`, and the model answers with
//! `<tool_call>{"name": ..., "arguments": {...}}</tool_call>` blocks. Spark's templates do the
//! same with their own call syntax ([`ToolFormat::Spark`]), which has no grammar yet, and so do
//! Qwen4's ([`ToolFormat::Qwen4`]), whose grammar is in `tools/qwen4.rs`.
//!
//! For the first two only a subset of JSON Schema is accepted: an object whose properties are each a
//! string (optionally limited to an enum), a number, an integer or a boolean, required or not.
//! Anything else is an error rather than ignored, so a client never believes a constraint holds that the server
//! doesn't know about. A function that isn't `strict` may also state bounds and the like ([`HINTS`]),
//! which the model reads but isn't held to. Qwen4 takes any schema ([`parse_any_tools`]), as coding agents need: the
//! model is held to the functions and parameters it names, and it says which type a value is read
//! as, but values are free text.

use crate::tokenizer::Tokenizer;
use serde::Serialize;
use serde_json::{Map, Value};
use std::collections::HashMap;
use std::io::{self, Write};

mod qwen4;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tool {
    pub name: String,
    pub description: Option<String>,
    pub strict: Option<bool>,
    /// Those of the schema's `required` list, in its order, then the optional ones.
    pub params: Vec<Param>,
    /// The definition as the client sent it, from [`parse_any_tools`]; `params` is empty then.
    pub raw: Option<Value>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Param {
    pub name: String,
    pub kind: Kind,
    /// `Some` when the value must be one of these strings.
    pub values: Option<Vec<String>>,
    pub required: bool,
    /// The description and [`HINTS`], for the model to read.
    pub notes: Map<String, Value>,
}

/// What a property of a function that isn't `strict` may say about its values though nothing checks
/// it, as with OpenAI's API. Coding agents' tools do.
const HINTS: [&str; 9] = [
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "minLength",
    "maxLength",
    "pattern",
    "format",
    "default",
];

/// A parameter's JSON Schema type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    String,
    Number,
    Integer,
    Boolean,
}

impl Kind {
    fn name(self) -> &'static str {
        match self {
            Kind::String => "string",
            Kind::Number => "number",
            Kind::Integer => "integer",
            Kind::Boolean => "boolean",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolCall {
    pub name: String,
    /// The arguments object as compact JSON, as OpenAI's `function.arguments` carries it.
    pub arguments: String,
}

/// How a template's model writes a call inside a `<tool_call>` block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ToolFormat {
    /// `{"name": ..., "arguments": {...}}` (Qwen2.5, Qwen3).
    Hermes,
    /// `name<arg_key>k</arg_key><arg_value>v</arg_value>...` (Spark X2.5/X2.6).
    Spark,
    /// `<function=name>\n<parameter=k>\nv\n</parameter>\n...</function>` (Qwen4).
    Qwen4,
}

/// Properties per function: constrained decoding tracks the keys written in a 64-bit mask.
pub const MAX_PARAMS: usize = 64;

/// Opens a tool call in the model's output.
pub const CALL_OPEN: &str = "<tool_call>";
/// Closes a tool call.
pub const CALL_CLOSE: &str = "</tool_call>";

fn object<'a>(v: &'a Value, what: &str) -> Result<&'a Map<String, Value>, String> {
    v.as_object().ok_or(format!("{what} must be an object"))
}

/// Rejects keys of `m` outside `allowed`.
fn only_keys(m: &Map<String, Value>, allowed: &[&str], what: &str) -> Result<(), String> {
    match m.keys().find(|k| !allowed.contains(&k.as_str())) {
        Some(k) => Err(format!(
            "{what}: unsupported key {k:?} (supported: {})",
            allowed.join(", ")
        )),
        None => Ok(()),
    }
}

fn string_field(m: &Map<String, Value>, k: &str, what: &str) -> Result<Option<String>, String> {
    match m.get(k) {
        None => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.clone())),
        Some(_) => Err(format!("{what}.{k} must be a string")),
    }
}

/// OpenAI's rule for function names. It also keeps them out of the way of the JSON they are
/// written into and of special tokens.
fn valid_name(s: &str) -> bool {
    (1..=64).contains(&s.len())
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// Parses a request's `tools` array.
pub fn parse_tools(v: &Value) -> Result<Vec<Tool>, String> {
    let list = v.as_array().ok_or("`tools` must be an array")?;
    if list.is_empty() {
        return Err("`tools` must not be empty".into());
    }
    let mut tools: Vec<Tool> = Vec::with_capacity(list.len());
    for (i, t) in list.iter().enumerate() {
        let what = format!("tools[{i}]");
        let t = object(t, &what)?;
        only_keys(t, &["type", "function"], &what)?;
        if t.get("type").and_then(Value::as_str) != Some("function") {
            return Err(format!("{what}.type must be \"function\""));
        }
        let what = format!("{what}.function");
        let f = object(t.get("function").unwrap_or(&Value::Null), &what)?;
        only_keys(f, &["name", "description", "parameters", "strict"], &what)?;
        let name = string_field(f, "name", &what)?.unwrap_or_default();
        if !valid_name(&name) {
            return Err(format!(
                "{what}.name must be 1 to 64 letters, digits, '_' or '-'"
            ));
        }
        if tools.iter().any(|t| t.name == name) {
            return Err(format!("{what}: duplicate function name {name:?}"));
        }
        let strict = match f.get("strict") {
            None => None,
            Some(Value::Bool(b)) => Some(*b),
            Some(_) => return Err(format!("{what}.strict must be a boolean")),
        };
        let what_p = format!("{what}.parameters");
        let params = parse_parameters(f.get("parameters"), strict == Some(true), &what_p)?;
        tools.push(Tool {
            name,
            description: string_field(f, "description", &what)?,
            strict,
            params,
            raw: None,
        });
    }
    Ok(tools)
}

/// Parses a request's `tools` array whatever the parameters' schemas are.
pub fn parse_any_tools(v: &Value) -> Result<Vec<Tool>, String> {
    let list = v.as_array().ok_or("`tools` must be an array")?;
    let mut tools: Vec<Tool> = Vec::with_capacity(list.len());
    for (i, t) in list.iter().enumerate() {
        let what = format!("tools[{i}]");
        if object(t, &what)?.get("type").and_then(Value::as_str) != Some("function") {
            return Err(format!("{what}.type must be \"function\""));
        }
        let what = format!("{what}.function");
        let f = object(t.get("function").unwrap_or(&Value::Null), &what)?;
        let name = string_field(f, "name", &what)?.unwrap_or_default();
        if !valid_name(&name) {
            return Err(format!(
                "{what}.name must be 1 to 64 letters, digits, '_' or '-'"
            ));
        }
        if tools.iter().any(|t| t.name == name) {
            return Err(format!("{what}: duplicate function name {name:?}"));
        }
        if let Some(p) = f.get("parameters") {
            object(p, &format!("{what}.parameters"))?;
        }
        tools.push(Tool {
            name,
            description: string_field(f, "description", &what)?,
            strict: None,
            params: Vec::new(),
            raw: Some(t.clone()),
        });
    }
    Ok(tools)
}

fn parse_parameters(v: Option<&Value>, strict: bool, what: &str) -> Result<Vec<Param>, String> {
    let p = object(v.ok_or(format!("{what} is required"))?, what)?;
    only_keys(
        p,
        &["type", "properties", "required", "additionalProperties"],
        what,
    )?;
    if p.get("type").and_then(Value::as_str) != Some("object") {
        return Err(format!("{what}.type must be \"object\""));
    }
    if p.get("additionalProperties") != Some(&Value::Bool(false)) {
        return Err(format!("{what}.additionalProperties must be false"));
    }
    let props = object(
        p.get("properties").unwrap_or(&Value::Null),
        &format!("{what}.properties"),
    )?;
    let none = Vec::new();
    let required = match p.get("required") {
        None if !strict => &none,
        r => r
            .and_then(Value::as_array)
            .ok_or(format!("{what}.required must be an array"))?,
    };
    let mut params: Vec<Param> = Vec::with_capacity(props.len());
    for r in required {
        let name = r
            .as_str()
            .ok_or(format!("{what}.required must hold strings"))?;
        if params.iter().any(|p| p.name == name) {
            return Err(format!("{what}.required lists {name:?} twice"));
        }
        let what = format!("{what}.properties.{name}");
        let prop = props
            .get(name)
            .ok_or(format!("{what} is required but not defined"))?;
        params.push(parse_property(name, prop, true, strict, &what)?);
    }
    for (name, prop) in props {
        if params.iter().any(|p| &p.name == name) {
            continue;
        }
        if strict {
            return Err(format!(
                "{what}.required must list every property of a strict function; {name:?} is missing"
            ));
        }
        let what = format!("{what}.properties.{name}");
        params.push(parse_property(name, prop, false, strict, &what)?);
    }
    if params.len() > MAX_PARAMS {
        return Err(format!("{what}: at most {MAX_PARAMS} properties"));
    }
    Ok(params)
}

fn parse_property(
    name: &str,
    v: &Value,
    required: bool,
    strict: bool,
    what: &str,
) -> Result<Param, String> {
    let p = object(v, what)?;
    let mut known = vec!["type", "enum", "description"];
    if !strict {
        known.extend(HINTS);
    }
    only_keys(p, &known, what)?;
    string_field(p, "description", what)?;
    let param = |kind, values| Param {
        name: name.to_owned(),
        kind,
        values,
        required,
        notes: p
            .iter()
            .filter(|(k, _)| !["type", "enum"].contains(&k.as_str()))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect(),
    };
    let kind = match p.get("type").and_then(Value::as_str) {
        Some("string") => Kind::String,
        Some("number") => Kind::Number,
        Some("integer") => Kind::Integer,
        Some("boolean") => Kind::Boolean,
        _ => {
            return Err(format!(
                "{what}.type must be \"string\", \"number\", \"integer\" or \"boolean\""
            ));
        }
    };
    let Some(e) = p.get("enum") else {
        return Ok(param(kind, None));
    };
    if kind != Kind::String {
        return Err(format!("{what}.enum is only for strings"));
    }
    let e = e
        .as_array()
        .filter(|e| !e.is_empty())
        .ok_or(format!("{what}.enum must be a non-empty array"))?;
    let mut values: Vec<String> = Vec::with_capacity(e.len());
    for v in e {
        let s = v.as_str().ok_or(format!("{what}.enum must hold strings"))?;
        if values.iter().any(|x| x == s) {
            return Err(format!("{what}.enum lists {s:?} twice"));
        }
        values.push(s.to_owned());
    }
    Ok(param(kind, Some(values)))
}

/// A JSON string literal, escaped as Python's `json.dumps(ensure_ascii=False)` escapes it.
fn json_str(s: &str) -> String {
    serde_json::to_string(s).expect("a string serializes")
}

/// `json.dumps`'s default `", "` and `": "` separators.
struct Spaced;

impl serde_json::ser::Formatter for Spaced {
    fn begin_array_value<W: ?Sized + Write>(&mut self, w: &mut W, first: bool) -> io::Result<()> {
        w.write_all(if first { b"" } else { b", " })
    }

    fn begin_object_key<W: ?Sized + Write>(&mut self, w: &mut W, first: bool) -> io::Result<()> {
        w.write_all(if first { b"" } else { b", " })
    }

    fn begin_object_value<W: ?Sized + Write>(&mut self, w: &mut W) -> io::Result<()> {
        w.write_all(b": ")
    }
}

/// `v | tojson` as Hugging Face's template renderer writes it.
pub fn to_spaced_json(v: &Value) -> String {
    let mut out = Vec::new();
    v.serialize(&mut serde_json::Serializer::with_formatter(
        &mut out, Spaced,
    ))
    .expect("a JSON value serializes");
    String::from_utf8(out).expect("JSON is UTF-8")
}

impl Tool {
    /// The tool as the template writes it: `tool | tojson`, which in Hugging Face's renderer is
    /// `json.dumps` with its default `", "` and `": "` separators and the client's key order.
    /// Properties follow `required`, the only order the request keeps.
    pub fn to_json(&self) -> String {
        if let Some(raw) = &self.raw {
            return to_spaced_json(raw);
        }
        format!(
            "{{\"type\": \"function\", \"function\": {}}}",
            self.function_json(", ", ": ", to_spaced_json)
        )
    }

    /// The function object alone, compact, as Spark's template writes it:
    /// `tool.function | tojson(separators=(',', ':'))`.
    pub fn to_compact_json(&self) -> String {
        self.function_json(",", ":", Value::to_string)
    }

    /// `{"name": ..., "description": ..., "parameters": ..., "strict": ...}` with `item` between
    /// members and `key` after each key, as `json` writes a value.
    fn function_json(&self, item: &str, key: &str, json: fn(&Value) -> String) -> String {
        let field = |k: &str, v: &str| format!("\"{k}\"{key}{v}");
        let mut f = vec![field("name", &json_str(&self.name))];
        if let Some(d) = &self.description {
            f.push(field("description", &json_str(d)));
        }
        let props: Vec<String> = self
            .params
            .iter()
            .map(|p| {
                let mut s = vec![field("type", &json_str(p.kind.name()))];
                if let Some(values) = &p.values {
                    let v: Vec<String> = values.iter().map(|v| json_str(v)).collect();
                    s.push(field("enum", &format!("[{}]", v.join(item))));
                }
                s.extend(p.notes.iter().map(|(k, v)| field(k, &json(v))));
                format!("{}{key}{{{}}}", json_str(&p.name), s.join(item))
            })
            .collect();
        let required = self.params.iter().filter(|p| p.required);
        let required: Vec<String> = required.map(|p| json_str(&p.name)).collect();
        let parameters = [
            field("type", "\"object\""),
            field("properties", &format!("{{{}}}", props.join(item))),
            field("required", &format!("[{}]", required.join(item))),
            field("additionalProperties", "false"),
        ];
        f.push(field(
            "parameters",
            &format!("{{{}}}", parameters.join(item)),
        ));
        if let Some(s) = self.strict {
            f.push(field("strict", &s.to_string()));
        }
        format!("{{{}}}", f.join(item))
    }
}

/// The call a `<tool_call>` block holds, if it is one in `format`. `tools` are the request's,
/// whose schemas give Qwen4's values their types.
pub fn parse_call(body: &str, format: ToolFormat, tools: &[Tool]) -> Option<ToolCall> {
    match format {
        ToolFormat::Hermes => parse_hermes(body),
        ToolFormat::Spark => parse_spark(body, tools),
        ToolFormat::Qwen4 => parse_qwen4(body, tools),
    }
}

const QWEN4_END: &str = "</function>";

/// Where the `</tool_call>` ending a block is in `s`, the text after its `<tool_call>`. Qwen4
/// writes values unescaped, so one can hold the tag itself (an edit to a file like this one):
/// there it must follow `</function>`.
pub fn find_close(s: &str, format: ToolFormat) -> Option<usize> {
    s.match_indices(CALL_CLOSE)
        .map(|(i, _)| i)
        .find(|&i| format != ToolFormat::Qwen4 || s[..i].trim_end().ends_with(QWEN4_END))
}

/// `<function=name>`, then `<parameter=k>\nv\n</parameter>` for each argument, `</function>`.
/// A value ends at the first `</parameter>` with another parameter or the end after it.
fn parse_qwen4(body: &str, tools: &[Tool]) -> Option<ToolCall> {
    const PARAM: &str = "<parameter=";
    const PARAM_END: &str = "</parameter>";
    let (name, rest) = body.trim().strip_prefix("<function=")?.split_once('>')?;
    if !valid_name(name) {
        return None;
    }
    let props = tools
        .iter()
        .find(|t| t.name == name)
        .and_then(|t| t.raw.as_ref())
        .and_then(|r| r.pointer("/function/parameters/properties"));
    let mut args = Map::new();
    let mut rest = rest.trim_start();
    while rest != QWEN4_END {
        let (key, r) = rest.strip_prefix(PARAM)?.split_once('>')?;
        let (end, next) = r.match_indices(PARAM_END).find_map(|(i, _)| {
            let next = r[i + PARAM_END.len()..].trim_start();
            (next.starts_with(PARAM) || next == QWEN4_END).then_some((i, next))
        })?;
        let text = &r[..end];
        let text = text.strip_prefix('\n').unwrap_or(text);
        let text = text.strip_suffix('\n').unwrap_or(text);
        let value = typed(text, props.and_then(|p| p.get(key)));
        if args.insert(key.to_owned(), value).is_some() {
            return None;
        }
        rest = next;
    }
    Some(ToolCall {
        name: name.to_owned(),
        arguments: Value::Object(args).to_string(),
    })
}

/// A value the template wrote as it is if a string, else as JSON: JSON of a type the schema
/// admits, or the text.
fn typed(text: &str, schema: Option<&Value>) -> Value {
    match serde_json::from_str::<Value>(text) {
        Ok(v) if !v.is_string() && schema.is_none_or(|s| admits(s, &v)) => v,
        _ => Value::String(text.to_owned()),
    }
}

/// Whether `v`'s type is one `schema` names. One that names none (a `$ref`, say) admits any.
fn admits(schema: &Value, v: &Value) -> bool {
    let is = |t: &Value| match t.as_str() {
        Some("null") => v.is_null(),
        Some("boolean") => v.is_boolean(),
        Some("integer") => v.as_f64().is_some_and(|f| f.fract() == 0.0),
        Some("number") => v.is_number(),
        Some("array") => v.is_array(),
        Some("object") => v.is_object(),
        _ => false,
    };
    if let Some(t) = schema.get("type") {
        return t.as_array().map_or_else(|| is(t), |ts| ts.iter().any(is));
    }
    if let Some(e) = schema.get("enum").and_then(Value::as_array) {
        return e.contains(v);
    }
    ["anyOf", "oneOf"]
        .iter()
        .find_map(|k| schema.get(k)?.as_array())
        .is_none_or(|s| s.iter().any(|s| admits(s, v)))
}

/// `{"name": string, "arguments": object}`.
fn parse_hermes(body: &str) -> Option<ToolCall> {
    let v: Value = serde_json::from_str(body.trim()).ok()?;
    let m = v.as_object()?;
    let name = m.get("name")?.as_str()?;
    let args = m.get("arguments")?;
    args.as_object()?;
    Some(ToolCall {
        name: name.to_owned(),
        arguments: args.to_string(),
    })
}

/// `name<arg_key>k</arg_key><arg_value>v</arg_value>...`, whitespace allowed around the tags.
/// Values are the text between their tags (the template writes strings as they are), read as a
/// number where `tools` declares one and the text is one, and a key may appear once.
fn parse_spark(body: &str, tools: &[Tool]) -> Option<ToolCall> {
    const KEY: &str = "<arg_key>";
    let body = body.trim();
    let (name, mut rest) = body.split_at(body.find(KEY).unwrap_or(body.len()));
    let name = name.trim_end();
    if !valid_name(name) {
        return None;
    }
    let mut args = Map::new();
    while !rest.is_empty() {
        let (k, r) = rest.strip_prefix(KEY)?.split_once("</arg_key>")?;
        let (v, r) = r
            .trim_start()
            .strip_prefix("<arg_value>")?
            .split_once("</arg_value>")?;
        let k = k.trim();
        let kind = tools
            .iter()
            .find(|t| t.name == name)
            .and_then(|t| t.params.iter().find(|p| p.name == k))
            .map(|p| p.kind);
        if k.is_empty() || args.insert(k.to_owned(), spark_value(v, kind)).is_some() {
            return None;
        }
        rest = r.trim_start();
    }
    Some(ToolCall {
        name: name.to_owned(),
        arguments: Value::Object(args).to_string(),
    })
}

/// A Spark value as its parameter's type: a number or a boolean only where one is declared and
/// the text is JSON of that kind.
fn spark_value(text: &str, kind: Option<Kind>) -> Value {
    let n = match kind {
        Some(Kind::Number) => serde_json::from_str::<Value>(text.trim())
            .ok()
            .filter(Value::is_number),
        Some(Kind::Integer) => serde_json::from_str::<Value>(text.trim())
            .ok()
            .filter(|v| v.is_i64() || v.is_u64()),
        Some(Kind::Boolean) => serde_json::from_str::<Value>(text.trim())
            .ok()
            .filter(Value::is_boolean),
        _ => None,
    };
    n.unwrap_or_else(|| Value::String(text.to_owned()))
}

/// Splits generated text into the text outside `<tool_call>` blocks (trimmed) and the calls.
/// A block that is unclosed or doesn't hold a call in `format` stays in the text as it was.
pub fn extract_calls(text: &str, format: ToolFormat, tools: &[Tool]) -> (String, Vec<ToolCall>) {
    let mut calls = Vec::new();
    let mut rest = String::new();
    let mut s = text;
    while let Some(open) = s.find(CALL_OPEN) {
        let after = &s[open + CALL_OPEN.len()..];
        let Some(close) = find_close(after, format) else {
            break;
        };
        match parse_call(&after[..close], format, tools) {
            Some(c) => {
                calls.push(c);
                rest += &s[..open];
            }
            None => rest += &s[..open + CALL_OPEN.len() + close + CALL_CLOSE.len()],
        }
        s = &after[close + CALL_CLOSE.len()..];
    }
    rest += s;
    (rest.trim().to_owned(), calls)
}

// Constrained decoding. Inside a `<tool_call>` block the reply must be
//   ["\n"] {"name": NAME, "arguments": {KEY: VALUE, ...}} ["\n"]
// with a known function name, each of its keys exactly once (in any order), enum values from
// their list, numbers and integers JSON numbers of that kind, and other values JSON strings; the
// space after ':' and ',' is optional. It is checked a byte at a time, since tokens span several
// JSON characters and the boundaries of the literals in it. Names, keys and enum values are JSON-quoted literals in byte tries: each ends
// in its closing quote, so no literal is a prefix of another.

#[derive(Debug, Default)]
struct Trie {
    nodes: Vec<TrieNode>,
}

#[derive(Debug, Default)]
struct TrieNode {
    next: Vec<(u8, u32)>,
    /// The literal that ends here.
    leaf: Option<u16>,
    /// The literals (by index, the first 64) that pass through here.
    reach: u64,
}

impl Trie {
    fn new(words: &[String]) -> Self {
        let mut t = Self {
            nodes: vec![TrieNode::default()],
        };
        for (i, w) in words.iter().enumerate() {
            let bit = if i < 64 { 1u64 << i } else { 0 };
            let mut n = 0usize;
            t.nodes[0].reach |= bit;
            for &b in w.as_bytes() {
                n = match t.nodes[n].next.iter().find(|(c, _)| *c == b) {
                    Some(&(_, m)) => m as usize,
                    None => {
                        t.nodes.push(TrieNode::default());
                        let m = t.nodes.len() - 1;
                        t.nodes[n].next.push((b, m as u32));
                        m
                    }
                };
                t.nodes[n].reach |= bit;
            }
            t.nodes[n].leaf = Some(i as u16);
        }
        t
    }

    fn step(&self, node: u32, b: u8) -> Option<u32> {
        let n = &self.nodes[node as usize];
        n.next.iter().find(|(c, _)| *c == b).map(|&(_, m)| m)
    }
}

#[derive(Debug)]
struct ToolGrammar {
    keys: Trie,
    /// Per key: the trie of its values, if it has an enum or is a boolean.
    values: Vec<Option<Trie>>,
    kinds: Vec<Kind>,
    /// Every key's bit.
    all: u64,
    /// Those of the keys a call can't leave out.
    required: u64,
}

/// The bits of the first `n` keys.
fn bits(n: usize) -> u64 {
    u64::MAX.checked_shr(64 - n as u32).unwrap_or(0)
}

/// What a tool call may contain, for one request's tools.
#[derive(Debug)]
pub struct Grammar {
    names: Trie,
    tools: Vec<ToolGrammar>,
    /// Qwen4's calls, in place of the fields above.
    qwen4: Option<qwen4::Calls>,
}

impl Grammar {
    pub fn new(tools: &[Tool]) -> Self {
        let quoted = |s: &str| json_str(s);
        Self {
            names: Trie::new(&tools.iter().map(|t| quoted(&t.name)).collect::<Vec<_>>()),
            tools: tools
                .iter()
                .map(|t| ToolGrammar {
                    keys: Trie::new(&t.params.iter().map(|p| quoted(&p.name)).collect::<Vec<_>>()),
                    values: t
                        .params
                        .iter()
                        .map(|p| match (p.kind, &p.values) {
                            (Kind::Boolean, _) => Some(Trie::new(&["true".into(), "false".into()])),
                            (_, Some(v)) => {
                                Some(Trie::new(&v.iter().map(|v| quoted(v)).collect::<Vec<_>>()))
                            }
                            _ => None,
                        })
                        .collect(),
                    kinds: t.params.iter().map(|p| p.kind).collect(),
                    all: bits(t.params.len()),
                    // They come first.
                    required: bits(t.params.iter().filter(|p| p.required).count()),
                })
                .collect(),
            qwen4: None,
        }
    }

    /// For calls in [`ToolFormat::Qwen4`], with tools from [`parse_any_tools`].
    pub fn qwen4(tools: &[Tool]) -> Self {
        Self {
            names: Trie::default(),
            tools: Vec::new(),
            qwen4: Some(qwen4::Calls::new(tools)),
        }
    }

    fn start(&self) -> St {
        match self.qwen4 {
            Some(_) => St::Qwen4(qwen4::St::Start),
            None => St::Start,
        }
    }
}

/// Fixed text between the parts that vary; 0 is an optional space.
const LITS: [&[u8]; 6] = [
    b"{\"name\":\0",
    b",\0\"arguments\":\0{",
    b":\0",
    b"\"",
    b",\0",
    b"}}",
];
const HEAD: u8 = 0;
const ARGS: u8 = 1;
const COLON: u8 = 2;
const QUOTE: u8 = 3;
const COMMA: u8 = 4;
const CLOSE: u8 = 5;

// The parts of a JSON number, `-? (0 | [1-9][0-9]*) (. [0-9]+)? ([eE] [+-]? [0-9]+)?`: what has
// been written so far. A number has no closing character: it ends at the `,` or `}` after it,
// where the part written must be a whole number. At most `NUM_INT_DIGITS` before the point and
// `NUM_EXP_DIGITS` in the exponent, so that every number parses: an i64 for an integer, a finite
// f64 otherwise (serde_json refuses a call with a number out of range).
const NUM_START: u8 = 0;
const NUM_MINUS: u8 = 1;
const NUM_ZERO: u8 = 2;
const NUM_INT: u8 = 3;
const NUM_POINT: u8 = 4;
const NUM_FRAC: u8 = 5;
const NUM_E: u8 = 6;
const NUM_E_SIGN: u8 = 7;
const NUM_EXP: u8 = 8;
const NUM_INT_DIGITS: u8 = 18;
const NUM_EXP_DIGITS: u8 = 2;

/// Where a call is: `tool` is the function, `used` the keys written, `key` the one being given
/// a value.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
enum St {
    /// Just after `<tool_call>`: an optional newline, then `{`.
    Start,
    Lit {
        lit: u8,
        pos: u8,
        tool: u16,
        used: u64,
        key: u16,
    },
    Name {
        node: u32,
    },
    Key {
        tool: u16,
        used: u64,
        node: u32,
    },
    Enum {
        tool: u16,
        used: u64,
        key: u16,
        node: u32,
    },
    /// In a number value, at `part` of it (`NUM_*`), with `digits` written in that part.
    Num {
        tool: u16,
        used: u64,
        key: u16,
        part: u8,
        digits: u8,
    },
    /// In a free string value. `esc`: 0 plain, 1 after `\`, 2 to 5 in `\u` digits.
    Str {
        tool: u16,
        used: u64,
        esc: u8,
    },
    /// After a value: `,` and another key, or `}` once every key has one.
    After {
        tool: u16,
        used: u64,
    },
    /// The call is complete: an optional newline, then `</tool_call>`.
    End,
    EndNl,
    /// In a `</tool_call>` spelled out as text, `pos` bytes of it written.
    Closing {
        pos: u8,
    },
    /// Past a spelled out `</tool_call>`, in the token that ended it.
    Out,
    Qwen4(qwen4::St),
}

impl St {
    /// `</tool_call>` may follow.
    fn can_close(self) -> bool {
        match self {
            St::Qwen4(s) => s.can_close(),
            _ => matches!(self, St::End | St::EndNl),
        }
    }

    /// In a Qwen4 value, where tags are text like any other.
    fn takes_tags(self) -> bool {
        matches!(self, St::Qwen4(s) if s.in_value())
    }
}

impl Grammar {
    fn lit(&self, lit: u8, pos: usize, tool: u16, used: u64, key: u16) -> St {
        if pos < LITS[lit as usize].len() {
            return St::Lit {
                lit,
                pos: pos as u8,
                tool,
                used,
                key,
            };
        }
        let t = &self.tools[tool as usize];
        match lit {
            HEAD => St::Name { node: 0 },
            ARGS if t.all == 0 => self.lit(CLOSE, 0, tool, used, key),
            ARGS | COMMA => St::Key {
                tool,
                used,
                node: 0,
            },
            COLON if t.values[key as usize].is_some() => St::Enum {
                tool,
                used,
                key,
                node: 0,
            },
            COLON if t.kinds[key as usize] != Kind::String => St::Num {
                tool,
                used,
                key,
                part: NUM_START,
                digits: 0,
            },
            COLON => self.lit(QUOTE, 0, tool, used, key),
            QUOTE => St::Str { tool, used, esc: 0 },
            _ => St::End,
        }
    }

    fn step(&self, s: St, b: u8) -> Option<St> {
        Some(match s {
            St::Start if b == b'\n' => self.lit(HEAD, 0, 0, 0, 0),
            St::Start => return self.step(self.lit(HEAD, 0, 0, 0, 0), b),
            St::Lit {
                lit,
                pos,
                tool,
                used,
                key,
            } => {
                let text = LITS[lit as usize];
                let pos = pos as usize;
                if text[pos] == 0 {
                    // The optional space, or past it to whatever follows, which may be the
                    // next part of the call when the space ends the literal.
                    let past = self.lit(lit, pos + 1, tool, used, key);
                    return if b == b' ' {
                        Some(past)
                    } else {
                        self.step(past, b)
                    };
                }
                if text[pos] != b {
                    return None;
                }
                self.lit(lit, pos + 1, tool, used, key)
            }
            St::Name { node } => {
                let n = self.names.step(node, b)?;
                match self.names.nodes[n as usize].leaf {
                    Some(tool) => self.lit(ARGS, 0, tool, 0, 0),
                    None => St::Name { node: n },
                }
            }
            // No arguments at all, where each may be left out.
            St::Key {
                tool,
                used: 0,
                node: 0,
            } if b == b'}' && self.tools[tool as usize].required == 0 => {
                self.lit(CLOSE, 1, tool, 0, 0)
            }
            St::Key { tool, used, node } => {
                let keys = &self.tools[tool as usize].keys;
                let n = keys.step(node, b)?;
                let node = &keys.nodes[n as usize];
                if node.reach & !used == 0 {
                    return None;
                }
                match node.leaf {
                    Some(k) => self.lit(COLON, 0, tool, used | 1 << k, k),
                    None => St::Key {
                        tool,
                        used,
                        node: n,
                    },
                }
            }
            St::Enum {
                tool,
                used,
                key,
                node,
            } => {
                let values = self.tools[tool as usize].values[key as usize].as_ref()?;
                let n = values.step(node, b)?;
                match values.nodes[n as usize].leaf {
                    Some(_) => St::After { tool, used },
                    None => St::Enum {
                        tool,
                        used,
                        key,
                        node: n,
                    },
                }
            }
            St::Num {
                tool,
                used,
                key,
                part,
                digits,
            } => {
                let int = self.tools[tool as usize].kinds[key as usize] == Kind::Integer;
                let digit = b.is_ascii_digit();
                let next = match (part, b) {
                    (NUM_START, b'-') => NUM_MINUS,
                    (NUM_START, b'0') => NUM_ZERO,
                    // serde_json reads `-0` as the float -0.0, not an integer.
                    (NUM_MINUS, b'0') if !int => NUM_ZERO,
                    (NUM_START | NUM_MINUS, b'1'..=b'9') => NUM_INT,
                    (NUM_INT, _) if digit && digits < NUM_INT_DIGITS => NUM_INT,
                    (NUM_ZERO | NUM_INT, b'.') if !int => NUM_POINT,
                    (NUM_POINT | NUM_FRAC, _) if digit => NUM_FRAC,
                    (NUM_ZERO | NUM_INT | NUM_FRAC, b'e' | b'E') if !int => NUM_E,
                    (NUM_E, b'+' | b'-') => NUM_E_SIGN,
                    (NUM_E | NUM_E_SIGN, _) if digit => NUM_EXP,
                    (NUM_EXP, _) if digit && digits < NUM_EXP_DIGITS => NUM_EXP,
                    (NUM_ZERO | NUM_INT | NUM_FRAC | NUM_EXP, _) if !digit => {
                        return self.step(St::After { tool, used }, b);
                    }
                    _ => return None,
                };
                // Digits counted in the integer part and the exponent, where they are bounded.
                let digits = match next {
                    NUM_INT | NUM_EXP if next == part => digits + 1,
                    NUM_INT | NUM_EXP | NUM_ZERO => 1,
                    _ => 0,
                };
                St::Num {
                    tool,
                    used,
                    key,
                    part: next,
                    digits,
                }
            }
            St::Str { tool, used, esc } => {
                let esc = match (esc, b) {
                    (0, b'"') => return Some(St::After { tool, used }),
                    (0, b'\\') => 1,
                    (0, ..0x20) => return None,
                    (0, _) => 0,
                    (1, b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't') => 0,
                    (1, b'u') => 2,
                    (2..=5, b) if b.is_ascii_hexdigit() => (esc + 1) % 6,
                    _ => return None,
                };
                St::Str { tool, used, esc }
            }
            St::After { tool, used } => {
                let t = &self.tools[tool as usize];
                match b {
                    b'}' if used & t.required == t.required => self.lit(CLOSE, 1, tool, used, 0),
                    b',' if used != t.all => self.lit(COMMA, 1, tool, used, 0),
                    _ => return None,
                }
            }
            St::End if b == b'\n' => St::EndNl,
            // Only `Constraint::step` goes on from here, where the vocabulary spells tags out.
            St::End | St::EndNl | St::Closing { .. } | St::Out => return None,
            St::Qwen4(s) => St::Qwen4(self.qwen4.as_ref()?.step(s, b)?),
        })
    }
}

/// A vocabulary's tokens as bytes, indexed for [`Constraint`]. Built once per model.
pub struct TokenTable {
    /// Empty for special tokens.
    bytes: Vec<Vec<u8>>,
    /// Text tokens by their first byte.
    by_first: Vec<Vec<u32>>,
    /// Tokens that stay inside a JSON string: no quote, backslash or control byte.
    in_string: Vec<u64>,
    /// The other text tokens.
    not_in_string: Vec<u32>,
    /// Text tokens without a `<`, which stay inside a Qwen4 value, and those with one.
    untagged: Vec<u64>,
    tagged: Vec<u32>,
    /// The text of special tokens that have one, such as `<think>`.
    tags: HashMap<u32, Vec<u8>>,
    open: Option<u32>,
    close: Option<u32>,
}

impl TokenTable {
    pub fn new(tok: &Tokenizer) -> Self {
        let bytes = (0..tok.vocab_size() as u32)
            .map(|id| {
                let mut b = Vec::new();
                if !tok.is_special(id) {
                    tok.decode_bytes(id, &mut b);
                }
                b
            })
            .collect();
        let special = |s| tok.token_id(s).filter(|&id| tok.is_special(id));
        let mut t = Self::from_bytes(bytes, special(CALL_OPEN), special(CALL_CLOSE));
        for id in (0..tok.vocab_size() as u32).filter(|&id| tok.is_special(id)) {
            let mut b = Vec::new();
            tok.decode_bytes(id, &mut b);
            if !b.is_empty() {
                t.tags.insert(id, b);
            }
        }
        t
    }

    /// From each token's bytes (empty for special tokens) and the ids that open and close a call.
    pub fn from_bytes(bytes: Vec<Vec<u8>>, open: Option<u32>, close: Option<u32>) -> Self {
        let mut t = Self {
            by_first: vec![Vec::new(); 256],
            in_string: vec![0; bytes.len().div_ceil(64)],
            not_in_string: Vec::new(),
            untagged: vec![0; bytes.len().div_ceil(64)],
            tagged: Vec::new(),
            tags: HashMap::new(),
            bytes: Vec::new(),
            open,
            close,
        };
        for (id, b) in bytes.iter().enumerate() {
            let id = id as u32;
            if let Some(&first) = b.first() {
                t.by_first[first as usize].push(id);
                if b.iter().all(|&c| c >= 0x20 && c != b'"' && c != b'\\') {
                    t.in_string[id as usize / 64] |= 1 << (id % 64);
                } else {
                    t.not_in_string.push(id);
                }
                if b.contains(&b'<') {
                    t.tagged.push(id);
                } else {
                    t.untagged[id as usize / 64] |= 1 << (id % 64);
                }
            }
        }
        t.bytes = bytes;
        t
    }

    /// What a token writes, empty if nothing.
    fn bytes_of(&self, id: u32) -> &[u8] {
        match self.tags.get(&id) {
            Some(b) => b,
            None => self.bytes.get(id as usize).map_or(&[], |b| b),
        }
    }

    /// Whether this vocabulary marks tool calls with tokens of their own.
    pub fn has_call_tokens(&self) -> bool {
        self.open.is_some() && self.close.is_some()
    }
}

/// Masks the logits inside `<tool_call>` blocks to what [`Grammar`] allows, one generation's
/// worth. Outside a block nothing changes, but where the vocabulary has no tokens for the tags and
/// the model spells them out (minimal-llm's), a token can't end the opening tag and go on as no
/// call does.
pub struct Constraint<'a> {
    g: &'a Grammar,
    t: &'a TokenTable,
    state: Option<St>,
    /// The end of the text outside a call, where a spelled out tag may have begun.
    tail: Vec<u8>,
    /// The tokens allowed in each state seen, as a bit per token.
    allowed: HashMap<St, Vec<u64>>,
}

impl<'a> Constraint<'a> {
    pub fn new(g: &'a Grammar, t: &'a TokenTable) -> Self {
        Self {
            g,
            t,
            state: None,
            tail: Vec::new(),
            allowed: HashMap::new(),
        }
    }

    /// Whether this vocabulary's calls have their tags spelled out as text.
    fn spelled(&self) -> bool {
        !self.t.has_call_tokens() && self.g.qwen4.is_none()
    }

    fn step(&self, s: St, b: u8) -> Option<St> {
        if !self.spelled() {
            return self.g.step(s, b);
        }
        let pos = match s {
            St::Out => return Some(St::Out),
            St::End | St::EndNl if b == b'<' => 0,
            St::Closing { pos } => pos as usize,
            _ => return self.g.step(s, b),
        };
        let tag = CALL_CLOSE.as_bytes();
        (tag[pos] == b).then_some(if pos + 1 == tag.len() {
            St::Out
        } else {
            St::Closing { pos: pos as u8 + 1 }
        })
    }

    fn walk(&self, mut s: St, bytes: &[u8]) -> Option<St> {
        for &b in bytes {
            s = self.step(s, b)?;
        }
        Some(s)
    }

    fn compute(&self, s: St) -> Vec<u64> {
        fn set(bits: &mut [u64], id: u32) {
            bits[id as usize / 64] |= 1 << (id % 64);
        }
        let mut bits = vec![0u64; self.t.in_string.len()];
        let first: Vec<bool> = (0..=255u8).map(|b| self.step(s, b).is_some()).collect();
        let ok = |id: &u32| {
            let b = &self.t.bytes[*id as usize];
            first[b[0] as usize] && self.walk(s, b).is_some()
        };
        if let St::Str { esc: 0, .. } = s {
            // Most of the vocabulary stays in the string: only the rest needs walking.
            bits.copy_from_slice(&self.t.in_string);
            for &id in self.t.not_in_string.iter().filter(|id| ok(id)) {
                set(&mut bits, id);
            }
        } else if matches!(s, St::Qwen4(q) if q.free_to_tag()) {
            bits.copy_from_slice(&self.t.untagged);
            for &id in self.t.tagged.iter().filter(|id| ok(id)) {
                set(&mut bits, id);
            }
            for (&id, b) in &self.t.tags {
                if s.takes_tags() && self.walk(s, b).is_some() {
                    set(&mut bits, id);
                }
            }
        } else {
            for (b, ids) in self.t.by_first.iter().enumerate() {
                if first[b] {
                    for &id in ids.iter().filter(|id| ok(id)) {
                        set(&mut bits, id);
                    }
                }
            }
        }
        if s.can_close()
            && let Some(close) = self.t.close
        {
            set(&mut bits, close);
        }
        bits
    }

    /// The one byte the grammar allows in `s`, if there is only one.
    fn only_byte(&self, s: St) -> Option<u8> {
        let mut ok = (0..=255u8).filter(|&b| self.step(s, b).is_some());
        let b = ok.next()?;
        ok.next().is_none().then_some(b)
    }

    /// The bytes the grammar allows only one way from here, up to where the model has a choice,
    /// with the optional space after `:` and `,` and the newlines around the call written as
    /// Qwen writes them. `true` when the call is then complete.
    fn forced(&self) -> (Vec<u8>, bool) {
        let mut out = Vec::new();
        let Some(mut s) = self.state else {
            return (out, false);
        };
        // A Qwen4 call has a few tokens of it, and a pass of several costs its recurrent
        // state a checkpoint.
        if self.g.qwen4.is_some() {
            return (out, false);
        }
        loop {
            let b = match s {
                St::EndNl if !self.spelled() => break,
                St::Start | St::End => b'\n',
                St::Lit { lit, pos, .. } if LITS[lit as usize][pos as usize] == 0 => b' ',
                _ => match self.only_byte(s) {
                    Some(b) => b,
                    None => break,
                },
            };
            s = self.step(s, b).expect("a forced byte is allowed");
            out.push(b);
        }
        // Stop short of a character the model still has a choice inside.
        let valid = std::str::from_utf8(&out).map_or_else(|e| e.valid_up_to(), |_| out.len());
        let done = s == St::EndNl && valid == out.len();
        out.truncate(valid);
        (out, done)
    }

    /// The tokens of what the grammar leaves no choice over from here, for the caller to
    /// evaluate in one batch instead of sampling one at a time: at most `room` of them, and
    /// the constraint already advanced past them. `encode` tokenizes text. The forced text's
    /// last token is left to the model, which may write it merged with what it chooses next,
    /// unless `</tool_call>` follows.
    pub fn jump(&mut self, encode: impl Fn(&str) -> Vec<u32>, room: usize) -> Vec<u32> {
        let (bytes, done) = self.forced();
        let text = std::str::from_utf8(&bytes).expect("trimmed to whole characters");
        let mut ids = if text.is_empty() {
            Vec::new()
        } else {
            encode(text)
        };
        // A tokenizer that adds to the text (SentencePiece's leading space) wrote something else.
        let mut back = Vec::new();
        for &id in &ids {
            back.extend_from_slice(self.t.bytes.get(id as usize).map_or(&[], |b| b));
        }
        if back != bytes {
            return Vec::new();
        }
        match self.t.close {
            Some(close) if done => ids.push(close),
            _ => {
                ids.pop();
            }
        }
        ids.truncate(room);
        for &id in &ids {
            self.advance(id);
        }
        ids
    }

    /// Takes up where `other` is (another model's constraint for the same request).
    pub fn follow(&mut self, other: &Constraint) {
        self.state = other.state;
        self.tail.clone_from(&other.tail);
    }

    /// Whether a call is being written.
    pub fn in_call(&self) -> bool {
        self.state.is_some()
    }

    /// Where a call that `b` opens is after it, `b` following the text so far and ending a
    /// spelled out `<tool_call>`: `None` if it ends none, `Some(None)` if no call goes on so.
    fn opened(&self, b: &[u8]) -> Option<Option<St>> {
        let text = [&self.tail, b].concat();
        let tag = CALL_OPEN.as_bytes();
        let at = text.windows(tag.len()).position(|w| w == tag)?;
        Some(self.walk(self.g.start(), &text[at + tag.len()..]))
    }

    /// Outside a call: rejects the tokens that end a spelled out `<tool_call>` and go on as no
    /// call does.
    fn mask_opening(&self, logits: &mut [f32]) {
        let tag = CALL_OPEN.as_bytes();
        let begun = (1..tag.len()).rfind(|&n| self.tail.ends_with(&tag[..n]));
        let Some(n) = begun.filter(|_| self.spelled()) else {
            return;
        };
        for &id in &self.t.by_first[tag[n] as usize] {
            if self.opened(&self.t.bytes[id as usize]) == Some(None)
                && let Some(l) = logits.get_mut(id as usize)
            {
                *l = f32::NEG_INFINITY;
            }
        }
    }

    /// Sets every token the grammar rejects to -inf, inside a call.
    pub fn mask(&mut self, logits: &mut [f32]) {
        let Some(s) = self.state else {
            return self.mask_opening(logits);
        };
        if !self.allowed.contains_key(&s) {
            let bits = self.compute(s);
            self.allowed.insert(s, bits);
        }
        let bits = &self.allowed[&s];
        // Never a dead end: a state always has a byte to go on with, and every byte is a token
        // in byte-level vocabularies; one without them is left unconstrained.
        if bits.iter().all(|&w| w == 0) {
            return;
        }
        for (i, l) in logits.iter_mut().enumerate() {
            if bits.get(i / 64).is_none_or(|w| w >> (i % 64) & 1 == 0) {
                *l = f32::NEG_INFINITY;
            }
        }
    }

    /// Moves past the token chosen.
    pub fn advance(&mut self, id: u32) {
        if self.spelled() {
            return self.advance_spelled(id);
        }
        self.state = match self.state {
            None => (Some(id) == self.t.open).then(|| self.g.start()),
            Some(s) if Some(id) == self.t.close && !s.takes_tags() => None,
            // A token the mask didn't allow (only when it had nothing to allow): stop checking.
            Some(s) => match self.t.bytes_of(id) {
                [] => None,
                b => self.walk(s, b),
            },
        };
    }

    fn advance_spelled(&mut self, id: u32) {
        let b = self.t.bytes_of(id);
        self.state = match self.state {
            None => self.opened(b).flatten(),
            Some(_) if b.is_empty() => None,
            Some(s) => self.walk(s, b).filter(|&s| s != St::Out),
        };
        self.tail.extend_from_slice(b);
        let old = self.tail.len().saturating_sub(CALL_OPEN.len() - 1);
        self.tail.drain(..old);
        if self.in_call() {
            self.tail.clear();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn example() -> Value {
        json!([{"type": "function", "function": {
            "name": "fill_field",
            "description": "Fill one field of a form.",
            "parameters": {
                "type": "object",
                "properties": {
                    "form_id": {"type": "string", "enum": ["loan_application"]},
                    "field_id": {"type": "string", "enum": ["amount", "full_name", "phone"]},
                    "value": {"type": "string"}
                },
                "required": ["form_id", "field_id", "value"],
                "additionalProperties": false
            },
            "strict": true
        }}])
    }

    #[test]
    fn parses_the_supported_subset_in_required_order() {
        let t = &parse_tools(&example()).unwrap()[0];
        assert_eq!(t.name, "fill_field");
        let names: Vec<&str> = t.params.iter().map(|p| p.name.as_str()).collect();
        assert_eq!(names, ["form_id", "field_id", "value"]);
        assert_eq!(t.params[2].values, None);
        assert_eq!(
            t.params[0].values.as_deref(),
            Some(&["loan_application".to_owned()][..])
        );
    }

    #[test]
    fn renders_like_python_json_dumps() {
        let t = &parse_tools(&example()).unwrap()[0];
        assert_eq!(
            t.to_json(),
            r#"{"type": "function", "function": {"name": "fill_field", "description": "Fill one field of a form.", "parameters": {"type": "object", "properties": {"form_id": {"type": "string", "enum": ["loan_application"]}, "field_id": {"type": "string", "enum": ["amount", "full_name", "phone"]}, "value": {"type": "string"}}, "required": ["form_id", "field_id", "value"], "additionalProperties": false}, "strict": true}}"#
        );
    }

    /// As opencode describes its tools: notes on the parameters, bounds, some optional.
    fn optional_tools() -> Value {
        json!([{"type": "function", "function": {
            "name": "read",
            "description": "Read a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "limit": {"type": "integer", "minimum": 0, "description": "How many lines"},
                    "path": {"type": "string", "description": "File to read"},
                    "whole": {"type": "boolean"}
                },
                "required": ["path"],
                "additionalProperties": false
            },
            "strict": false
        }}, {"type": "function", "function": {
            "name": "list",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "hidden": {"type": "boolean"}},
                "additionalProperties": false
            }
        }}])
    }

    #[test]
    fn renders_descriptions_hints_and_optional_parameters() {
        let t = &parse_tools(&optional_tools()).unwrap()[0];
        assert_eq!(
            t.to_json(),
            r#"{"type": "function", "function": {"name": "read", "description": "Read a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "File to read"}, "limit": {"type": "integer", "minimum": 0, "description": "How many lines"}, "whole": {"type": "boolean"}}, "required": ["path"], "additionalProperties": false}, "strict": false}}"#
        );
    }

    #[test]
    fn grammar_lets_only_optional_parameters_out() {
        let tools = parse_tools(&optional_tools()).unwrap();
        let g = Grammar::new(&tools);
        let ok = |args: &str, name: &str| {
            let call = format!("{{\"name\": \"{name}\", \"arguments\": {args}}}");
            let end = call.bytes().try_fold(St::Start, |s, b| g.step(s, b));
            end.is_some_and(St::can_close)
        };
        assert!(ok(r#"{"path": "a"}"#, "read"));
        assert!(ok(r#"{"limit": 5, "path": "a"}"#, "read"));
        assert!(ok(r#"{"path": "a", "whole": true, "limit": 5}"#, "read"));
        assert!(!ok("{}", "read"));
        assert!(!ok(r#"{"limit": 5}"#, "read"));
        assert!(!ok(r#"{"path": "a",}"#, "read"));
        assert!(!ok(r#"{"path": "a", "path": "b"}"#, "read"));
        assert!(ok("{}", "list"));
        assert!(ok(r#"{"hidden": false}"#, "list"));
        assert!(!ok(r#"{"hidden": false,}"#, "list"));
    }

    #[test]
    fn rejects_everything_outside_the_subset() {
        let edits: [(&str, Value); 16] = [
            ("/0/type", json!("retrieval")),
            ("/0/function/name", json!("bad name")),
            ("/0/function/strict", json!("yes")),
            ("/0/function/parameters/type", json!("array")),
            ("/0/function/parameters/additionalProperties", json!(true)),
            (
                "/0/function/parameters/required",
                json!(["form_id", "field_id"]),
            ),
            (
                "/0/function/parameters/required",
                json!(["form_id", "field_id", "value", "x"]),
            ),
            (
                "/0/function/parameters/required",
                json!(["value", "value", "form_id", "field_id"]),
            ),
            (
                "/0/function/parameters/properties/value",
                json!({"type": "array"}),
            ),
            (
                "/0/function/parameters/properties/value",
                json!({"type": ["string", "number"]}),
            ),
            (
                "/0/function/parameters/properties/value",
                json!({"type": "number", "enum": ["1"]}),
            ),
            (
                "/0/function/parameters/properties/value",
                json!({"type": "string", "description": 1}),
            ),
            (
                "/0/function/parameters/properties/value",
                json!({"type": "string", "minLength": 1}),
            ),
            (
                "/0/function/parameters/properties/value",
                json!({"type": "string", "enum": []}),
            ),
            (
                "/0/function/parameters/properties/value",
                json!({"type": "string", "enum": [1]}),
            ),
            (
                "/0/function/parameters/properties/value",
                json!({"type": "string", "enum": ["a", "a"]}),
            ),
        ];
        for (path, v) in edits {
            let mut t = example();
            *t.pointer_mut(path).unwrap() = v.clone();
            assert!(parse_tools(&t).is_err(), "{path} = {v}");
        }
        let mut nested = optional_tools();
        nested[0]["function"]["parameters"]["properties"]["path"]["items"] = json!({});
        assert!(parse_tools(&nested).is_err());
        let mut extra = example();
        extra[0]["function"]["parameters"]["minProperties"] = json!(1);
        assert!(parse_tools(&extra).is_err());
        let mut dup = example();
        dup.as_array_mut().unwrap().push(example()[0].clone());
        assert!(parse_tools(&dup).is_err());
        assert!(parse_tools(&json!([])).is_err());
        assert!(parse_tools(&json!({})).is_err());
    }

    #[test]
    fn extracts_one_call_and_the_text_around_it() {
        let text = "Sure.\n<tool_call>\n{\"name\": \"go\", \"arguments\": {\"page\": \"home\"}}\n</tool_call>";
        let (content, calls) = extract_calls(text, ToolFormat::Hermes, &[]);
        assert_eq!(content, "Sure.");
        assert_eq!(
            calls,
            [ToolCall {
                name: "go".into(),
                arguments: r#"{"page":"home"}"#.into()
            }]
        );
    }

    #[test]
    fn extracts_several_calls() {
        let text = "<tool_call>\n{\"name\": \"a\", \"arguments\": {}}\n</tool_call>\n\
                    <tool_call>\n{\"name\": \"b\", \"arguments\": {\"x\": \"1\"}}\n</tool_call>";
        let (content, calls) = extract_calls(text, ToolFormat::Hermes, &[]);
        assert_eq!(content, "");
        let names: Vec<&str> = calls.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(names, ["a", "b"]);
    }

    #[test]
    fn leaves_malformed_or_unclosed_calls_in_the_text() {
        for text in [
            "<tool_call>\n{\"name\": \"a\", \"arguments\": {}\n</tool_call>",
            "<tool_call>{\"name\": 3, \"arguments\": {}}</tool_call>",
            "<tool_call>{\"name\": \"a\", \"arguments\": \"{}\"}</tool_call>",
            "<tool_call>[]</tool_call>",
            "<tool_call>\n{\"name\": \"a\", \"arguments\": {}}",
            "</tool_call><tool_call>",
        ] {
            let (content, calls) = extract_calls(text, ToolFormat::Hermes, &[]);
            assert!(calls.is_empty(), "{text}");
            assert_eq!(content, text.trim(), "{text}");
        }
        // A good call after a bad one is still found.
        let (content, calls) = extract_calls(
            "<tool_call>oops</tool_call><tool_call>{\"name\": \"a\", \"arguments\": {}}</tool_call>",
            ToolFormat::Hermes,
            &[],
        );
        assert_eq!(
            (content.as_str(), calls.len()),
            ("<tool_call>oops</tool_call>", 1)
        );
    }

    fn convert() -> Value {
        json!([{"type": "function", "function": {
            "name": "convert",
            "parameters": {
                "type": "object",
                "properties": {
                    "amount": {"type": "number"},
                    "places": {"type": "integer"},
                    "to": {"type": "string"}
                },
                "required": ["amount", "places", "to"],
                "additionalProperties": false
            }
        }}])
    }

    #[test]
    fn parses_and_renders_number_and_integer_parameters() {
        let t = &parse_tools(&convert()).unwrap()[0];
        let kinds: Vec<Kind> = t.params.iter().map(|p| p.kind).collect();
        assert_eq!(kinds, [Kind::Number, Kind::Integer, Kind::String]);
        assert_eq!(
            t.to_json(),
            r#"{"type": "function", "function": {"name": "convert", "parameters": {"type": "object", "properties": {"amount": {"type": "number"}, "places": {"type": "integer"}, "to": {"type": "string"}}, "required": ["amount", "places", "to"], "additionalProperties": false}}}"#
        );
    }

    #[test]
    fn grammar_holds_numbers_and_integers_to_json_numbers() {
        let g = Grammar::new(&parse_tools(&convert()).unwrap());
        let call = |amount: &str, places: &str| {
            format!(
                "{{\"name\": \"convert\", \"arguments\": {{\"amount\": {amount}, \"places\": {places}, \"to\": \"TZS\"}}}}"
            )
        };
        for (amount, places) in [
            ("100", "2"),
            ("0", "0"),
            ("-3.25", "-1"),
            ("1.5e3", "10"),
            ("2E-7", "0"),
            ("0.5", "12"),
            ("-1.5e99", "-123456789012345678"),
            ("-0.0", "0"),
        ] {
            assert!(accepts(&g, &call(amount, places)), "{amount} {places}");
        }
        // The number may end the arguments, with no space before `}`, or come before a key.
        assert!(accepts(
            &g,
            "{\"name\":\"convert\",\"arguments\":{\"to\":\"EUR\",\"places\":3,\"amount\":7}}"
        ));
        for (amount, places) in [
            ("\"100\"", "2"),
            ("01", "2"),
            ("1.", "2"),
            (".5", "2"),
            ("-", "2"),
            ("1e", "2"),
            ("1e+", "2"),
            ("+1", "2"),
            ("1", "2.0"),
            ("1", "1e2"),
            ("1", "\"2\""),
            ("NaN", "2"),
            ("1 ", "2"),
            ("1e100", "2"),
            ("1", "-0"),
            ("1", "1234567890123456789"),
        ] {
            assert!(!accepts(&g, &call(amount, places)), "{amount} {places}");
        }
    }

    #[test]
    fn spark_values_are_numbers_where_the_schema_says_so() {
        let tools = parse_tools(&convert()).unwrap();
        let call = parse_call(
            "convert<arg_key>amount</arg_key><arg_value>12.5</arg_value><arg_key>places</arg_key>\
             <arg_value>2.5</arg_value><arg_key>to</arg_key><arg_value>7</arg_value>",
            ToolFormat::Spark,
            &tools,
        )
        .unwrap();
        // places isn't an integer as written, and to is a string whatever it holds.
        assert_eq!(call.arguments, r#"{"amount":12.5,"places":"2.5","to":"7"}"#);
    }

    fn tools2() -> Vec<Tool> {
        let mut t = parse_tools(&example()).unwrap();
        t.extend(
            parse_tools(&json!([{"type": "function", "function": {"name": "go_back",
            "parameters": {"type": "object", "properties": {}, "required": [], "additionalProperties": false}}}]))
            .unwrap(),
        );
        t
    }

    /// Walks `text` through the grammar from the start of a call.
    fn accepts(g: &Grammar, text: &str) -> bool {
        let mut s = St::Start;
        for &b in text.as_bytes() {
            match g.step(s, b) {
                Some(n) => s = n,
                None => return false,
            }
        }
        matches!(s, St::End | St::EndNl)
    }

    #[test]
    fn grammar_accepts_calls_in_any_key_order_and_spacing() {
        let g = Grammar::new(&tools2());
        for text in [
            "\n{\"name\": \"fill_field\", \"arguments\": {\"form_id\": \"loan_application\", \"field_id\": \"amount\", \"value\": \"500000\"}}\n",
            "{\"name\":\"fill_field\",\"arguments\":{\"value\":\"Asha \\\"A\\\" Juma \\u00e9 ü\",\"field_id\":\"full_name\",\"form_id\":\"loan_application\"}}",
            "{\"name\": \"go_back\", \"arguments\": {}}",
        ] {
            assert!(accepts(&g, text), "{text}");
        }
    }

    #[test]
    fn grammar_rejects_unknown_names_keys_values_and_missing_or_repeated_keys() {
        let g = Grammar::new(&tools2());
        for text in [
            "{\"name\": \"delete_all\", \"arguments\": {}}",
            "{\"name\": \"go_back\", \"arguments\": {\"x\": \"1\"}}",
            "{\"name\": \"fill_field\", \"arguments\": {\"form_id\": \"other\", \"field_id\": \"amount\", \"value\": \"1\"}}",
            "{\"name\": \"fill_field\", \"arguments\": {\"form_id\": \"loan_applicationx\", \"field_id\": \"amount\", \"value\": \"1\"}}",
            "{\"name\": \"fill_field\", \"arguments\": {\"form_id\": \"loan_application\", \"value\": \"1\"}}",
            "{\"name\": \"fill_field\", \"arguments\": {\"value\": \"1\", \"value\": \"2\", \"form_id\": \"loan_application\", \"field_id\": \"amount\"}}",
            "{\"name\": \"fill_field\", \"arguments\": {\"form_id\": \"loan_application\", \"field_id\": \"amount\", \"value\": 5}}",
            "{\"name\": \"fill_field\", \"arguments\": {\"form_id\": \"loan_application\", \"field_id\": \"amount\", \"value\": \"a\nb\"}}",
            "{\"name\": \"go_back\", \"arguments\": {}, \"extra\": 1}",
            "{\"name\": \"go_back\"}",
        ] {
            assert!(!accepts(&g, text), "{text}");
        }
    }

    /// A vocabulary of every byte plus multi-byte tokens that straddle the literals' boundaries
    /// or spell what the schema forbids, and the two call tokens.
    fn vocab() -> (Vec<Vec<u8>>, u32, u32) {
        let mut v: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
        for t in [
            "{\"",
            "name",
            "\":",
            " \"",
            "fill",
            "_field",
            "fill_field\"",
            "\", \"",
            "arguments",
            "\": {\"",
            "form_id",
            "field",
            "_id",
            "\": \"",
            "loan",
            "_app",
            "loan_application\"",
            "lication\", \"",
            "amount\"",
            "full_name",
            "phone\"}",
            "value",
            "Asha",
            " Juma",
            "\"}}",
            "\"}}\n",
            "}}",
            "\"delete_all\"",
            "evil",
            "\"evil\": \"",
            "other\"",
            "\", \"value\": \"x",
            "go_back",
            "{}}",
            "\": {}}",
            "\\u00",
            "\\\"",
            "convert",
            "\"amount\": ",
            "places",
            "100",
            "12.5",
            "-0",
            "\"100\"",
            "01",
            "1.",
            ".5",
            "e+",
            "3,",
            "7}}",
        ] {
            v.push(t.as_bytes().to_vec());
        }
        v.push(Vec::new()); // a stop token
        v.push(Vec::new()); // <tool_call>
        v.push(Vec::new()); // </tool_call>
        let n = v.len() as u32;
        (v, n - 2, n - 1)
    }

    /// The longest token at each point, as a stand-in tokenizer over [`vocab`].
    fn greedy(bytes: &[Vec<u8>], text: &str) -> Vec<u32> {
        let mut rest = text.as_bytes();
        let mut ids = Vec::new();
        while !rest.is_empty() {
            let (id, len) = (0..bytes.len())
                .filter(|&i| !bytes[i].is_empty() && rest.starts_with(&bytes[i]))
                .map(|i| (i as u32, bytes[i].len()))
                .max_by_key(|&(_, len)| len)
                .unwrap();
            ids.push(id);
            rest = &rest[len..];
        }
        ids
    }

    fn feed(c: &mut Constraint, text: &str) {
        for b in text.bytes() {
            c.advance(b as u32);
        }
    }

    #[test]
    fn forced_text_runs_to_the_next_choice() {
        let g = Grammar::new(&tools2());
        let (bytes, open, close) = vocab();
        let t = TokenTable::from_bytes(bytes, Some(open), Some(close));
        let mut c = Constraint::new(&g, &t);
        assert_eq!(c.forced(), (Vec::new(), false));
        c.advance(open);
        // Two functions: the name is the model's choice.
        assert_eq!(c.forced(), (b"\n{\"name\": \"".to_vec(), false));
        feed(&mut c, "\n{\"name\": \"f");
        // form_id and field_id share an `f`, value doesn't.
        assert_eq!(c.forced().0, b"ill_field\", \"arguments\": {\"");
        feed(&mut c, "ill_field\", \"arguments\": {\"fo");
        // A one-value enum and the comma are forced; field_id or value is a choice.
        assert_eq!(c.forced().0, b"rm_id\": \"loan_application\", \"");
        feed(&mut c, "rm_id\":\"loan_application\",\"value\":\"5\",\"fi");
        assert_eq!(c.forced().0, b"eld_id\": \"");
        feed(&mut c, "eld_id\": \"amount\"");
        assert_eq!(c.forced(), (b"}}\n".to_vec(), true));
        // Inside a free string nothing is forced.
        let mut c = Constraint::new(&g, &t);
        c.advance(open);
        feed(
            &mut c,
            "{\"name\": \"fill_field\", \"arguments\": {\"value\": \"",
        );
        assert_eq!(c.forced(), (Vec::new(), false));
    }

    #[test]
    fn jump_leaves_the_last_forced_token_to_the_model_except_before_the_close() {
        let g = Grammar::new(&tools2());
        let (bytes, open, close) = vocab();
        let t = TokenTable::from_bytes(bytes.clone(), Some(open), Some(close));
        let text = |ids: &[u32]| -> String {
            ids.iter()
                .map(|&i| String::from_utf8_lossy(&bytes[i as usize]).into_owned())
                .collect()
        };
        let mut c = Constraint::new(&g, &t);
        c.advance(open);
        let ids = c.jump(|s| greedy(&bytes, s), usize::MAX);
        // `\n`, `{"`, `name`, then `": "` is left.
        assert_eq!(text(&ids), "\n{\"name");
        assert_eq!(c.forced().0, b"\": \"");
        // At most `room` tokens, and the constraint advanced past only those.
        let mut c = Constraint::new(&g, &t);
        c.advance(open);
        assert_eq!(text(&c.jump(|s| greedy(&bytes, s), 2)), "\n{\"");
        assert_eq!(c.forced().0, b"name\": \"");
        // The end of a call: everything up to and including `</tool_call>`.
        feed(&mut c, "name\": \"go_back\", \"arguments\": {");
        let ids = c.jump(|s| greedy(&bytes, s), usize::MAX);
        assert_eq!(ids.last(), Some(&close));
        assert_eq!(text(&ids[..ids.len() - 1]), "}}\n");
        assert!(!c.in_call());
        // A tokenizer that doesn't give back the same bytes is not used.
        let mut c = Constraint::new(&g, &t);
        c.advance(open);
        assert!(
            c.jump(|s| greedy(&bytes, &format!(" {s}")), usize::MAX)
                .is_empty()
        );
        assert_eq!(c.forced().0, b"\n{\"name\": \"");
    }

    /// Generates with the constraint and `pick` choosing among the logits it leaves, from
    /// `<tool_call>` until `</tool_call>` or `steps` tokens, jumping over forced text if `jump`.
    /// Returns the call's text if it closed.
    fn run(
        g: &Grammar,
        t: &TokenTable,
        steps: usize,
        jump: bool,
        mut pick: impl FnMut(&[f32]) -> u32,
    ) -> Option<String> {
        let (bytes, open, close) = vocab();
        let mut c = Constraint::new(g, t);
        c.advance(open);
        let mut out = Vec::new();
        for _ in 0..steps {
            let mut logits = vec![0.0f32; bytes.len()];
            c.mask(&mut logits);
            assert!(
                logits.iter().any(|l| l.is_finite()),
                "dead end after {:?}",
                String::from_utf8_lossy(&out)
            );
            let id = pick(&logits);
            assert!(logits[id as usize].is_finite(), "picked a masked token");
            if id == close {
                c.advance(id);
                assert!(!c.in_call());
                return Some(String::from_utf8(out).expect("utf-8"));
            }
            out.extend(&bytes[id as usize]);
            c.advance(id);
            assert!(c.in_call());
            if jump {
                for id in c.jump(|s| greedy(&bytes, s), usize::MAX) {
                    if id == close {
                        assert!(!c.in_call());
                        return Some(String::from_utf8(out).expect("utf-8"));
                    }
                    out.extend(&bytes[id as usize]);
                }
            }
        }
        None
    }

    /// The call parsed back and checked against the schemas, independently of the grammar.
    fn check_call(tools: &[Tool], text: &str) {
        let v: Value = serde_json::from_str(text.trim()).unwrap_or_else(|e| panic!("{e}: {text}"));
        let m = v.as_object().unwrap();
        assert_eq!(m.len(), 2, "{text}");
        let tool = tools
            .iter()
            .find(|t| v["name"] == t.name.as_str())
            .unwrap_or_else(|| panic!("{text}"));
        let args = v["arguments"].as_object().unwrap();
        let known = |k: &String| tool.params.iter().any(|p| &p.name == k);
        assert!(args.keys().all(known), "{text}");
        for p in &tool.params {
            let Some(a) = args.get(&p.name) else {
                assert!(!p.required, "{text}");
                continue;
            };
            match p.kind {
                Kind::Number => assert!(a.is_number(), "{text}"),
                Kind::Integer => assert!(a.is_i64() || a.is_u64(), "{text}"),
                Kind::Boolean => assert!(a.is_boolean(), "{text}"),
                Kind::String => {
                    let a = a.as_str().unwrap_or_else(|| panic!("{text}"));
                    if let Some(values) = &p.values {
                        assert!(values.iter().any(|v| v == a), "{text}");
                    }
                }
            }
        }
    }

    #[test]
    fn random_and_adversarial_logits_only_produce_valid_calls() {
        // String parameters, then numbers and integers, then some that may be left out.
        for tools in [
            tools2(),
            parse_tools(&convert()).unwrap(),
            parse_tools(&optional_tools()).unwrap(),
        ] {
            random_calls(&tools);
        }
    }

    fn random_calls(tools: &[Tool]) {
        let g = Grammar::new(tools);
        let (bytes, open, close) = vocab();
        let t = TokenTable::from_bytes(bytes.clone(), Some(open), Some(close));
        let mut closed = 0;
        for seed in 1..=600u64 {
            let jump = seed > 300;
            let mut r = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            // Random scores, the forbidden tokens far ahead of the rest, the close token and
            // closing quotes favoured often enough that strings end.
            let text = run(&g, &t, 400, jump, |logits| {
                let mut best = (f32::NEG_INFINITY, 0);
                for (i, &l) in logits.iter().enumerate() {
                    r ^= r << 13;
                    r ^= r >> 7;
                    r ^= r << 17;
                    let tok = &bytes[i];
                    let forbidden = [
                        &b"\"delete_all\""[..],
                        b"evil",
                        b"\"evil\": \"",
                        b"other\"",
                        b"\", \"value\": \"x",
                        // A number quoted: never valid. (`01`, `1.` and `e+` aren't favoured, being
                        // valid inside a number, where they would make it endless.)
                        b"\"100\"",
                    ];
                    let bias = if forbidden.contains(&tok.as_slice()) {
                        100.0
                    } else if i as u32 == close || tok.contains(&b'"') {
                        2.0
                    } else {
                        0.0
                    };
                    let score = l + bias + (r % 1000) as f32 / 1000.0;
                    if score > best.0 {
                        best = (score, i as u32);
                    }
                }
                best.1
            });
            if let Some(text) = text {
                check_call(tools, &text);
                closed += 1;
            }
        }
        assert!(closed > 500, "only {closed} calls closed");
    }

    #[test]
    fn outside_a_call_nothing_is_masked() {
        let g = Grammar::new(&tools2());
        let (bytes, open, close) = vocab();
        let t = TokenTable::from_bytes(bytes.clone(), Some(open), Some(close));
        let mut c = Constraint::new(&g, &t);
        let mut logits = vec![1.0f32; bytes.len()];
        c.mask(&mut logits);
        assert!(logits.iter().all(|&l| l == 1.0));
        c.advance(b'x' as u32);
        assert!(!c.in_call());
        c.advance(open);
        assert!(c.in_call());
        c.mask(&mut logits);
        // In a call: only a newline or `{` (and the tokens starting `{"`) may come first.
        let allowed: Vec<&[u8]> = (0..bytes.len())
            .filter(|&i| logits[i].is_finite())
            .map(|i| bytes[i].as_slice())
            .collect();
        assert!(
            allowed.iter().all(|b| b[0] == b'\n' || b[0] == b'{'),
            "{allowed:?}"
        );
        assert!(!allowed.is_empty());
    }

    #[test]
    fn a_boolean_is_true_or_false_unquoted() {
        let tools = parse_tools(&json!([{"type": "function", "function": {
            "name": "list", "parameters": {"type": "object",
                "properties": {"all": {"type": "boolean"}}, "required": ["all"],
                "additionalProperties": false}
        }}]))
        .unwrap();
        assert!(tools[0].to_json().contains(r#""all": {"type": "boolean"}"#));
        let g = Grammar::new(&tools);
        let ok = |v: &str| {
            accepts(
                &g,
                &format!(r#"{{"name": "list", "arguments": {{"all": {v}}}}}"#),
            )
        };
        assert!(ok("true") && ok("false"));
        for v in ["\"true\"", "True", "1", "null", "tru"] {
            assert!(!ok(v), "{v}");
        }
        assert_eq!(spark_value("true", Some(Kind::Boolean)), json!(true));
        assert_eq!(spark_value("yes", Some(Kind::Boolean)), json!("yes"));
    }

    /// A vocabulary that writes the call's tags as text, with tokens that run across their ends.
    fn spelled() -> Vec<Vec<u8>> {
        let (mut bytes, ..) = vocab();
        for t in [
            "<tool",
            "_call",
            ">\n",
            ">{\"",
            ">oops",
            "}}\n</",
            "call>\n",
            "</tool_call>",
        ] {
            bytes.push(t.into());
        }
        bytes
    }

    #[test]
    fn a_spelled_out_tag_starts_and_ends_the_constraint() {
        let g = Grammar::new(&tools2());
        let bytes = spelled();
        let t = TokenTable::from_bytes(bytes.clone(), None, None);
        let id = |s: &str| bytes.iter().position(|b| b == s.as_bytes()).unwrap();
        let mut c = Constraint::new(&g, &t);
        feed(&mut c, "Sawa. <tool_call");
        assert!(!c.in_call());
        // Any token may follow but one that ends the tag and goes on as no call does.
        let mut l = vec![1.0f32; bytes.len()];
        c.mask(&mut l);
        let masked: Vec<usize> = (0..l.len()).filter(|&i| !l[i].is_finite()).collect();
        assert_eq!(masked, [id(">oops")]);
        c.advance(id(">{\"") as u32);
        assert!(c.in_call());
        assert_eq!(c.forced().0, b"name\": \"");
        // An unknown name can't be written.
        feed(&mut c, "name\": \"");
        let mut l = vec![1.0f32; bytes.len()];
        c.mask(&mut l);
        assert!(!l[b'z' as usize].is_finite() && l[b'g' as usize].is_finite());
        feed(&mut c, "go_back\", \"arguments\": {}");
        // The end is forced but for its last token, and what follows is free again.
        let ids = c.jump(|s| greedy(&bytes, s), usize::MAX);
        assert!(!ids.is_empty() && c.in_call());
        let mut rest = c.forced().0;
        while c.in_call() {
            c.advance(rest.remove(0) as u32);
        }
        assert!(rest.is_empty());
        feed(&mut c, "\n<tool_call>");
        assert!(c.in_call(), "a second call is held too");
    }

    #[test]
    fn random_spelled_out_calls_always_fit_the_tools() {
        let tools = tools2();
        let g = Grammar::new(&tools);
        let bytes = spelled();
        let t = TokenTable::from_bytes(bytes.clone(), None, None);
        let (mut seed, mut closed) = (1u64, 0);
        for round in 0..400 {
            let mut c = Constraint::new(&g, &t);
            feed(&mut c, "<tool_call>");
            let mut out = b"<tool_call>".to_vec();
            for _ in 0..300 {
                let mut l = vec![0.0f32; bytes.len()];
                c.mask(&mut l);
                // Whole characters only: a lone byte of one isn't text.
                let ok: Vec<usize> = (0..l.len())
                    .filter(|&i| l[i].is_finite() && bytes[i].is_ascii())
                    .collect();
                assert!(
                    !ok.is_empty(),
                    "dead end: {}",
                    String::from_utf8_lossy(&out)
                );
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let pick = ok[(seed >> 33) as usize % ok.len()];
                out.extend(&bytes[pick]);
                c.advance(pick as u32);
                if c.in_call() && round % 2 == 0 {
                    for id in c.jump(|s| greedy(&bytes, s), usize::MAX) {
                        out.extend(&bytes[id as usize]);
                    }
                }
                if !c.in_call() {
                    break;
                }
            }
            if !c.in_call() {
                let text = String::from_utf8(out).unwrap();
                let body = text.strip_prefix(CALL_OPEN).unwrap();
                // The last one: a string value may hold the tag too.
                check_call(&tools, body.rsplit_once(CALL_CLOSE).unwrap().0);
                closed += 1;
            }
        }
        assert!(closed > 100, "only {closed} calls closed");
    }

    #[test]
    fn spark_calls_parse_and_malformed_ones_stay_text() {
        let text = "Sawa.<tool_call>fill_field<arg_key>field_id</arg_key><arg_value>amount</arg_value>\n\
                    <arg_key>value</arg_key><arg_value>500000</arg_value></tool_call>\
                    <tool_call>submit_form</tool_call>";
        let (content, calls) = extract_calls(text, ToolFormat::Spark, &[]);
        assert_eq!(content, "Sawa.");
        assert_eq!(
            calls,
            [
                ToolCall {
                    name: "fill_field".into(),
                    arguments: r#"{"field_id":"amount","value":"500000"}"#.into(),
                },
                ToolCall {
                    name: "submit_form".into(),
                    arguments: "{}".into(),
                },
            ]
        );
        for bad in [
            "fill_field<arg_key>a</arg_key>",
            "fill_field<arg_key>a</arg_key><arg_value>1</arg_value><arg_key>a</arg_key><arg_value>2</arg_value>",
            "fill field",
            "<arg_key>a</arg_key><arg_value>1</arg_value>",
            "x<arg_value>1</arg_value>",
        ] {
            assert_eq!(parse_call(bad, ToolFormat::Spark, &[]), None, "{bad}");
        }
        // Not JSON's format, nor JSON in Spark's.
        assert_eq!(
            parse_call(r#"{"name": "a", "arguments": {}}"#, ToolFormat::Spark, &[]),
            None
        );
        assert_eq!(parse_call("a", ToolFormat::Hermes, &[]), None);
    }

    fn agent_tools() -> Vec<Tool> {
        parse_any_tools(&json!([{"type": "function", "function": {
            "name": "edit",
            "description": "Edit a file",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "new": {"type": "string", "description": "é"},
                    "all": {"type": "boolean"},
                    "limit": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
                    "todos": {"type": "array", "items": {"type": "object"}},
                    "note": {"type": ["string", "null"]}
                },
                "required": ["path"]
            }
        }}]))
        .unwrap()
    }

    fn qwen4_args(params: &[(&str, &str)]) -> Option<Value> {
        let mut body = String::from("\n<function=edit>\n");
        for (k, v) in params {
            body += &format!("<parameter={k}>\n{v}\n</parameter>\n");
        }
        body += "</function>\n";
        let call = parse_call(&body, ToolFormat::Qwen4, &agent_tools())?;
        assert_eq!(call.name, "edit");
        Some(serde_json::from_str(&call.arguments).unwrap())
    }

    #[test]
    fn any_schema_renders_as_sent_with_python_separators() {
        assert!(agent_tools()[0].to_json().starts_with(
            r#"{"type": "function", "function": {"name": "edit", "description": "Edit a file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "new": {"type": "string", "description": "é"}"#
        ));
    }

    #[test]
    fn qwen4_values_take_the_types_their_schemas_name() {
        assert_eq!(
            qwen4_args(&[
                ("path", "123"),
                ("all", "true"),
                ("limit", "20"),
                ("todos", r#"[{"id": 1}]"#),
                ("note", "7"),
            ]),
            Some(
                json!({"path": "123", "all": true, "limit": 20, "todos": [{"id": 1}], "note": "7"})
            )
        );
        assert_eq!(
            qwen4_args(&[("limit", "many"), ("note", "null")]),
            Some(json!({"limit": "many", "note": null}))
        );
        assert_eq!(qwen4_args(&[]), Some(json!({})));
    }

    #[test]
    fn qwen4_strings_keep_their_whitespace_and_tags() {
        let code = "\n    a </parameter> b\n</tool_call>\n<tool_call>\n\"x\"\n";
        assert_eq!(
            qwen4_args(&[("new", code), ("path", "")]),
            Some(json!({"new": code, "path": ""}))
        );
        let text = format!(
            "Ok<tool_call>\n<function=edit>\n<parameter=new>\n{code}\n</parameter>\n</function>\n</tool_call>"
        );
        let (content, calls) = extract_calls(&text, ToolFormat::Qwen4, &agent_tools());
        assert_eq!((content.as_str(), calls.len()), ("Ok", 1));
    }

    #[test]
    fn qwen4_rejects_malformed_calls() {
        assert_eq!(qwen4_args(&[("path", "a"), ("path", "b")]), None);
        for bad in [
            "<function=edit>",
            "<function=a b></function>",
            "<function=edit><parameter=path>a</function>",
            "<function=edit>path</function>",
            r#"{"name": "edit", "arguments": {}}"#,
        ] {
            assert_eq!(parse_call(bad, ToolFormat::Qwen4, &[]), None, "{bad}");
        }
    }
}
