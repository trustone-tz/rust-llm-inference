//! `--tool-examples`: a few example exchanges put before a conversation that offers `read` or `write`.
//! Novaki calls no tool for a short request unless it has seen some calls first
//! (docs/novaki-tool-training.md), and coding agents such as opencode have no setting for that.

use rli_models::tools::Tool;
use serde_json::{Value, json};

/// A call: tool, arguments, result.
type Call = Option<(&'static str, Value, &'static str)>;

/// A request, the call it needs if any, and the reply.
fn examples() -> [(&'static str, Call, &'static str); 7] {
    let write = |path: &str, content: &str, result| {
        Some(("write", json!({"path": path, "content": content}), result))
    };
    let read = |path: &str, result| Some(("read", json!({"path": path}), result));
    [
        (
            "Create notes.txt that says buy milk",
            write(
                "notes.txt",
                "buy milk",
                "Created file successfully: notes.txt",
            ),
            "I created notes.txt.",
        ),
        (
            "What is a variable?",
            None,
            "A variable is a name for a value.",
        ),
        (
            "What colour is set in theme.json?",
            read("theme.json", r#"1: {"colour": "green", "size": 12}"#),
            "The colour in theme.json is green.",
        ),
        (
            "Write a file double.py with a function that doubles a number",
            write(
                "double.py",
                "def double(x):\n    return x * 2\n",
                "Created file successfully: double.py",
            ),
            "I created double.py with the function double(x).",
        ),
        (
            "Delete old.txt",
            None,
            "I can't delete files. You can run: rm old.txt",
        ),
        (
            "Fungua faili orodha.txt",
            read("orodha.txt", "1: mchele\n2: sukari"),
            "Faili orodha.txt lina: mchele, sukari.",
        ),
        ("Thanks!", None, "You're welcome."),
    ]
}

/// The examples as messages. Those whose tool isn't in `tools`, or takes other arguments, are left
/// out; with none of them left there are no messages, since the rest only show when not to call.
pub fn messages(tools: &[Tool]) -> Vec<Value> {
    let offered = |name: &str, arguments: &Value| {
        let mut names = arguments.as_object().into_iter().flat_map(|a| a.keys());
        tools
            .iter()
            .find(|t| t.name == name)
            .is_some_and(|t| names.all(|n| t.params.iter().any(|p| p.name == *n)))
    };
    let mut out = Vec::new();
    let mut calls = 0;
    for (i, (user, call, reply)) in examples().into_iter().enumerate() {
        if let Some((name, arguments, _)) = &call {
            if !offered(name, arguments) {
                continue;
            }
            calls += 1;
        }
        out.push(json!({"role": "user", "content": user}));
        if let Some((name, arguments, result)) = call {
            let id = format!("example{i}");
            out.push(json!({"role": "assistant", "content": null, "tool_calls": [{"id": id, "type": "function",
                "function": {"name": name, "arguments": arguments.to_string()}}]}));
            out.push(json!({"role": "tool", "tool_call_id": id, "content": result}));
        }
        out.push(json!({"role": "assistant", "content": reply}));
    }
    if calls == 0 { Vec::new() } else { out }
}
