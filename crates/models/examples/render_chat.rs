//! Debug aid: prints the chat prompt rendered for each conversation of a JSON file, as a JSON array.
//! usage: render_chat <model.gguf> <conversations.json>
//! A conversation is `{"messages": [...], "tools": [...], "enable_thinking": bool}`, the last two
//! optional; messages are OpenAI's, but with each call's arguments as an object.

use rli_models::{Message, PastCall, RenderOpts, tools};
use serde_json::Value;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let e = rli_models::Engine::load(&a[1]).expect("load model");
    let conversations: Vec<Value> =
        serde_json::from_str(&std::fs::read_to_string(&a[2]).expect("read")).expect("json");
    let text = |m: &Value, k: &str| m[k].as_str().map(str::to_owned);
    let call = |c: &Value| PastCall {
        id: text(c, "id").expect("call id"),
        name: text(&c["function"], "name").expect("function name"),
        arguments: c["function"]["arguments"]
            .as_object()
            .expect("arguments object")
            .clone(),
    };
    let message = |m: &Value| Message {
        role: text(m, "role").expect("role"),
        content: text(m, "content").expect("content"),
        reasoning: text(m, "reasoning_content"),
        tool_calls: m["tool_calls"]
            .as_array()
            .into_iter()
            .flatten()
            .map(call)
            .collect(),
        tool_call_id: text(m, "tool_call_id"),
    };
    let rendered: Vec<String> = conversations
        .iter()
        .map(|c| {
            let msgs: Vec<_> = c["messages"]
                .as_array()
                .expect("messages")
                .iter()
                .map(message)
                .collect();
            let opts = RenderOpts {
                tools: c
                    .get("tools")
                    .map_or_else(Vec::new, |t| tools::parse_any_tools(t).expect("tools")),
                no_think: c["enable_thinking"] == false,
            };
            e.render_chat(&msgs, &opts).text
        })
        .collect();
    println!("{}", serde_json::to_string(&rendered).expect("json"));
}
