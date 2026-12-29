//! OpenAI-compatible endpoints: `/v1/models`, `/v1/chat/completions`, `/v1/completions`.
//! `/` serves a small chat page for trying a model by hand, and `/app/*` keeps its chats and
//! reply ratings where the server has a store.

use crate::http::{self, Request};
use crate::search::{self, Search};
use crate::store::{Feedback, Rating, Store, Usage, User};
use crate::tool_examples;
use crate::tool_stream::{Delta, ToolStream};
use crate::weather::Weather;
use crate::wiki::{self, Wiki};
use rli_models::tools::{self, Grammar, Tool, ToolFormat};
use rli_models::{
    ChatTemplate, Engine, Finish, GenOutput, GenParams, Message, PastCall, RenderOpts, Routing,
    SamplerConfig, Session,
};
use serde_json::{Value, json};
use std::io::Write;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

pub struct App {
    pub engine: Engine,
    /// The KV caches: a client continuing a conversation reuses its cached prefix.
    pub sessions: Sessions,
    /// A session's context size, so requests can be validated while another one generates.
    pub max_ctx: usize,
    pub auth: Auth,
    pub chat_page: String,
    /// Chats, ratings and usage records; without one the page keeps chats in the browser.
    pub store: Option<Arc<dyn Store>>,
    /// The repetition penalty of a request that doesn't give one (`--repeat-penalty`; 1 is none).
    pub repeat_penalty: f32,
    /// News search, for `/v1/news` and, with `search_first`, before each chat reply.
    pub search: Option<Search>,
    /// `--search`: search for the user's last message before each chat reply, unless the request says
    /// `"search": false`. Off with `--news-tool`, where only the model's own calls search.
    pub search_first: bool,
    /// `--weather-tool`, for `/v1/weather`.
    pub weather: Option<Weather>,
    /// Wikipedia lookup, for `/v1/wiki` and, with `wiki_first`, before each chat reply.
    pub wiki: Option<Wiki>,
    /// `--wiki`: look the user's last message up before each chat reply, as `search_first` does
    /// for the news (never both); `"search": false` in a request skips it too.
    pub wiki_first: bool,
    /// `--tool-examples`: put examples before a request that offers `read` or `write`, unless it says
    /// `"tool_examples": false`.
    pub tool_examples: bool,
    /// Who may read every user's feedback at `/admin`: email addresses in lower case, compared
    /// with a verified Google sign-in's. Empty turns the page off.
    pub admins: Vec<String>,
}

/// KV caches of recent prompts. With two, a chat page's tool decisions, which all start with the
/// same examples, and the replies between them don't evict each other. Each request being answered
/// has one to itself ([`Lease`]); at most `parallel` are, and the others wait.
pub struct Sessions {
    /// Those not in use, least recently used first.
    idle: Mutex<Vec<Session>>,
    returned: Condvar,
    /// How many are idle while `parallel` requests run.
    reserve: usize,
}

/// A request's session, given back when dropped.
struct Lease<'a> {
    from: &'a Sessions,
    session: Option<Session>,
}

impl Lease<'_> {
    fn session(&mut self) -> &mut Session {
        self.session.as_mut().expect("held until dropped")
    }
}

impl Drop for Lease<'_> {
    fn drop(&mut self) {
        self.from.idle().extend(self.session.take());
        self.from.returned.notify_one();
    }
}

impl Sessions {
    /// `n` caches, or `parallel` if that is more.
    pub fn new(engine: &Engine, max_ctx: usize, n: usize, parallel: usize) -> Self {
        let parallel = parallel.max(1);
        let n = n.max(parallel);
        Self {
            idle: Mutex::new((0..n).map(|_| engine.new_session(max_ctx)).collect()),
            returned: Condvar::new(),
            reserve: n - parallel,
        }
    }

    /// A poisoned lock only means a request panicked; `generate` checks a session's prefix, so one
    /// given back by a panic is safe to keep using.
    fn idle(&self) -> MutexGuard<'_, Vec<Session>> {
        self.idle.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Waits until this request may run. Hold the session only around generation.
    fn lease(&self, prompt: &[u32]) -> Lease<'_> {
        let mut idle = self.idle();
        while idle.len() <= self.reserve {
            idle = (self.returned.wait(idle)).unwrap_or_else(|p| p.into_inner());
        }
        let i = Self::pick(&idle, prompt);
        Lease {
            from: self,
            session: Some(idle.remove(i)),
        }
    }

    /// The cache to run `prompt` in: the one sharing the most with it, if that is at least half of
    /// what the cache holds, else the least recently used. (A prompt with only its first lines in
    /// common would throw the rest away.)
    fn pick(idle: &[Session], prompt: &[u32]) -> usize {
        let shared = |s: &Session| {
            s.tokens
                .iter()
                .zip(prompt)
                .take_while(|(a, b)| a == b)
                .count()
        };
        let fits = idle.iter().map(shared).enumerate();
        let fits = fits.filter(|&(i, n)| n > 0 && 2 * n >= idle[i].tokens.len());
        fits.max_by_key(|&(_, n)| n).map_or(0, |(i, _)| i)
    }
}

/// What `/v1/*` and `/app/*` accept as `Authorization: Bearer <credential>`; with nothing set the
/// API is open. The page, `/auth/config` and the health checks are always open.
#[derive(Default)]
pub struct Auth {
    pub api_key: Option<String>,
    /// An OAuth client ID, and the check for a Google ID token issued to it, which gives the
    /// token's user.
    pub google: Option<(String, IdTokenCheck)>,
}

pub type IdTokenCheck = Box<dyn Fn(&str) -> Option<User> + Send + Sync>;

impl Auth {
    /// Who the credential is from, or `None` if it is missing or refused.
    fn user(&self, header: Option<&str>) -> Option<User> {
        let user = |id: &str| User {
            id: id.into(),
            email: None,
        };
        if self.api_key.is_none() && self.google.is_none() {
            return Some(user("anonymous"));
        }
        let token = header.and_then(|h| h.strip_prefix("Bearer "))?;
        if self.api_key.as_deref().is_some_and(|k| same(k, token)) {
            return Some(user("api-key"));
        }
        self.google.as_ref().and_then(|(_, check)| check(token))
    }
}

impl App {
    /// Only a Google sign-in has an email, and the token check takes verified ones only.
    fn is_admin(&self, user: &User) -> bool {
        let email = user.email.as_ref();
        email.is_some_and(|e| self.admins.contains(&e.to_lowercase()))
    }

    /// The size of the grid a reply's `experts` fill; none if the model has no experts or a GPU
    /// chooses them.
    fn expert_grid(&self) -> Option<Value> {
        let (layers, c) = (self.engine.model.traced_layers(), &self.engine.model.cfg);
        (layers > 0)
            .then(|| json!({"layers": layers, "experts": c.n_expert, "used": c.n_expert_used}))
    }

    /// Whether this server has an admin page.
    fn reports(&self) -> bool {
        self.store.is_some() && !self.admins.is_empty()
    }

    /// Fills memory with what requests may need, a little at a time between them: the first
    /// prompt would read it all itself (4 s on a Mac that Qwen4-35B-A3B doesn't fit on).
    pub fn warm(&self) {
        while self.engine.warm() {
            // Else this thread could take the engine again before a request that waits for it.
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
}

/// The addresses in `RLI_ADMIN_EMAILS`, separated by commas.
pub fn admins(list: &str) -> Vec<String> {
    list.split(',')
        .map(|e| e.trim().to_lowercase())
        .filter(|e| !e.is_empty())
        .collect()
}

/// Holds no data itself: it fetches `/app/admin/feedback` with the chat page's sign-in.
const ADMIN_PAGE: &str = include_str!("admin.html");
const CHAT_PAGE: &str = include_str!("chat.html");

/// The chat page under its own name, or under the brand in `dir`: `name.txt`, `logo.svg` and
/// `icon.svg`, and optionally `preview.txt` (a notice that makes the page a preview, which also
/// asks for a short survey) and `tasks.json` (`[{"title", "prompt"}]`, tasks for testers in place
/// of the starters; `[]` for no suggestions at all). The operator's files are trusted: the logo is inlined as markup. The notice
/// and tasks reach the page as JSON and are shown as text.
pub fn chat_page(dir: Option<&str>) -> Result<String, String> {
    let Some(dir) = dir else {
        return Ok(fill_page("rli", "rli", "", &json!({})));
    };
    let read = |file| {
        let path = std::path::Path::new(dir).join(file);
        std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))
    };
    let name = read("name.txt")?
        .trim()
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('"', "&quot;");
    let icon: String = read("icon.svg")?
        .bytes()
        .map(|b| match b {
            b if b.is_ascii_alphanumeric() => (b as char).to_string(),
            b => format!("%{b:02X}"),
        })
        .collect();
    let icon =
        format!(r#"<link rel="icon" type="image/svg+xml" href="data:image/svg+xml,{icon}">"#);
    let optional = |file| {
        let path = std::path::Path::new(dir).join(file);
        match std::fs::read_to_string(&path) {
            Ok(text) => Ok(Some(text)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(format!("{}: {e}", path.display())),
        }
    };
    let mut brand = json!({});
    if let Some(text) = optional("preview.txt")? {
        brand["preview"] = json!(text.trim());
    }
    if let Some(text) = optional("tasks.json")? {
        let tasks: Value = serde_json::from_str(&text).map_err(|e| format!("tasks.json: {e}"))?;
        let valid = tasks.as_array().is_some_and(|a| {
            a.len() <= MAX_TASKS
                && a.iter()
                    .all(|t| t["title"].is_string() && t["prompt"].is_string())
        });
        if !valid {
            return Err(format!(
                "tasks.json: at most {MAX_TASKS} tasks, each with a `title` and a `prompt`"
            ));
        }
        brand["tasks"] = tasks;
    }
    Ok(fill_page(&name, &read("logo.svg")?, &icon, &brand))
}

const MAX_TASKS: usize = 12;

/// `brand` goes into a JSON script element, where only `<` could end it early.
fn fill_page(name: &str, logo: &str, icon: &str, brand: &Value) -> String {
    CHAT_PAGE
        .replace("@@NAME@@", name)
        .replace("@@LOGO@@", logo)
        .replace("@@ICON@@", icon)
        .replace("@@BRAND@@", &brand.to_string().replace('<', "\\u003c"))
}

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

/// Roles are written into the prompt as they are, so only known ones are accepted.
const ROLES: [&str; 6] = [
    "system",
    "developer",
    "user",
    "assistant",
    "tool",
    "function",
];

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

pub fn error_body(msg: &str) -> Vec<u8> {
    json!({"error": {"message": msg, "type": "invalid_request_error", "param": null, "code": null}})
        .to_string()
        .into_bytes()
}

/// Bounds the matching work per token, which grows with these. OpenAI allows 4 stops, but some
/// local clients send more.
const MAX_STOPS: usize = 16;
const MAX_STOP_BYTES: usize = 256;

/// `stop`: absent, null, a string or an array of strings.
fn parse_stop(req: &Value) -> Result<Vec<String>, String> {
    let values = match req.get("stop") {
        None | Some(Value::Null) => &[][..],
        Some(Value::Array(a)) => a.as_slice(),
        Some(v) => std::slice::from_ref(v),
    };
    if values.len() > MAX_STOPS {
        return Err(format!("`stop` allows at most {MAX_STOPS} strings"));
    }
    values
        .iter()
        .map(|v| match v.as_str() {
            Some(s) if !s.is_empty() && s.len() <= MAX_STOP_BYTES => Ok(s.to_owned()),
            _ => Err(format!(
                "`stop` must be strings of 1 to {MAX_STOP_BYTES} bytes"
            )),
        })
        .collect()
}

/// A field that is absent or null, or else must be a number. A value of the wrong type is an
/// error, not the default: `"max_tokens": "100"` must not mean the whole context.
fn number(req: &Value, k: &str) -> Result<Option<f64>, String> {
    match req.get(k) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_f64()
            .map(Some)
            .ok_or(format!("`{k}` must be a number")),
    }
}

fn whole(req: &Value, k: &str) -> Result<Option<u64>, String> {
    match req.get(k) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_u64()
            .map(Some)
            .ok_or(format!("`{k}` must be a non-negative integer")),
    }
}

fn boolean(req: &Value, k: &str) -> Result<bool, String> {
    match req.get(k) {
        None | Some(Value::Null) => Ok(false),
        Some(v) => v.as_bool().ok_or(format!("`{k}` must be a boolean")),
    }
}

/// The temperature of a request that doesn't give one, as the chat page's. OpenAI's is 1, where a
/// small model wanders.
const TEMPERATURE: f64 = 0.3;

/// Sampling parameters: `TEMPERATURE`, OpenAI's other defaults (top_p 1), and the server's repetition
/// penalty, `penalty`. `top_k`, `repeat_penalty` and `seed` are accepted as extensions.
pub fn gen_params(req: &Value, room: usize, penalty: f32) -> Result<GenParams, String> {
    let max_tokens = match whole(req, "max_completion_tokens")? {
        Some(n) => Some(n),
        None => whole(req, "max_tokens")?,
    };
    let max_tokens = match max_tokens {
        Some(0) => return Err("`max_tokens` must be at least 1".into()),
        Some(n) => usize::try_from(n).unwrap_or(usize::MAX).min(room),
        None => room,
    };
    if whole(req, "n")?.is_some_and(|n| n != 1) {
        return Err("`n` must be 1".into());
    }
    let temperature = number(req, "temperature")?.unwrap_or(TEMPERATURE) as f32;
    if !(0.0..=2.0).contains(&temperature) {
        return Err("temperature must be between 0 and 2".into());
    }
    let top_p = number(req, "top_p")?.unwrap_or(1.0) as f32;
    if !(0.0..=1.0).contains(&top_p) {
        return Err("top_p must be between 0 and 1".into());
    }
    // 0 makes every penalized logit infinite, and the sampler NaN.
    let repeat_penalty = number(req, "repeat_penalty")?.map_or(penalty, |p| p as f32);
    if !(repeat_penalty.is_finite() && repeat_penalty > 0.0) {
        return Err("repeat_penalty must be a positive number".into());
    }
    Ok(GenParams {
        stop: parse_stop(req)?,
        max_tokens,
        sampler: SamplerConfig {
            temperature,
            top_p,
            top_k: whole(req, "top_k")?.map_or(0, |k| usize::try_from(k).unwrap_or(usize::MAX)),
            repeat_penalty,
            repeat_last_n: 64,
            seed: whole(req, "seed")?
                .unwrap_or_else(|| NEXT_ID.fetch_add(1, Ordering::Relaxed) ^ now()),
        },
        tools: None,
        trace: boolean(req, "experts")?,
    })
}

/// Whether the model's chat format takes past calls and their results back: Qwen4's and
/// minimal-llm's do.
fn replays_tools(engine: &Engine) -> bool {
    engine.chat_defaults.tools == Some(ToolFormat::Qwen4) || engine.template == ChatTemplate::Hybrid
}

/// The request's tools, if it has any and `tool_choice` lets the model call them. `None` when it
/// has none; `Some(empty)` for `tool_choice: "none"`, which keeps the request a tools request
/// (thinking stays off) but shows the model no tools.
pub fn parse_tool_request(req: &Value, engine: &Engine) -> Result<Option<Vec<Tool>>, String> {
    let Some(v) = req.get("tools").filter(|v| !v.is_null()) else {
        if req
            .get("tool_choice")
            .is_some_and(|c| !c.is_null() && c != "none" && c != "auto")
        {
            return Err("`tool_choice` needs `tools`".into());
        }
        return Ok(None);
    };
    if engine.chat_defaults.tools.is_none() {
        return Err("this model's chat template has no tool-call format".into());
    }
    // Qwen4's format takes any schema; the others a subset.
    let agent = engine.chat_defaults.tools == Some(ToolFormat::Qwen4);
    let tools = if agent {
        tools::parse_any_tools(v)?
    } else {
        tools::parse_tools(v)?
    };
    let show = match req.get("tool_choice") {
        None | Some(Value::Null) => true,
        Some(c) if c == "auto" => true,
        Some(c) if c == "none" => false,
        Some(_) => return Err("`tool_choice` must be \"auto\" or \"none\"".into()),
    };
    match req.get("parallel_tool_calls") {
        None | Some(Value::Null | Value::Bool(true)) => {}
        Some(Value::Bool(false)) => {
            return Err("`parallel_tool_calls: false` is not supported".into());
        }
        Some(_) => return Err("`parallel_tool_calls` must be a boolean".into()),
    }
    let msgs = req.get("messages").and_then(Value::as_array);
    if !replays_tools(engine)
        && msgs.is_some_and(|m| {
            m.iter().any(|m| {
                m.get("role").and_then(Value::as_str) == Some("tool")
                    || m.get("tool_calls")
                        .is_some_and(|c| c.as_array().is_none_or(|c| !c.is_empty()))
            })
        })
    {
        return Err("messages with tool calls or tool results are not supported".into());
    }
    Ok(Some(if show { tools } else { Vec::new() }))
}

/// The request's messages, after `--tool-examples`' examples where it offers tools they show. The
/// examples go behind the system messages.
fn messages_with_examples(app: &App, req: &Value, tools: &[Tool]) -> Result<Vec<Message>, String> {
    let on = match req.get("tool_examples") {
        None | Some(Value::Null) => app.tool_examples,
        Some(Value::Bool(b)) if app.tool_examples || !b => *b,
        Some(Value::Bool(_)) => {
            return Err(
                "`tool_examples` is off on this server: start it with --tool-examples".into(),
            );
        }
        Some(_) => return Err("`tool_examples` must be a boolean".into()),
    };
    let mut m = parse_messages(req)?;
    let examples = if on {
        tool_examples::messages(tools)
    } else {
        Vec::new()
    };
    if !examples.is_empty() {
        let start = m.iter().take_while(|m| m.role == "system").count();
        m.splice(
            start..start,
            parse_messages(&json!({"messages": examples}))?,
        );
    }
    Ok(m)
}

pub fn parse_messages(req: &Value) -> Result<Vec<Message>, String> {
    let msgs = req
        .get("messages")
        .and_then(Value::as_array)
        .ok_or("`messages` must be an array")?;
    if msgs.is_empty() {
        return Err("`messages` must not be empty".into());
    }
    msgs.iter()
        .map(|m| {
            let role = m
                .get("role")
                .and_then(Value::as_str)
                .ok_or("each message needs a string `role`")?;
            if !ROLES.contains(&role) {
                return Err(format!("unknown message role {role:?}"));
            }
            let content = match m.get("content") {
                Some(Value::String(s)) => s.clone(),
                // Content parts: concatenate the text parts.
                Some(Value::Array(parts)) => parts
                    .iter()
                    .filter_map(|p| {
                        (p.get("type")?.as_str()? == "text")
                            .then(|| p.get("text")?.as_str())
                            .flatten()
                    })
                    .collect::<Vec<_>>()
                    .join(""),
                // An assistant turn that only called tools, replayed by the client.
                Some(Value::Null) if role == "assistant" => String::new(),
                None if m.get("tool_calls").is_some() => String::new(),
                _ => return Err("each message needs `content`".to_string()),
            };
            let string = |k| m.get(k).and_then(Value::as_str).map(str::to_owned);
            Ok(Message {
                reasoning: string("reasoning_content"),
                tool_calls: past_calls(m)?,
                tool_call_id: string("tool_call_id"),
                ..Message::new(role, &content)
            })
        })
        .collect()
}

/// The calls of an assistant message a client sends back.
fn past_calls(m: &Value) -> Result<Vec<PastCall>, String> {
    let calls = m.get("tool_calls").and_then(Value::as_array);
    calls
        .into_iter()
        .flatten()
        .map(|c| {
            let text = |p| c.pointer(p).and_then(Value::as_str);
            let name = text("/function/name").ok_or("each tool call needs a `function.name`")?;
            let arguments = match text("/function/arguments").unwrap_or("").trim() {
                "" => Default::default(),
                a => serde_json::from_str(a).map_err(|_| {
                    format!("the arguments of the call to {name:?} must be a JSON object")
                })?,
            };
            Ok(PastCall {
                id: text("/id").unwrap_or_default().to_owned(),
                name: name.to_owned(),
                arguments,
            })
        })
        .collect()
}

fn usage(out: &GenOutput) -> Value {
    json!({
        "prompt_tokens": out.prompt_tokens,
        "completion_tokens": out.completion_tokens,
        "total_tokens": out.prompt_tokens + out.completion_tokens,
        "prompt_tokens_details": {"cached_tokens": out.prompt_tokens - out.prompt_evaluated},
    })
}

/// A non-standard extension, named as llama.cpp's server names it. `prompt_n` counts the prompt
/// tokens evaluated, not those reused from the cache.
fn timings(out: &GenOutput) -> Value {
    let per_second = |n: usize, secs: f64| if secs > 0.0 { n as f64 / secs } else { 0.0 };
    json!({
        "prompt_n": out.prompt_evaluated,
        "prompt_ms": out.prefill_secs * 1000.0,
        "prompt_per_second": per_second(out.prompt_evaluated, out.prefill_secs),
        "predicted_n": out.completion_tokens,
        "predicted_ms": out.decode_secs * 1000.0,
        "predicted_per_second": per_second(out.completion_tokens, out.decode_secs),
        "draft_n": out.guessed,
        "draft_n_accepted": out.guesses_kept,
    })
}

/// A reply to a tools request: its `<tool_call>` blocks as `tool_calls`, the rest as `content`
/// (null when there is none).
/// Splits a reply into Qwen3's `<think>` reasoning and the rest, which holds the answer.
fn split_thinking(text: &str) -> (Option<&str>, &str) {
    match text.rfind("</think>") {
        Some(end) => {
            let thought = text[..end]
                .trim_start()
                .trim_start_matches("<think>")
                .trim();
            (
                (!thought.is_empty()).then_some(thought),
                &text[end + "</think>".len()..],
            )
        }
        None => (None, text),
    }
}

fn tool_choice(out: &GenOutput, format: ToolFormat, tools: &[Tool]) -> Value {
    // Calls are read from the answer only: a model may sketch one while it thinks.
    let (thought, answer) = split_thinking(&out.text);
    let (content, calls) = tools::extract_calls(answer, format, tools);
    let finish = match out.finish {
        Finish::Stop if !calls.is_empty() => "tool_calls",
        f => finish_reason(f),
    };
    let mut message =
        json!({"role": "assistant", "content": (!content.is_empty()).then_some(content)});
    if let Some(t) = thought {
        message["reasoning_content"] = json!(t);
    }
    if !calls.is_empty() {
        let calls: Vec<Value> = calls
            .into_iter()
            .map(|c| {
                json!({
                    "id": format!("call_{}", NEXT_ID.fetch_add(1, Ordering::Relaxed)),
                    "type": "function",
                    "function": {"name": c.name, "arguments": c.arguments},
                })
            })
            .collect();
        message["tool_calls"] = Value::Array(calls);
    }
    json!({"index": 0, "message": message, "finish_reason": finish})
}

/// A streamed piece of a tools reply as OpenAI's chunk deltas: a call is its name, then its
/// arguments, as clients accumulate them.
fn delta_json(d: Delta) -> Vec<Value> {
    match d {
        Delta::Reasoning(s) => vec![json!({"reasoning_content": s})],
        Delta::Content(s) => vec![json!({"content": s})],
        Delta::Call(i, c) => vec![
            json!({"tool_calls": [{
                "index": i,
                "id": format!("call_{}", NEXT_ID.fetch_add(1, Ordering::Relaxed)),
                "type": "function",
                "function": {"name": c.name, "arguments": ""},
            }]}),
            json!({"tool_calls": [{"index": i, "function": {"arguments": c.arguments}}]}),
        ],
    }
}

fn finish_reason(f: Finish) -> &'static str {
    match f {
        Finish::Stop | Finish::Cancelled => "stop",
        Finish::Length => "length",
    }
}

/// `gone` reports that the client has disconnected, which cancels its generation.
pub fn handle(
    app: &App,
    req: Request,
    w: &mut impl Write,
    gone: impl Fn() -> bool,
) -> std::io::Result<()> {
    let json_ct = "application/json";
    let guarded = req.path.starts_with("/v1/") || req.path.starts_with("/app/");
    let user = match app.auth.user(req.authorization.as_deref()) {
        Some(u) => u,
        None if guarded => {
            let msg = if app.auth.google.is_some() {
                "sign in with Google, or send a valid API key"
            } else {
                "missing or invalid API key"
            };
            return http::respond(w, 401, json_ct, &error_body(msg));
        }
        // An open route: nothing it does depends on who asks.
        None => User {
            id: String::new(),
            email: None,
        },
    };
    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/") => http::respond(w, 200, "text/html; charset=utf-8", app.chat_page.as_bytes()),
        // Cloud Run's front end keeps /healthz to itself, so outside callers check /livez.
        ("GET", "/healthz" | "/livez") => http::respond(w, 200, "text/plain", b"ok"),
        // What the page needs to offer sign-in; the client ID is public by design.
        ("GET", "/auth/config") => {
            let id = app.auth.google.as_ref().map(|(id, _)| id);
            let body = json!({"google_client_id": id, "api_key": app.auth.api_key.is_some(),
                "history": app.store.is_some(), "search": app.search_first || app.wiki_first, "news": app.search.is_some(),
                "weather": app.weather.is_some(), "wiki": app.wiki.is_some(), "wiki_first": app.wiki_first});
            http::respond(w, 200, json_ct, body.to_string().as_bytes())
        }
        ("GET", "/v1/models") => {
            // `max_model_len` is vLLM's name for the context size; the chat page shows how
            // much of it a conversation uses.
            let mut body = json!({"object": "list", "data": [{
                "id": app.engine.model_name, "object": "model", "created": 0, "owned_by": "rli",
                "max_model_len": app.max_ctx
            }]});
            // Tells an admin's chat page that it may ask for `experts`.
            if let Some(grid) = app.expert_grid().filter(|_| app.is_admin(&user)) {
                body["data"][0]["experts"] = grid;
            }
            // The chat page can offer tools: the model's calls and their results can be sent back.
            if replays_tools(&app.engine) {
                body["data"][0]["tools"] = json!(true);
                // Decides on a call only with the chat page's examples before a short question.
                body["data"][0]["tool_examples"] =
                    json!(app.engine.template == ChatTemplate::Hybrid);
            }
            http::respond(w, 200, json_ct, body.to_string().as_bytes())
        }
        ("POST", "/v1/news") => news(app, &req.body, w),
        ("POST", "/v1/weather") => weather(app, &req.body, w),
        ("POST", "/v1/wiki") => wiki_lookup(app, &req.body, w),
        ("POST", "/v1/chat/completions") => complete(app, &user, &req.body, true, w, gone),
        ("POST", "/v1/completions") => complete(app, &user, &req.body, false, w, gone),
        ("GET", "/admin") if app.reports() => {
            http::respond(w, 200, "text/html; charset=utf-8", ADMIN_PAGE.as_bytes())
        }
        (method, "/app/admin/feedback") if app.reports() => report(app, &user, method, w),
        (method, path) if path.starts_with("/app/") => {
            history(app, &user, method, path, &req.body, w)
        }
        // Open, so a visitor counts before signing in: it can only add one to a fixed counter.
        ("POST", "/events") => {
            let Some(store) = &app.store else {
                return http::respond(w, 404, json_ct, &error_body("this server counts nothing"));
            };
            let event = serde_json::from_slice::<Value>(&req.body)
                .ok()
                .and_then(|v| EVENTS.iter().find(|e| v["event"] == **e).copied());
            let Some(event) = event else {
                return http::respond(w, 400, json_ct, &error_body("unknown event"));
            };
            let store = Arc::clone(store);
            std::thread::spawn(move || {
                if let Err(e) = store.count(event) {
                    eprintln!("chat store: {e}");
                }
            });
            http::respond(w, 200, json_ct, b"{}")
        }
        (
            _,
            "/"
            | "/events"
            | "/healthz"
            | "/livez"
            | "/auth/config"
            | "/v1/models"
            | "/v1/news"
            | "/v1/weather"
            | "/v1/wiki"
            | "/v1/chat/completions"
            | "/v1/completions",
        ) => http::respond(w, 405, json_ct, &error_body("method not allowed")),
        _ => http::respond(w, 404, json_ct, &error_body("not found")),
    }
}

/// Compares every byte whatever the first mismatch, so response time doesn't reveal how much of a
/// guessed key was right.
fn same(key: &str, given: &str) -> bool {
    given.len() == key.len()
        && given
            .bytes()
            .zip(key.bytes())
            .fold(0, |acc, (a, b)| acc | (a ^ b))
            == 0
}

/// The longest chat the store keeps, as the page's JSON.
const MAX_CHAT_BYTES: usize = 2 << 20;
const MAX_TITLE_CHARS: usize = 200;
const MAX_COMMENT_CHARS: usize = 2000;
/// A better reply, or a feedback note, in the user's own words.
const MAX_TEXT_CHARS: usize = 4000;
/// What can be wrong with a reply; the page offers these as tick boxes.
const REASONS: [&str; 7] = [
    "wrong_facts",
    "made_up",
    "instructions",
    "language",
    "incomplete",
    "unsafe",
    "other",
];
const FEEDBACK_KINDS: [&str; 5] = ["problem", "idea", "quality", "other", "survey"];
const AGAIN: [&str; 3] = ["yes", "maybe", "no"];
/// What `/events` counts, a day at a time: the chat page loaded, and the sign-in card shown.
const EVENTS: [&str; 2] = ["page", "signin_shown"];

/// A JSON string of at most `max` characters, or nothing; anything else is an error.
fn short_text(v: &Value, max: usize) -> Result<Option<&str>, ()> {
    match v {
        Value::Null => Ok(None),
        Value::String(t) if t.chars().count() <= max => Ok(Some(t.as_str())),
        _ => Err(()),
    }
}

/// A chat ID as the page makes them, so one can't be confused with a path.
fn chat_id(id: &str) -> bool {
    (1..=64).contains(&id.len())
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

/// `/app/admin/feedback`: every user's ratings and feedback, for the accounts in `App::admins`.
fn report(app: &App, user: &User, method: &str, w: &mut impl Write) -> std::io::Result<()> {
    let respond =
        |w: &mut _, status, msg| http::respond(w, status, "application/json", &error_body(msg));
    if !app.is_admin(user) {
        return respond(w, 403, "this account isn't an admin");
    }
    if method != "GET" {
        return respond(w, 405, "method not allowed");
    }
    match app.store.as_ref().map(|s| s.report()) {
        Some(Ok(v)) => http::respond(w, 200, "application/json", v.to_string().as_bytes()),
        Some(Err(e)) => {
            eprintln!("chat store: {e}");
            respond(w, 503, "the chat store is unavailable; try again")
        }
        None => respond(w, 404, "this server keeps no chats"),
    }
}

/// `/app/chats` (the user's chats), `/app/chats/<id>` (one, to read, save or delete) and
/// `/app/ratings` (a rating of one reply), `/app/feedback` (a note or the survey's answers) and
/// `/app/signin` (a Google sign-in, counted).
fn history(
    app: &App,
    user: &User,
    method: &str,
    path: &str,
    body: &[u8],
    w: &mut impl Write,
) -> std::io::Result<()> {
    let json_ct = "application/json";
    let respond =
        |w: &mut _, status, msg: &str| http::respond(w, status, json_ct, &error_body(msg));
    let Some(store) = &app.store else {
        return respond(w, 404, "this server keeps no chats");
    };
    let ok = |w: &mut _, v: Value| http::respond(w, 200, json_ct, v.to_string().as_bytes());
    let done = |w: &mut _, r: Result<(), String>| match r {
        Ok(()) => ok(w, json!({})),
        Err(e) => {
            eprintln!("chat store: {e}");
            respond(w, 503, "the chat store is unavailable; try again")
        }
    };
    let object = || match serde_json::from_slice(body) {
        Ok(v @ Value::Object(_)) => Ok(v),
        _ => Err("request body must be a JSON object"),
    };
    match (method, path) {
        ("GET", "/app/chats") => match store.chats(&user.id) {
            Ok(list) => {
                let data: Vec<Value> = list
                    .into_iter()
                    .map(|c| json!({"id": c.id, "title": c.title, "updated": c.updated_ms}))
                    .collect();
                ok(w, json!({ "data": data }))
            }
            Err(e) => done(w, Err(e)),
        },
        // A Google sign-in, which the page reports once per new token. API-key callers aren't
        // visitors.
        ("POST", "/app/signin") => {
            if user.email.is_none() {
                return ok(w, json!({}));
            }
            done(w, store.signed_in(user))
        }
        ("PUT", "/app/ratings") => {
            let v = match object() {
                Ok(v) => v,
                Err(m) => return respond(w, 400, m),
            };
            let chat = v["chat_id"].as_str().filter(|id| chat_id(id));
            let turn = v["turn"].as_i64().and_then(|t| i32::try_from(t).ok());
            let rating = v["rating"].as_i64().filter(|r| (-1..=1).contains(r));
            let comment = short_text(&v["comment"], MAX_COMMENT_CHARS);
            let better = short_text(&v["better"], MAX_TEXT_CHARS);
            let reasons: Option<Vec<&str>> = match &v["reasons"] {
                Value::Null => Some(Vec::new()),
                Value::Array(a) => a
                    .iter()
                    .map(|r| r.as_str().filter(|r| REASONS.contains(r)))
                    .collect(),
                _ => None,
            };
            let reasons = reasons.filter(|r| {
                r.len() <= REASONS.len() && r.iter().enumerate().all(|(i, x)| !r[..i].contains(x))
            });
            let (
                Some(chat_id),
                Some(turn @ 0..),
                Some(rating),
                Some(_),
                Ok(comment),
                Ok(better),
                Some(reasons),
            ) = (
                chat,
                turn,
                rating,
                v["messages"].as_array(),
                comment,
                better,
                reasons,
            )
            else {
                return respond(
                    w,
                    400,
                    "a rating needs `chat_id`, `turn` (0 or more), `rating` (-1, 0 or 1) and \
                     `messages` (an array); it may have a short `comment`, `reasons` from a \
                     fixed list, and a `better` reply",
                );
            };
            let r = Rating {
                chat_id,
                turn,
                rating: rating as i16,
                messages: &v["messages"],
                model: &app.engine.model_name,
                comment,
                reasons: &reasons,
                better,
            };
            done(w, store.rate(&user.id, &r))
        }
        ("POST", "/app/feedback") => {
            if body.len() > MAX_CHAT_BYTES {
                return respond(w, 413, "this feedback is too long to save");
            }
            let v = match object() {
                Ok(v) => v,
                Err(m) => return respond(w, 400, m),
            };
            let kind = v["kind"].as_str().filter(|k| FEEDBACK_KINDS.contains(k));
            let text = match short_text(&v["text"], MAX_TEXT_CHARS) {
                Ok(t) => Ok(t.unwrap_or("")),
                Err(()) => Err(()),
            };
            let score = match &v["score"] {
                Value::Null => Ok(None),
                s => s
                    .as_i64()
                    .filter(|s| (1..=5).contains(s))
                    .map(|s| Some(s as i16))
                    .ok_or(()),
            };
            let again = match &v["again"] {
                Value::Null => Ok(None),
                a => a.as_str().filter(|a| AGAIN.contains(a)).map(Some).ok_or(()),
            };
            let chat = match &v["chat"] {
                Value::Null => Ok(None),
                c @ Value::Object(_) => Ok(Some(c)),
                _ => Err(()),
            };
            let (Some(kind), Ok(text), Ok(score), Ok(again), Ok(chat)) =
                (kind, text, score, again, chat)
            else {
                return respond(
                    w,
                    400,
                    "feedback needs a `kind` from a fixed list and a short `text`; it may have \
                     a `score` (1 to 5), `again` (yes, maybe or no) and a `chat` (an object)",
                );
            };
            // A note needs words; the survey needs at least its score.
            if (kind == "survey" && score.is_none()) || (kind != "survey" && text.trim().is_empty())
            {
                return respond(w, 400, "a note needs `text`, and the survey a `score`");
            }
            let f = Feedback {
                kind,
                text,
                score,
                again,
                chat,
                model: &app.engine.model_name,
            };
            done(w, store.feedback(&user.id, &f))
        }
        (method, path) => {
            let Some(id) = path.strip_prefix("/app/chats/").filter(|id| chat_id(id)) else {
                return respond(w, 404, "not found");
            };
            match method {
                "GET" => match store.chat(&user.id, id) {
                    Ok(Some(chat)) => ok(w, chat),
                    Ok(None) => respond(w, 404, "no such chat"),
                    Err(e) => done(w, Err(e)),
                },
                "PUT" => {
                    if body.len() > MAX_CHAT_BYTES {
                        return respond(w, 413, "this chat is too long to save");
                    }
                    let chat = match object() {
                        Ok(v) => v,
                        Err(m) => return respond(w, 400, m),
                    };
                    let Some(title) = chat["title"].as_str() else {
                        return respond(w, 400, "a chat needs a `title`");
                    };
                    let title: String = title.chars().take(MAX_TITLE_CHARS).collect();
                    done(w, store.put_chat(&user.id, id, &title, &chat))
                }
                "DELETE" => done(w, store.delete_chat(&user.id, id)),
                _ => respond(w, 405, "method not allowed"),
            }
        }
    }
}

/// One line per completion for the platform's logs (JSON, which Cloud Run reads as fields), and
/// a row in the store with who asked. Neither holds the prompt or the reply.
fn record(app: &App, user: &User, out: &GenOutput) {
    let finish = match out.finish {
        Finish::Cancelled => "cancelled",
        f => finish_reason(f),
    };
    let usage = Usage {
        model: app.engine.model_name.clone(),
        prompt_tokens: out.prompt_tokens as i32,
        cached_tokens: (out.prompt_tokens - out.prompt_evaluated) as i32,
        completion_tokens: out.completion_tokens as i32,
        prompt_ms: out.prefill_secs * 1000.0,
        completion_ms: out.decode_secs * 1000.0,
        finish,
    };
    let line = json!({"severity": "INFO", "message": "completion", "model": usage.model,
        "prompt_tokens": usage.prompt_tokens, "cached_tokens": usage.cached_tokens,
        "completion_tokens": usage.completion_tokens, "prompt_ms": usage.prompt_ms.round(),
        "completion_ms": usage.completion_ms.round(), "finish": finish});
    // Not eprintln!, which panics where stderr is closed: a log line must never fail a request.
    let _ = writeln!(std::io::stderr(), "{line}");
    if let Some(store) = &app.store {
        // Off the request's thread: the client's reply is already complete.
        let (store, user) = (Arc::clone(store), user.clone());
        std::thread::spawn(move || {
            if let Err(e) = store.record(&user, &usage) {
                eprintln!("chat store: {e}");
            }
        });
    }
}

/// Searches the news for the conversation's last message, if it is the user's, and puts what
/// was found into it; the headlines, as JSON for the response's `sources`. A failed or empty
/// search leaves the message as it was: the reply is then written without news.
fn search_first(s: &Search, messages: &mut [Message]) -> Value {
    let Some(last) = messages
        .last_mut()
        .filter(|m| m.role == "user" && !m.content.trim().is_empty())
    else {
        return json!([]);
    };
    let started = std::time::Instant::now();
    let found = s.find(&last.content);
    let ms = started.elapsed().as_millis();
    // The query is the user's words: logged by neither line.
    let line = match &found {
        Ok(a) => json!({"severity": "INFO", "message": "search", "results": a.len(), "ms": ms}),
        Err(e) => {
            json!({"severity": "WARNING", "message": format!("search failed: {e}"), "ms": ms})
        }
    };
    let _ = writeln!(std::io::stderr(), "{line}");
    let articles = found.unwrap_or_default();
    if !articles.is_empty() {
        last.content = search::prompt(&last.content, &articles, s.swahili(), search::today());
    }
    Value::Array(articles.iter().map(search::Article::to_json).collect())
}

/// `/v1/news`: the headlines for `query`, for the chat page's `search_news` tool (`--search` or
/// `--news-tool`).
fn news(app: &App, body: &[u8], w: &mut impl Write) -> std::io::Result<()> {
    let respond =
        |w: &mut _, status, msg| http::respond(w, status, "application/json", &error_body(msg));
    let Some(search) = &app.search else {
        return respond(w, 404, "news search is off on this server");
    };
    let body: Value = serde_json::from_slice(body).unwrap_or_default();
    let Some(query) = body["query"].as_str().filter(|q| !q.trim().is_empty()) else {
        return respond(w, 400, "`query` must be a non-empty string");
    };
    let start = Instant::now();
    let found = search.find(query);
    // The time and what went wrong, never the query.
    let ms = start.elapsed().as_millis();
    let line = match &found {
        Ok(f) => json!({"severity": "INFO", "message": "news", "articles": f.len(), "ms": ms}),
        Err(e) => {
            json!({"severity": "WARNING", "message": format!("news search failed: {e}"), "ms": ms})
        }
    };
    let _ = writeln!(std::io::stderr(), "{line}");
    match found {
        Ok(found) => {
            let found: Vec<Value> = found.iter().map(search::Article::to_json).collect();
            let body = json!({"articles": found}).to_string();
            http::respond(w, 200, "application/json", body.as_bytes())
        }
        Err(_) => respond(w, 502, "the news search failed; try again"),
    }
}

/// The look-up a chat reply waits for (`--search` or `--wiki`).
#[derive(Clone, Copy)]
enum Lookup<'a> {
    News(&'a Search),
    Wiki(&'a Wiki),
}

/// Looks the conversation's last message up on Wikipedia, if it is the user's, and puts the
/// articles' openings into it; the articles, as JSON for the response's `sources`. A failed or
/// empty lookup leaves the message as it was.
fn wiki_first(wk: &Wiki, messages: &mut [Message]) -> Value {
    let Some(last) = messages
        .last_mut()
        .filter(|m| m.role == "user" && !m.content.trim().is_empty())
    else {
        return json!([]);
    };
    let started = Instant::now();
    let found = wk.find(&last.content, &last.content);
    let ms = started.elapsed().as_millis();
    // Never the user's words; an error can hold the address asked for, so not that either.
    let line = match &found {
        Ok(p) => json!({"severity": "INFO", "message": "wiki", "results": p.len(), "ms": ms}),
        Err(_) => json!({"severity": "WARNING", "message": "wiki lookup failed", "ms": ms}),
    };
    let _ = writeln!(std::io::stderr(), "{line}");
    let pages = found.unwrap_or_default();
    if !pages.is_empty() {
        last.content = wiki::prompt(&last.content, &pages);
    }
    Value::Array(pages.iter().map(wiki::Page::to_json).collect())
}

/// `/v1/wiki`: the Wikipedia articles for `query`, for the chat page's `search_wikipedia` tool
/// (`--wiki` or `--wiki-tool`). `question`, the user's message, may choose Swahili Wikipedia first.
fn wiki_lookup(app: &App, body: &[u8], w: &mut impl Write) -> std::io::Result<()> {
    let respond =
        |w: &mut _, status, msg| http::respond(w, status, "application/json", &error_body(msg));
    let Some(wk) = &app.wiki else {
        return respond(w, 404, "Wikipedia lookup is off on this server");
    };
    let body: Value = serde_json::from_slice(body).unwrap_or_default();
    let Some(query) = body["query"].as_str().filter(|q| !q.trim().is_empty()) else {
        return respond(w, 400, "`query` must be a non-empty string");
    };
    // The user's message the model searched for, if the page sends it: only its language is used.
    let question = body["question"].as_str().unwrap_or_default();
    let start = Instant::now();
    let found = wk.find(query, question);
    let ms = start.elapsed().as_millis();
    let line = match &found {
        Ok(p) => json!({"severity": "INFO", "message": "wiki", "results": p.len(), "ms": ms}),
        Err(_) => json!({"severity": "WARNING", "message": "wiki lookup failed", "ms": ms}),
    };
    let _ = writeln!(std::io::stderr(), "{line}");
    match found {
        Ok(found) => {
            let found: Vec<Value> = found.iter().map(wiki::Page::to_json).collect();
            let body = json!({"articles": found}).to_string();
            http::respond(w, 200, "application/json", body.as_bytes())
        }
        Err(_) => respond(w, 502, "the Wikipedia lookup failed; try again"),
    }
}

/// `/v1/weather`: the weather in `city`, or in the server's default town without one, for the chat
/// page's `get_weather` tool (`--weather-tool`).
fn weather(app: &App, body: &[u8], w: &mut impl Write) -> std::io::Result<()> {
    let respond =
        |w: &mut _, status, msg| http::respond(w, status, "application/json", &error_body(msg));
    let Some(weather) = &app.weather else {
        return respond(w, 404, "the weather is off on this server");
    };
    let body: Value = serde_json::from_slice(body).unwrap_or_default();
    let start = Instant::now();
    let found = weather.find(body["city"].as_str());
    // As for the news, never the town. An error can hold the address asked for, so not that either.
    let ms = start.elapsed().as_millis();
    let line = match &found {
        Ok(f) => json!({"severity": "INFO", "message": "weather", "found": f.is_some(), "ms": ms}),
        Err(_) => json!({"severity": "WARNING", "message": "weather failed", "ms": ms}),
    };
    let _ = writeln!(std::io::stderr(), "{line}");
    match found {
        Ok(Some(v)) => http::respond(w, 200, "application/json", v.to_string().as_bytes()),
        Ok(None) => respond(w, 404, "no such town was found"),
        Err(_) => respond(w, 502, "the weather could not be read; try again"),
    }
}

/// A row per token: expert and weight in hundredths, for each layer's experts in turn.
fn experts_json(trace: &[Routing], layers: usize) -> Value {
    let token = |t: &[Routing]| -> Vec<usize> {
        t.iter()
            .flat_map(|r| &r.chosen)
            .flat_map(|&(e, w)| [e, (w * 100.0).round() as usize])
            .collect()
    };
    trace.chunks_exact(layers).map(token).collect()
}

fn complete(
    app: &App,
    user: &User,
    body: &[u8],
    chat: bool,
    w: &mut impl Write,
    gone: impl Fn() -> bool,
) -> std::io::Result<()> {
    let bad = |w: &mut _, msg: &str| http::respond(w, 400, "application/json", &error_body(msg));
    let req: Value = match serde_json::from_slice(body) {
        Ok(v @ Value::Object(_)) => v,
        _ => return bad(w, "request body must be a JSON object"),
    };
    let e = &app.engine;
    let tool_req = match parse_tool_request(&req, e) {
        Ok(t) if chat || t.is_none() => t,
        Ok(_) => return bad(w, "`tools` needs /v1/chat/completions"),
        Err(msg) => return bad(w, &msg),
    };
    // `chat_template_kwargs.enable_thinking`, as vLLM and llama.cpp's server take it.
    let thinking = match req.pointer("/chat_template_kwargs/enable_thinking") {
        None | Some(Value::Null) => None,
        Some(Value::Bool(b)) => Some(*b),
        Some(_) => {
            return bad(
                w,
                "`chat_template_kwargs.enable_thinking` must be a boolean",
            );
        }
    };
    // Off for tools requests unless asked for: it costs a reply's worth of tokens.
    let think = thinking.unwrap_or(tool_req.is_none());
    let first = match (&app.search, &app.wiki) {
        (Some(s), _) if app.search_first => Some(Lookup::News(s)),
        (_, Some(wk)) if app.wiki_first => Some(Lookup::Wiki(wk)),
        _ => None,
    };
    let search = match req.get("search") {
        None | Some(Value::Null) => first.filter(|_| chat && tool_req.is_none()),
        Some(Value::Bool(false)) => None,
        Some(Value::Bool(true)) => match first {
            None => {
                return bad(
                    w,
                    "`search` is off on this server: start it with --search or --wiki",
                );
            }
            Some(_) if !chat => return bad(w, "`search` needs /v1/chat/completions"),
            Some(_) if tool_req.is_some() => return bad(w, "`search` can't be used with `tools`"),
            s => s,
        },
        Some(_) => return bad(w, "`search` must be a boolean"),
    };
    let mut sources = None;
    let tokens = if chat {
        let opts = RenderOpts {
            tools: tool_req.iter().flatten().cloned().collect(),
            no_think: e.chat_defaults.thinking && !think,
        };
        match messages_with_examples(app, &req, tool_req.as_deref().unwrap_or_default()) {
            Ok(mut m) => {
                sources = search.map(|l| match l {
                    Lookup::News(s) => search_first(s, &mut m),
                    Lookup::Wiki(wk) => wiki_first(wk, &mut m),
                });
                e.chat_tokens_with(&m, &opts)
            }
            Err(msg) => return bad(w, &msg),
        }
    } else {
        match req.get("prompt").and_then(Value::as_str) {
            Some(p) => e.tokenizer.encode(p, e.tokenizer.add_bos, false),
            None => return bad(w, "`prompt` must be a string"),
        }
    };
    // A template that opens the reply's think block in the prompt (Spark, DeepSeek R1) leaves
    // the reply without its `<think>`; plain replies get it back, as a model that writes its
    // own think tag (Qwen3) would give them. Tool replies split the reasoning off either way.
    let opened = chat
        && tool_req.is_none()
        && e.tokenizer
            .decode(&tokens[tokens.len().saturating_sub(2)..])
            .trim_end()
            .ends_with("<think>");
    let opener = if opened { "<think>" } else { "" };
    if tokens.len() >= app.max_ctx {
        return bad(
            w,
            &format!(
                "prompt is {} tokens; context size is {}",
                tokens.len(),
                app.max_ctx
            ),
        );
    }
    let mut params = match gen_params(&req, app.max_ctx - tokens.len(), app.repeat_penalty) {
        Ok(p) => p,
        Err(msg) => return bad(w, &msg),
    };
    // The format a tools reply's calls are read in; a call the model writes can only be one the
    // schemas allow, where there is a grammar for the format (Spark runs unconstrained).
    let tool_format = tool_req
        .as_deref()
        .filter(|t| !t.is_empty())
        .and(e.chat_defaults.tools);
    params.tools = match (tool_req.as_deref(), tool_format) {
        (Some(t), Some(ToolFormat::Hermes)) => Some(Arc::new(Grammar::new(t))),
        (Some(t), Some(ToolFormat::Qwen4)) => Some(Arc::new(Grammar::qwen4(t))),
        _ => None,
    };
    let stream = match boolean(&req, "stream") {
        Ok(s) => s,
        Err(msg) => return bad(w, &msg),
    };
    if params.trace {
        if !app.is_admin(user) {
            let msg = "`experts` is for this server's admins";
            return http::respond(w, 403, "application/json", &error_body(msg));
        }
        if app.expert_grid().is_none() {
            return bad(w, "`experts` needs a model with experts, run on the CPU");
        }
        if !stream || tool_req.is_some() {
            return bad(w, "`experts` needs `stream` and no `tools`");
        }
    }
    let include_usage = req
        .pointer("/stream_options/include_usage")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let id = format!(
        "{}-{}",
        if chat { "chatcmpl" } else { "cmpl" },
        NEXT_ID.fetch_add(1, Ordering::Relaxed)
    );
    let (created, model) = (now(), e.model_name.as_str());
    let object = if chat {
        "chat.completion"
    } else {
        "text_completion"
    };

    if !stream {
        let out = {
            let mut lease = app.sessions.lease(&tokens);
            e.generate(lease.session(), &tokens, &params, gone, |_| true)
        };
        record(app, user, &out);
        if out.finish == Finish::Cancelled {
            return Ok(());
        }
        let choice = if let Some(f) = tool_format {
            tool_choice(&out, f, tool_req.as_deref().unwrap_or_default())
        } else if chat {
            json!({"index": 0, "message": {"role": "assistant", "content": format!("{opener}{}", out.text)}, "finish_reason": finish_reason(out.finish)})
        } else {
            json!({"index": 0, "text": out.text, "finish_reason": finish_reason(out.finish)})
        };
        let mut body = json!({
            "id": id, "object": object, "created": created, "model": model, "choices": [choice],
            "usage": usage(&out), "timings": timings(&out),
        });
        if let Some(s) = sources {
            body["sources"] = s;
        }
        return http::respond(w, 200, "application/json", body.to_string().as_bytes());
    }

    let chunk_object = if chat {
        "chat.completion.chunk"
    } else {
        "text_completion"
    };
    let event = |delta: Value, finish: Option<&str>| {
        let choice = if chat {
            json!({"index": 0, "delta": delta, "finish_reason": finish})
        } else {
            json!({"index": 0, "text": delta.get("content").cloned().unwrap_or(json!("")), "finish_reason": finish})
        };
        json!({"id": id, "object": chunk_object, "created": created, "model": model, "choices": [choice]})
    };
    let chunk = |delta: Value, finish: Option<&str>| event(delta, finish).to_string();
    http::start_sse(w)?;
    if chat {
        let mut first = event(json!({"role": "assistant", "content": opener}), None);
        if let Some(s) = sources {
            first["sources"] = s;
        }
        http::sse_event(w, &first.to_string())?;
    }
    let mut calls = tool_format.map(|f| {
        let tools = tool_req.as_deref().unwrap_or_default();
        ToolStream::new(e.chat_defaults.thinking && think, f, tools)
    });
    let send = |w: &mut _, d: Delta| {
        delta_json(d)
            .into_iter()
            .try_for_each(|d| http::sse_event(w, &chunk(d, None)))
    };
    let layers = e.model.traced_layers();
    // With `experts`, the event that carries a text also has where its tokens were sent.
    let text_event = |text: &str, trace: Vec<Routing>| {
        let mut v = event(json!({"content": text}), None);
        if !trace.is_empty() {
            v["experts"] = experts_json(&trace, layers);
        }
        v.to_string()
    };
    // A failed write means the client went away: stop generating.
    let mut out = {
        let mut lease = app.sessions.lease(&tokens);
        // The trace is the model's: only a traced reply, which runs alone, may take it.
        let traced = || match params.trace {
            true => e.model.take_trace(),
            false => Vec::new(),
        };
        e.generate(
            lease.session(),
            &tokens,
            &params,
            gone,
            |t| match &mut calls {
                Some(c) => c.push(t).into_iter().all(|d| send(w, d).is_ok()),
                None => http::sse_event(w, &text_event(t, traced())).is_ok(),
            },
        )
    };
    record(app, user, &out);
    if out.finish == Finish::Cancelled {
        return Ok(());
    }
    let rest = std::mem::take(&mut out.trace);
    if !rest.is_empty() {
        http::sse_event(w, &text_event("", rest))?;
    }
    let finish = match calls {
        Some(mut c) => {
            c.finish().into_iter().try_for_each(|d| send(w, d))?;
            match out.finish {
                Finish::Stop if c.calls > 0 => "tool_calls",
                f => finish_reason(f),
            }
        }
        None => finish_reason(out.finish),
    };
    http::sse_event(w, &chunk(json!({}), Some(finish)))?;
    if include_usage {
        let last = json!({"id": id, "object": chunk_object, "created": created, "model": model,
            "choices": [], "usage": usage(&out), "timings": timings(&out)});
        http::sse_event(w, &last.to_string())?;
    }
    http::sse_event(w, "[DONE]")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gen_params_have_defaults_and_clamp_to_context() {
        let p = gen_params(&json!({"max_tokens": 10_000, "seed": 3}), 100, 1.0).unwrap();
        assert_eq!(p.max_tokens, 100);
        assert_eq!(
            (
                p.sampler.temperature,
                p.sampler.top_p,
                p.sampler.top_k,
                p.sampler.seed
            ),
            (0.3, 1.0, 0, 3)
        );
        assert!(gen_params(&json!({"temperature": 5}), 10, 1.0).is_err());
    }

    #[test]
    fn gen_params_take_the_servers_penalty_unless_the_request_gives_one() {
        let p = gen_params(&json!({}), 10, 1.05).unwrap();
        assert_eq!(p.sampler.repeat_penalty, 1.05);
        let p = gen_params(&json!({"repeat_penalty": 1.0}), 10, 1.05).unwrap();
        assert_eq!(p.sampler.repeat_penalty, 1.0);
    }

    #[test]
    fn gen_params_reject_values_of_the_wrong_type_or_range() {
        for bad in [
            json!({"max_tokens": -1}),
            json!({"max_tokens": "100"}),
            json!({"max_tokens": 0}),
            json!({"max_completion_tokens": 2.5}),
            json!({"temperature": "hot"}),
            json!({"top_p": 1.5}),
            json!({"repeat_penalty": 0}),
            json!({"repeat_penalty": -1}),
            json!({"seed": -3}),
            json!({"n": 2}),
        ] {
            assert!(gen_params(&bad, 10, 1.0).is_err(), "{bad}");
        }
        let p = gen_params(&json!({"max_tokens": null, "n": 1, "top_p": 0}), 10, 1.0).unwrap();
        assert_eq!((p.max_tokens, p.sampler.top_p), (10, 0.0));
    }

    #[test]
    fn messages_accept_null_content_on_assistant_tool_calls_only() {
        let m = parse_messages(&json!({"messages": [
            {"role": "assistant", "content": null, "tool_calls": []}
        ]}))
        .unwrap();
        assert_eq!(m, [Message::new("assistant", "")]);
        assert!(parse_messages(&json!({"messages": [{"role": "user", "content": null}]})).is_err());
    }

    #[test]
    fn messages_accept_string_and_text_part_content() {
        let m = parse_messages(&json!({"messages": [
            {"role": "user", "content": "hi"},
            {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "image_url"}, {"type": "text", "text": "b"}]}
        ]}))
        .unwrap();
        assert_eq!(m, [Message::new("user", "hi"), Message::new("user", "ab")]);
        assert!(parse_messages(&json!({"messages": []})).is_err());
        assert!(parse_messages(&json!({"messages": [{"content": "x"}]})).is_err());
    }

    #[test]
    fn messages_carry_past_calls_and_their_results() {
        let call = |args: &str| {
            json!({"messages": [
                {"role": "assistant", "reasoning_content": "why", "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "read", "arguments": args}}
                ]},
                {"role": "tool", "tool_call_id": "c1", "content": "text"}
            ]})
        };
        let m = parse_messages(&call(r#"{"path": "a"}"#)).unwrap();
        assert_eq!(m[0].reasoning.as_deref(), Some("why"));
        assert_eq!(m[0].tool_calls[0].arguments["path"], "a");
        assert_eq!(m[1].tool_call_id.as_deref(), Some("c1"));
        assert!(
            parse_messages(&call("")).unwrap()[0].tool_calls[0]
                .arguments
                .is_empty()
        );
        assert!(parse_messages(&call("[1]")).is_err());
    }

    fn reply(text: &str, finish: Finish) -> GenOutput {
        GenOutput {
            text: text.into(),
            prompt_tokens: 1,
            prompt_evaluated: 1,
            completion_tokens: 1,
            guessed: 0,
            guesses_kept: 0,
            finish,
            prefill_secs: 0.0,
            decode_secs: 0.0,
            trace: Vec::new(),
        }
    }

    #[test]
    fn tool_results_are_taken_where_the_format_replays_them() {
        let mut engine = app().engine;
        engine.chat_defaults.tools = Some(ToolFormat::Hermes);
        let req = json!({
            "messages": [
                {"role": "user", "content": "What is the date?"},
                {"role": "assistant", "content": null, "tool_calls": [{"id": "c1", "type": "function",
                    "function": {"name": "get_date", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "2026-12-26"},
            ],
            "tools": [{"type": "function", "function": {"name": "get_date", "parameters":
                {"type": "object", "properties": {}, "required": [], "additionalProperties": false}}}],
        });
        engine.template = ChatTemplate::ChatMl;
        assert!(parse_tool_request(&req, &engine).is_err());
        engine.template = ChatTemplate::Hybrid;
        assert_eq!(parse_tool_request(&req, &engine).unwrap().unwrap().len(), 1);
    }

    #[test]
    fn tool_examples_go_before_requests_that_offer_their_tools() {
        let tool = |name: &str, keys: &[&str]| {
            let p: serde_json::Map<_, _> = keys
                .iter()
                .map(|k| (k.to_string(), json!({"type": "string"})))
                .collect();
            json!({"type": "function", "function": {"name": name, "parameters":
                {"type": "object", "properties": p, "required": keys, "additionalProperties": false}}})
        };
        let on = App {
            tool_examples: true,
            ..app()
        };
        let roles = |app: &App, tools: Value, examples: Value| {
            let req = json!({"tool_examples": examples, "messages": [
                {"role": "system", "content": "s"}, {"role": "user", "content": "mine"}]});
            let tools = tools::parse_tools(&tools).unwrap();
            messages_with_examples(app, &req, &tools)
        };
        let (read, write) = (tool("read", &["path"]), tool("write", &["path", "content"]));
        let m = roles(&on, json!([read, write]), Value::Null).unwrap();
        assert_eq!(m.len(), 2 + 7 * 2 + 4 * 2);
        assert_eq!((m[0].role.as_str(), m[1].role.as_str()), ("system", "user"));
        assert_eq!(m[2].tool_calls[0].name, "write");
        assert_eq!(m.last().unwrap().content, "mine");
        // Only the calls the client can run.
        let m = roles(&on, json!([read]), Value::Null).unwrap();
        assert_eq!(m.len(), 2 + 5 * 2 + 2 * 2);
        assert!(
            m.iter()
                .flat_map(|m| &m.tool_calls)
                .all(|c| c.name == "read")
        );
        for other in [tool("read", &["filePath"]), tool("calculator", &["path"])] {
            assert_eq!(roles(&on, json!([other]), Value::Null).unwrap().len(), 2);
        }
        assert_eq!(roles(&on, json!([read]), json!(false)).unwrap().len(), 2);
        assert_eq!(roles(&app(), json!([read]), Value::Null).unwrap().len(), 2);
        assert!(roles(&app(), json!([read]), json!(true)).is_err());
        assert!(roles(&on, json!([read]), json!("no")).is_err());
    }

    #[test]
    fn tool_reply_carries_calls_and_null_content() {
        let text = "<tool_call>\n{\"name\": \"open_form\", \"arguments\": {\"form_id\": \"loan_application\"}}\n</tool_call>\n\
                    <tool_call>\n{\"name\": \"fill_field\", \"arguments\": {\"value\": \"Asha Juma\"}}\n</tool_call>";
        let c = tool_choice(&reply(text, Finish::Stop), ToolFormat::Hermes, &[]);
        assert_eq!(c["finish_reason"], "tool_calls");
        assert!(c["message"]["content"].is_null());
        let calls = c["message"]["tool_calls"].as_array().unwrap();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0]["type"], "function");
        assert_eq!(calls[0]["function"]["name"], "open_form");
        assert_eq!(
            calls[1]["function"]["arguments"],
            r#"{"value":"Asha Juma"}"#
        );
        assert_ne!(calls[0]["id"], calls[1]["id"]);
    }

    #[test]
    fn tool_reply_keeps_reasoning_apart_and_ignores_calls_in_it() {
        let text = "<think>\nThey want home. <tool_call>{\"name\": \"x\", \"arguments\": {}}</tool_call>\n</think>\n\n\
                    <tool_call>\n{\"name\": \"navigate\", \"arguments\": {\"page\": \"home\"}}\n</tool_call>";
        let c = tool_choice(&reply(text, Finish::Stop), ToolFormat::Hermes, &[]);
        let calls = c["message"]["tool_calls"].as_array().unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["function"]["name"], "navigate");
        assert!(c["message"]["content"].is_null());
        assert!(
            c["message"]["reasoning_content"]
                .as_str()
                .unwrap()
                .starts_with("They want home.")
        );
    }

    #[test]
    fn tool_reply_without_calls_is_plain_text() {
        let c = tool_choice(&reply("Sawa.", Finish::Stop), ToolFormat::Hermes, &[]);
        assert_eq!(c["finish_reason"], "stop");
        assert_eq!(c["message"]["content"], "Sawa.");
        assert!(c["message"].get("tool_calls").is_none());
        let broken = tool_choice(
            &reply("<tool_call>{oops</tool_call>", Finish::Stop),
            ToolFormat::Hermes,
            &[],
        );
        assert_eq!(broken["message"]["content"], "<tool_call>{oops</tool_call>");
    }

    /// A streamed tools reply, joined, is the reply `tool_choice` gives for the whole text,
    /// however the text is split.
    #[test]
    fn streamed_tool_reply_joins_to_the_whole_reply() {
        let texts = [
            (false, "Sawa."),
            (false, "  \n"),
            (
                false,
                "Let me.\n<tool_call>\n{\"name\": \"open_form\", \"arguments\": {\"form_id\": \"loan\"}}\n</tool_call>\n\
                 and <tool_call>{oops</tool_call> then\n<tool_call>{\"name\": \"b\", \"arguments\": {\"v\": \"é\"}}</tool_call>\n",
            ),
            (
                false,
                "<tool_call>{\"name\": \"a\", \"arguments\": {}}</tool_call><tool_call>{\"name\"",
            ),
            (
                true,
                "<think>\nHmm <tool_call>{\"name\": \"x\", \"arguments\": {}}</tool_call>\n</think>\n\n\
                 <tool_call>\n{\"name\": \"navigate\", \"arguments\": {\"page\": \"home\"}}\n</tool_call>",
            ),
            (true, "<think>\n\n</think>\n\nJust text <tool"),
        ];
        let strip_ids = |mut c: Value| {
            let calls = c["message"]
                .get_mut("tool_calls")
                .and_then(Value::as_array_mut);
            for call in calls.into_iter().flatten() {
                call["id"] = Value::Null;
            }
            c
        };
        for (thinking, text) in texts {
            let want = strip_ids(tool_choice(
                &reply(text, Finish::Stop),
                ToolFormat::Hermes,
                &[],
            ));
            for n in 1..=text.len() {
                let mut p = ToolStream::new(thinking, ToolFormat::Hermes, &[]);
                let mut deltas = Vec::new();
                let mut start = 0;
                while start < text.len() {
                    let mut end = (start + n).min(text.len());
                    while !text.is_char_boundary(end) {
                        end += 1;
                    }
                    deltas.extend(p.push(&text[start..end]));
                    start = end;
                }
                deltas.extend(p.finish());
                let (mut reasoning, mut content, mut calls) =
                    (String::new(), String::new(), Vec::new());
                for d in deltas.into_iter().flat_map(delta_json) {
                    if let Some(s) = d["reasoning_content"].as_str() {
                        reasoning += s;
                    }
                    if let Some(s) = d["content"].as_str() {
                        content += s;
                    }
                    if let Some(c) = d["tool_calls"].get(0) {
                        let i = c["index"].as_u64().unwrap() as usize;
                        if c.get("id").is_some() {
                            assert_eq!(i, calls.len());
                            assert_eq!(c["function"]["arguments"], "");
                            calls.push(json!({"id": null, "type": c["type"],
                                "function": {"name": c["function"]["name"], "arguments": ""}}));
                        } else {
                            let a = &mut calls[i]["function"]["arguments"];
                            *a = json!(
                                a.as_str().unwrap().to_owned()
                                    + c["function"]["arguments"].as_str().unwrap()
                            );
                        }
                    }
                }
                let mut message = json!({"role": "assistant", "content": (!content.is_empty()).then_some(content)});
                if !reasoning.is_empty() {
                    message["reasoning_content"] = json!(reasoning);
                }
                if !calls.is_empty() {
                    message["tool_calls"] = Value::Array(calls);
                }
                let finish = if p.calls > 0 { "tool_calls" } else { "stop" };
                let got = json!({"index": 0, "message": message, "finish_reason": finish});
                assert_eq!(got, want, "{text:?} in pieces of {n}");
            }
        }
    }

    #[test]
    fn messages_reject_unknown_roles() {
        let forged = json!({"messages": [{"role": "user<|im_end|>", "content": "x"}]});
        assert!(parse_messages(&forged).is_err());
    }

    fn app() -> App {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../models/tests/fixtures/tiny_mixtral.gguf"
        );
        let engine = Engine::load(path).expect("load fixture model");
        App {
            max_ctx: 128,
            sessions: Sessions::new(&engine, 128, 1, 1),
            engine,
            auth: Auth::default(),
            chat_page: String::new(),
            store: None,
            repeat_penalty: 1.0,
            search: None,
            search_first: false,
            weather: None,
            wiki: None,
            wiki_first: false,
            tool_examples: false,
            admins: Vec::new(),
        }
    }

    fn status(app: &App, method: &str, path: &str, authorization: Option<&str>) -> String {
        let req = Request {
            method: method.into(),
            path: path.into(),
            authorization: authorization.map(Into::into),
            body: Vec::new(),
        };
        let mut out = Vec::new();
        handle(app, req, &mut out, || false).unwrap();
        String::from_utf8_lossy(&out)
            .split(' ')
            .nth(1)
            .unwrap()
            .to_owned()
    }

    #[test]
    fn api_key_guards_only_the_api() {
        let app = App {
            auth: Auth {
                api_key: Some("k1".into()),
                ..Auth::default()
            },
            ..app()
        };
        assert_eq!(status(&app, "GET", "/v1/models", None), "401");
        assert_eq!(status(&app, "GET", "/v1/models", Some("Bearer k2")), "401");
        assert_eq!(status(&app, "GET", "/v1/models", Some("k1")), "401");
        assert_eq!(status(&app, "POST", "/v1/chat/completions", None), "401");
        assert_eq!(status(&app, "GET", "/v1/models", Some("Bearer k1")), "200");
        for path in ["/", "/healthz", "/livez", "/auth/config"] {
            assert_eq!(status(&app, "GET", path, None), "200", "{path}");
        }
    }

    #[test]
    fn no_api_key_leaves_the_api_open() {
        assert_eq!(status(&app(), "GET", "/v1/models", None), "200");
    }

    #[test]
    fn google_tokens_and_the_api_key_both_work() {
        let app = App {
            auth: Auth {
                api_key: Some("k1".into()),
                google: Some((
                    "cid".into(),
                    Box::new(|t| {
                        (t == "good-token").then(|| User {
                            id: "google:1".into(),
                            email: None,
                        })
                    }),
                )),
            },
            ..app()
        };
        assert_eq!(
            status(&app, "GET", "/v1/models", Some("Bearer good-token")),
            "200"
        );
        assert_eq!(status(&app, "GET", "/v1/models", Some("Bearer k1")), "200");
        assert_eq!(
            status(&app, "GET", "/v1/models", Some("Bearer bad-token")),
            "401"
        );
        assert_eq!(status(&app, "GET", "/v1/models", None), "401");
    }

    #[test]
    fn auth_config_names_the_client_id() {
        let app = App {
            auth: Auth {
                api_key: None,
                google: Some(("cid".into(), Box::new(|_| None))),
            },
            ..app()
        };
        let req = Request {
            method: "GET".into(),
            path: "/auth/config".into(),
            authorization: None,
            body: Vec::new(),
        };
        let mut out = Vec::new();
        handle(&app, req, &mut out, || false).unwrap();
        let out = String::from_utf8(out).unwrap();
        let body: Value = serde_json::from_str(out.split("\r\n\r\n").nth(1).unwrap()).unwrap();
        assert_eq!(
            body,
            json!({"google_client_id": "cid", "api_key": false, "history": false, "search": false, "news": false, "weather": false, "wiki": false, "wiki_first": false})
        );
    }

    /// The last rating saved: its value, reasons and better reply.
    type RatingDetails = (i16, Vec<String>, Option<String>);
    /// User, kind, text, score, and whether a chat was attached.
    type FeedbackRow = (String, String, String, Option<i16>, bool);

    /// A `Store` in memory, which also keeps what `record` was given.
    #[derive(Default)]
    struct Memory {
        chats: Mutex<Vec<(String, String, String, Value)>>,
        ratings: Mutex<Vec<(String, String, i32, i16)>>,
        last_rating: Mutex<Option<RatingDetails>>,
        feedback: Mutex<Vec<FeedbackRow>>,
        events: Mutex<Vec<String>>,
        usage: Mutex<Vec<(User, i32)>>,
    }

    impl Store for Memory {
        fn chats(&self, user: &str) -> Result<Vec<crate::store::ChatSummary>, String> {
            let c = self.chats.lock().unwrap();
            Ok(c.iter()
                .filter(|r| r.0 == user)
                .map(|r| crate::store::ChatSummary {
                    id: r.1.clone(),
                    title: r.2.clone(),
                    updated_ms: 1,
                })
                .collect())
        }
        fn chat(&self, user: &str, id: &str) -> Result<Option<Value>, String> {
            let c = self.chats.lock().unwrap();
            Ok(c.iter()
                .find(|r| r.0 == user && r.1 == id)
                .map(|r| r.3.clone()))
        }
        fn put_chat(&self, user: &str, id: &str, title: &str, chat: &Value) -> Result<(), String> {
            let mut c = self.chats.lock().unwrap();
            c.retain(|r| !(r.0 == user && r.1 == id));
            c.push((user.into(), id.into(), title.into(), chat.clone()));
            Ok(())
        }
        fn delete_chat(&self, user: &str, id: &str) -> Result<(), String> {
            self.chats
                .lock()
                .unwrap()
                .retain(|r| !(r.0 == user && r.1 == id));
            Ok(())
        }
        fn rate(&self, user: &str, r: &Rating) -> Result<(), String> {
            let mut v = self.ratings.lock().unwrap();
            v.retain(|x| !(x.0 == user && x.1 == r.chat_id && x.2 == r.turn));
            if r.rating != 0 {
                v.push((user.into(), r.chat_id.into(), r.turn, r.rating));
            }
            *self.last_rating.lock().unwrap() = Some((
                r.rating,
                r.reasons.iter().map(|x| x.to_string()).collect(),
                r.better.map(str::to_owned),
            ));
            Ok(())
        }
        fn feedback(&self, user: &str, f: &Feedback) -> Result<(), String> {
            self.feedback.lock().unwrap().push((
                user.into(),
                f.kind.into(),
                f.text.into(),
                f.score,
                f.chat.is_some(),
            ));
            Ok(())
        }
        fn count(&self, event: &str) -> Result<(), String> {
            self.events.lock().unwrap().push(event.into());
            Ok(())
        }
        fn signed_in(&self, user: &User) -> Result<(), String> {
            self.events
                .lock()
                .unwrap()
                .push(format!("signed_in {}", user.id));
            Ok(())
        }
        fn report(&self) -> Result<Value, String> {
            self.events.lock().unwrap().push("report".into());
            Ok(json!({"ratings": []}))
        }
        fn record(&self, user: &User, u: &Usage) -> Result<(), String> {
            self.usage
                .lock()
                .unwrap()
                .push((user.clone(), u.completion_tokens));
            Ok(())
        }
    }

    /// Two users by Google token: `token-a` and `token-b`.
    fn app_with_store() -> (App, Arc<Memory>) {
        let store = Arc::new(Memory::default());
        let app = App {
            auth: Auth {
                api_key: None,
                google: Some((
                    "cid".into(),
                    Box::new(|t| {
                        let who = t.strip_prefix("token-")?;
                        Some(User {
                            id: format!("google:{who}"),
                            email: Some(format!("{who}@example.com")),
                        })
                    }),
                )),
            },
            store: Some(Arc::clone(&store) as Arc<dyn Store>),
            repeat_penalty: 1.0,
            ..app()
        };
        (app, store)
    }

    fn call(app: &App, method: &str, path: &str, token: Option<&str>, body: &str) -> (u16, Value) {
        let req = Request {
            method: method.into(),
            path: path.into(),
            authorization: token.map(|t| format!("Bearer {t}")),
            body: body.as_bytes().to_vec(),
        };
        let mut out = Vec::new();
        handle(app, req, &mut out, || false).unwrap();
        let out = String::from_utf8(out).unwrap();
        let (head, body) = out.split_once("\r\n\r\n").unwrap();
        let status = head.split(' ').nth(1).unwrap().parse().unwrap();
        (status, serde_json::from_str(body).unwrap_or(Value::Null))
    }

    const REPORT: &str = "/app/admin/feedback";

    #[test]
    fn admin_report_goes_to_listed_emails_only() {
        let (mut app, store) = app_with_store();
        app.auth.api_key = Some("k1".into());
        app.admins = admins("A@Example.com, c@example.com");
        for (token, expected) in [(None, 401), (Some("k1"), 403), (Some("token-b"), 403)] {
            assert_eq!(
                call(&app, "GET", REPORT, token, "").0,
                expected,
                "{token:?}"
            );
        }
        assert!(
            store.events.lock().unwrap().is_empty(),
            "the store was asked for someone who isn't an admin"
        );
        let (s, body) = call(&app, "GET", REPORT, Some("token-a"), "");
        assert_eq!((s, body), (200, json!({"ratings": []})));
        assert_eq!(call(&app, "POST", REPORT, Some("token-a"), "").0, 405);
        assert_eq!(call(&app, "GET", "/admin", None, "").0, 200);
    }

    #[test]
    fn admin_page_is_off_without_admins() {
        let (app, _) = app_with_store();
        assert_eq!(call(&app, "GET", REPORT, Some("token-a"), "").0, 404);
        assert_eq!(call(&app, "GET", "/admin", None, "").0, 404);
    }

    #[test]
    fn admin_report_is_refused_on_an_open_server() {
        let (mut app, _) = app_with_store();
        app.auth = Auth::default();
        app.admins = admins("a@example.com");
        assert_eq!(call(&app, "GET", REPORT, None, "").0, 403);
    }

    /// The events of a streamed reply, without the closing `[DONE]`.
    fn events(app: &App, token: &str, body: &Value) -> Vec<Value> {
        let req = Request {
            method: "POST".into(),
            path: "/v1/completions".into(),
            authorization: Some(format!("Bearer {token}")),
            body: body.to_string().into_bytes(),
        };
        let mut out = Vec::new();
        handle(app, req, &mut out, || false).unwrap();
        let out = String::from_utf8(out).unwrap();
        out.split("\n\n")
            .filter_map(|e| serde_json::from_str(e.split_once("data: ")?.1).ok())
            .collect()
    }

    #[test]
    fn experts_go_to_admins_only() {
        let (mut app, _) = app_with_store();
        app.auth.api_key = Some("k1".into());
        app.admins = admins("a@example.com");
        let body = json!({"prompt": "Hello", "max_tokens": 3, "stream": true, "experts": true});
        for (token, expected) in [("k1", 403), ("token-b", 403), ("token-a", 200)] {
            let status = call(
                &app,
                "POST",
                "/v1/completions",
                Some(token),
                &body.to_string(),
            );
            assert_eq!(status.0, expected, "{token}");
            let model = call(&app, "GET", "/v1/models", Some(token), "").1;
            assert_eq!(
                model["data"][0]["experts"].is_object(),
                expected == 200,
                "{token}"
            );
        }
    }

    #[test]
    fn experts_come_with_the_text_and_change_none_of_it() {
        let (mut app, _) = app_with_store();
        app.admins = admins("a@example.com");
        let plain = json!({"prompt": "Hello", "max_tokens": 8, "stream": true, "temperature": 0,
            "stream_options": {"include_usage": true}});
        let mut traced = plain.clone();
        traced["experts"] = json!(true);
        let text = |e: &[Value]| -> String {
            e.iter()
                .filter_map(|e| e["choices"][0]["text"].as_str())
                .collect()
        };
        let with = events(&app, "token-a", &traced);
        // Someone else's reply, right after an admin's.
        let without = events(&app, "token-b", &plain);
        assert_eq!(text(&with), text(&without));
        assert!(without.iter().all(|e| e.get("experts").is_none()));

        let grid = &call(&app, "GET", "/v1/models", Some("token-a"), "").1["data"][0]["experts"];
        let per_token = 2 * (grid["layers"].as_u64().unwrap() * grid["used"].as_u64().unwrap());
        let tokens: Vec<&Vec<Value>> = with
            .iter()
            .filter_map(|e| e["experts"].as_array())
            .flatten()
            .map(|t| t.as_array().unwrap())
            .collect();
        let written = with
            .iter()
            .find_map(|e| e["usage"]["completion_tokens"].as_u64());
        assert_eq!(Some(tokens.len() as u64), written);
        for t in tokens {
            assert_eq!(t.len() as u64, per_token);
            for pair in t.chunks(2) {
                assert!(pair[0].as_u64().unwrap() < grid["experts"].as_u64().unwrap());
                assert!(pair[1].as_u64().unwrap() <= 100);
            }
        }
    }

    #[test]
    fn experts_need_a_stream_without_tools() {
        let (mut app, _) = app_with_store();
        app.admins = admins("a@example.com");
        let tools = json!([{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {}}}}]);
        let hi = json!([{"role": "user", "content": "hi"}]);
        for body in [
            json!({"messages": hi, "max_tokens": 1, "experts": true}),
            json!({"messages": hi, "max_tokens": 1, "experts": "yes", "stream": true}),
            json!({"messages": hi, "max_tokens": 1, "experts": true, "stream": true, "tools": tools}),
        ] {
            let path = "/v1/chat/completions";
            let status = call(&app, "POST", path, Some("token-a"), &body.to_string()).0;
            assert_eq!(status, 400, "{body}");
        }
    }

    #[test]
    fn admins_are_split_and_lowercased() {
        assert_eq!(admins(" A@x.com,,b@x.com ,"), ["a@x.com", "b@x.com"]);
    }

    #[test]
    fn chats_are_kept_per_user() {
        let (app, _) = app_with_store();
        let chat = r#"{"title":"Hello","turns":[{"role":"user","text":"hi"}]}"#;
        assert_eq!(call(&app, "PUT", "/app/chats/c-1", None, chat).0, 401);
        assert_eq!(
            call(&app, "PUT", "/app/chats/c-1", Some("token-a"), chat).0,
            200
        );
        let (s, list) = call(&app, "GET", "/app/chats", Some("token-a"), "");
        assert_eq!((s, &list["data"][0]["title"]), (200, &json!("Hello")));
        let (s, got) = call(&app, "GET", "/app/chats/c-1", Some("token-a"), "");
        assert_eq!((s, got["turns"][0]["text"].as_str()), (200, Some("hi")));
        // Another user sees none of it, and can't delete it.
        assert_eq!(
            call(&app, "GET", "/app/chats", Some("token-b"), "").1,
            json!({"data": []})
        );
        assert_eq!(
            call(&app, "GET", "/app/chats/c-1", Some("token-b"), "").0,
            404
        );
        assert_eq!(
            call(&app, "DELETE", "/app/chats/c-1", Some("token-b"), "").0,
            200
        );
        assert_eq!(
            call(&app, "GET", "/app/chats/c-1", Some("token-a"), "").0,
            200
        );
        assert_eq!(
            call(&app, "DELETE", "/app/chats/c-1", Some("token-a"), "").0,
            200
        );
        assert_eq!(
            call(&app, "GET", "/app/chats/c-1", Some("token-a"), "").0,
            404
        );
    }

    #[test]
    fn chat_requests_are_checked() {
        let (app, _) = app_with_store();
        let a = Some("token-a");
        for bad in [
            "/app/chats/",
            "/app/chats/a%2Fb",
            "/app/chats/a.b",
            "/app/nothing",
        ] {
            assert_eq!(call(&app, "GET", bad, a, "").0, 404, "{bad}");
        }
        let long = format!("/app/chats/{}", "x".repeat(65));
        assert_eq!(call(&app, "GET", &long, a, "").0, 404);
        assert_eq!(call(&app, "PUT", "/app/chats/c", a, "[1]").0, 400);
        assert_eq!(
            call(&app, "PUT", "/app/chats/c", a, r#"{"turns":[]}"#).0,
            400
        );
        assert_eq!(call(&app, "POST", "/app/chats/c", a, "{}").0, 405);
        let huge = format!(r#"{{"title":"t","x":"{}"}}"#, "y".repeat(MAX_CHAT_BYTES));
        assert_eq!(call(&app, "PUT", "/app/chats/c", a, &huge).0, 413);
        // Without a store the page keeps chats itself.
        assert_eq!(
            call(&app_without_auth(), "GET", "/app/chats", None, "").0,
            404
        );
    }

    fn app_without_auth() -> App {
        app()
    }

    #[test]
    fn ratings_are_kept_and_taken_back() {
        let (app, store) = app_with_store();
        let a = Some("token-a");
        let rate = |r: i64| {
            json!({"chat_id": "c-1", "turn": 1, "rating": r,
                "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]})
            .to_string()
        };
        assert_eq!(call(&app, "PUT", "/app/ratings", a, &rate(-1)).0, 200);
        assert_eq!(call(&app, "PUT", "/app/ratings", a, &rate(1)).0, 200);
        assert_eq!(
            *store.ratings.lock().unwrap(),
            [("google:a".to_owned(), "c-1".to_owned(), 1, 1)]
        );
        assert_eq!(call(&app, "PUT", "/app/ratings", a, &rate(0)).0, 200);
        assert!(store.ratings.lock().unwrap().is_empty());
        for bad in [
            json!({"chat_id": "c-1", "turn": 1, "rating": 2, "messages": []}),
            json!({"chat_id": "c/1", "turn": 1, "rating": 1, "messages": []}),
            json!({"chat_id": "c-1", "turn": -1, "rating": 1, "messages": []}),
            json!({"chat_id": "c-1", "turn": 1, "rating": 1}),
            json!({"chat_id": "c-1", "turn": 1, "rating": 1, "messages": [], "comment": 5}),
            json!({"chat_id": "c-1", "turn": 1, "rating": -1, "messages": [], "reasons": ["rude"]}),
            json!({"chat_id": "c-1", "turn": 1, "rating": -1, "messages": [], "reasons": "other"}),
            json!({"chat_id": "c-1", "turn": 1, "rating": -1, "messages": [],
                "reasons": ["other", "other"]}),
            json!({"chat_id": "c-1", "turn": 1, "rating": -1, "messages": [],
                "better": "x".repeat(MAX_TEXT_CHARS + 1)}),
        ] {
            assert_eq!(
                call(&app, "PUT", "/app/ratings", a, &bad.to_string()).0,
                400,
                "{bad}"
            );
        }
    }

    #[test]
    fn visits_and_sign_ins_are_counted() {
        let (app, store) = app_with_store();
        let event = |e: &str| json!({"event": e}).to_string();
        // Before signing in.
        assert_eq!(call(&app, "POST", "/events", None, &event("page")).0, 200);
        assert_eq!(
            call(&app, "POST", "/events", None, &event("signin_shown")).0,
            200
        );
        assert_eq!(
            call(&app, "POST", "/events", None, &event("signed_in")).0,
            400
        );
        assert_eq!(call(&app, "POST", "/events", None, "nonsense").0, 400);
        assert_eq!(call(&app, "GET", "/events", None, "").0, 405);
        assert_eq!(call(&app, "POST", "/app/signin", None, "{}").0, 401);
        assert_eq!(
            call(&app, "POST", "/app/signin", Some("token-a"), "{}").0,
            200
        );
        // The count runs on a thread of its own.
        for _ in 0..100 {
            if store.events.lock().unwrap().len() == 3 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let mut events = store.events.lock().unwrap().clone();
        events.sort();
        assert_eq!(events, ["page", "signed_in google:a", "signin_shown"]);
        assert_eq!(
            call(&app_without_auth(), "POST", "/events", None, &event("page")).0,
            404
        );
    }

    #[test]
    fn a_bad_rating_keeps_its_reasons_and_better_reply() {
        let (app, store) = app_with_store();
        let body = json!({"chat_id": "c-1", "turn": 1, "rating": -1, "messages": [],
            "comment": "wrong city", "reasons": ["wrong_facts", "language"],
            "better": "The capital is Dodoma."});
        assert_eq!(
            call(
                &app,
                "PUT",
                "/app/ratings",
                Some("token-a"),
                &body.to_string()
            )
            .0,
            200
        );
        assert_eq!(
            *store.last_rating.lock().unwrap(),
            Some((
                -1,
                vec!["wrong_facts".to_owned(), "language".to_owned()],
                Some("The capital is Dodoma.".to_owned())
            ))
        );
    }

    #[test]
    fn feedback_is_kept_and_checked() {
        let (app, store) = app_with_store();
        let a = Some("token-a");
        let post = |v: Value| call(&app, "POST", "/app/feedback", a, &v.to_string()).0;
        assert_eq!(
            call(
                &app,
                "POST",
                "/app/feedback",
                None,
                r#"{"kind":"idea","text":"x"}"#
            )
            .0,
            401
        );
        assert_eq!(
            post(json!({"kind": "idea", "text": "Add voice input"})),
            200
        );
        assert_eq!(
            post(json!({"kind": "problem", "text": "Slow", "chat": {"turns": []}})),
            200
        );
        assert_eq!(
            post(json!({"kind": "survey", "text": "", "score": 4, "again": "maybe"})),
            200
        );
        assert_eq!(
            *store.feedback.lock().unwrap(),
            [
                (
                    "google:a".into(),
                    "idea".into(),
                    "Add voice input".into(),
                    None,
                    false
                ),
                (
                    "google:a".into(),
                    "problem".into(),
                    "Slow".into(),
                    None,
                    true
                ),
                (
                    "google:a".into(),
                    "survey".into(),
                    String::new(),
                    Some(4),
                    false
                ),
            ]
        );
        for bad in [
            json!({"kind": "rant", "text": "x"}),
            json!({"kind": "idea", "text": "  "}),
            json!({"kind": "idea"}),
            json!({"kind": "idea", "text": "x".repeat(MAX_TEXT_CHARS + 1)}),
            json!({"kind": "survey", "text": ""}),
            json!({"kind": "survey", "text": "", "score": 6}),
            json!({"kind": "survey", "text": "", "score": 3, "again": "never"}),
            json!({"kind": "idea", "text": "x", "chat": "all of it"}),
        ] {
            assert_eq!(post(bad.clone()), 400, "{bad}");
        }
        let huge = json!({"kind": "idea", "text": "x", "chat": {"t": "y".repeat(MAX_CHAT_BYTES)}});
        assert_eq!(post(huge), 413);
        assert_eq!(store.feedback.lock().unwrap().len(), 3);
    }

    #[test]
    fn completions_are_recorded_with_who_asked() {
        let (app, store) = app_with_store();
        let body = json!({"prompt": "Hello", "max_tokens": 3, "temperature": 0}).to_string();
        assert_eq!(
            call(&app, "POST", "/v1/completions", Some("token-a"), &body).0,
            200
        );
        // Written off the request's thread.
        for _ in 0..200 {
            if !store.usage.lock().unwrap().is_empty() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let usage = store.usage.lock().unwrap();
        assert_eq!(usage.len(), 1);
        assert_eq!(usage[0].0.email.as_deref(), Some("a@example.com"));
        assert!(usage[0].1 >= 1);
    }

    fn post(body: Value) -> Request {
        Request {
            method: "POST".into(),
            path: "/v1/completions".into(),
            authorization: None,
            body: body.to_string().into_bytes(),
        }
    }

    /// Accepts `room` bytes, then fails as a timed-out socket write would.
    struct Stalling<'a> {
        app: &'a App,
        room: usize,
        locked_writes: usize,
    }

    impl Write for Stalling<'_> {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
            self.locked_writes += usize::from(self.app.sessions.idle().is_empty());
            if b.len() > self.room {
                return Err(std::io::ErrorKind::TimedOut.into());
            }
            self.room -= b.len();
            Ok(b.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn prompts_go_to_the_cache_they_continue_and_others_to_the_oldest() {
        let s = Sessions::new(&app().engine, 128, 2, 1);
        let run = |p: &[u32]| std::mem::replace(&mut s.lease(p).session().tokens, p.to_vec());
        let decision = |q: u32| [&[1; 20][..], &[q; 3]].concat();
        assert!(run(&decision(5)).is_empty());
        // A reply that starts as the decision does, but only that, takes the other cache.
        let reply = [&[1; 4][..], &[6; 9]].concat();
        assert!(run(&reply).is_empty());
        assert_eq!(run(&decision(7)), decision(5));
        assert_eq!(run(&[8, 8]), reply);
        assert_eq!(run(&decision(9)), decision(7));
    }

    #[test]
    fn completed_response_is_written_without_the_session_lock() {
        let app = app();
        let mut w = Stalling {
            app: &app,
            room: usize::MAX,
            locked_writes: 0,
        };
        let req = post(json!({"prompt": "hello", "max_tokens": 2, "seed": 1}));
        handle(&app, req, &mut w, || false).unwrap();
        assert_eq!(w.locked_writes, 0);
    }

    #[test]
    fn rejected_request_is_written_without_the_session_lock() {
        let app = app();
        let mut w = Stalling {
            app: &app,
            room: usize::MAX,
            locked_writes: 0,
        };
        let req = post(json!({"prompt": "hello", "temperature": 5}));
        handle(&app, req, &mut w, || false).unwrap();
        assert_eq!(w.locked_writes, 0);
    }

    #[test]
    fn stream_headers_are_written_without_the_session_lock() {
        let app = app();
        let held = app.sessions.lease(&[]);
        // The session is busy, so a client must still get headers before its turn comes: run
        // only up to the failure on the first write, which the held lock must not block.
        let mut w = Stalling {
            app: &app,
            room: 0,
            locked_writes: 0,
        };
        let req = post(json!({"prompt": "hello", "stream": true}));
        assert!(handle(&app, req, &mut w, || false).is_err());
        drop(held);
    }

    #[test]
    fn stalled_stream_stops_generating_and_frees_the_session() {
        let app = app();
        // Room for the SSE headers and a few events, far less than a full generation needs.
        let mut w = Stalling {
            app: &app,
            room: 1024,
            locked_writes: 0,
        };
        let req = post(json!({"prompt": "hello", "stream": true, "seed": 1}));
        handle(&app, req, &mut w, || false).unwrap();
        let sessions = app.sessions.idle();
        let sess = sessions.first().expect("session released");
        assert!(sess.tokens.len() < sess.max_ctx, "{}", sess.tokens.len());
    }

    /// Says when it is first written an event with text, then waits to be let go.
    struct Paused {
        reached: Option<std::sync::mpsc::Sender<()>>,
        go: std::sync::mpsc::Receiver<()>,
    }

    impl Write for Paused {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
            let text = String::from_utf8_lossy(b).contains("\"text\"");
            if let Some(tx) = text.then(|| self.reached.take()).flatten() {
                tx.send(()).unwrap();
                let _ = self.go.recv();
            }
            Ok(b.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn a_second_request_is_answered_while_the_first_is_being_written() {
        let mut app = app();
        app.sessions = Sessions::new(&app.engine, 128, 1, 2);
        let app = &app;
        let (reached, at_text) = std::sync::mpsc::channel();
        let (go, wait) = std::sync::mpsc::channel();
        std::thread::scope(|s| {
            s.spawn(move || {
                let mut w = Paused {
                    reached: Some(reached),
                    go: wait,
                };
                let req = post(json!({"prompt": "hello", "stream": true, "seed": 1}));
                handle(app, req, &mut w, || false).unwrap();
            });
            at_text.recv().unwrap();
            assert_eq!(app.sessions.idle().len(), 1);
            let mut out = Vec::new();
            let req = post(json!({"prompt": "other", "max_tokens": 2}));
            handle(app, req, &mut out, || false).unwrap();
            assert!(String::from_utf8_lossy(&out).starts_with("HTTP/1.1 200"));
            go.send(()).unwrap();
        });
        assert_eq!(app.sessions.idle().len(), 2);
    }

    #[test]
    fn a_request_past_the_limit_waits_though_a_cache_is_free() {
        let s = &Sessions::new(&app().engine, 128, 3, 2);
        let (a, _b) = (s.lease(&[1]), s.lease(&[2]));
        let ran = &std::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|t| {
            t.spawn(move || {
                let _third = s.lease(&[3]);
                ran.store(true, Ordering::SeqCst);
            });
            std::thread::sleep(std::time::Duration::from_millis(30));
            assert!(!ran.load(Ordering::SeqCst));
            drop(a);
        });
        assert!(ran.load(Ordering::SeqCst));
    }

    #[test]
    fn disconnected_client_gets_no_response_and_no_generation() {
        let app = app();
        let mut w = Vec::new();
        let req = post(json!({"prompt": "hello", "seed": 1}));
        handle(&app, req, &mut w, || true).unwrap();
        assert!(w.is_empty());
        assert!(app.sessions.idle()[0].tokens.is_empty());
    }
}
