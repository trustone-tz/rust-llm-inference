//! `rli-server`: OpenAI-compatible HTTP API over one loaded model.

mod api;
#[cfg(feature = "google-auth")]
mod google;
mod http;
#[cfg(feature = "history")]
mod pg;
mod search;
mod store;
mod tool_examples;
mod tool_stream;
mod weather;
mod wiki;
mod wikidata;

use api::{App, Auth, IdTokenCheck, Sessions};
use rli_models::Engine;
use std::io::Read;
use std::net::{TcpListener, TcpStream};
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};
use store::Store;

/// Cloud Run gives a server 30 s to start.
const PRELOAD_LIMIT: Duration = Duration::from_secs(20);

const USAGE: &str = "\
usage: rli-server migrate
       rli-server -m <model.gguf> [--host 127.0.0.1] [--port 8080] [--ctx 4096] [--gpu-layers N]
                  [--threads N] [--repack] [--coarse-acts] [--fp4-acts] [--draft <small.gguf>]
                  [--draft-tokens 4] [--lookup N] [--prompt-cache <dir>] [--prompt-cache-gb 4]
                  [--expert-cache-gb N] [--repeat-penalty 1.0] [--stop-loops] [--linebreak-lists]
                  [--sessions 1] [--parallel 1] [--batch] [--preload]
                  [--search | --news-tool] [--search-lang en-TZ] [--search-country TZ] [--search-results 6]
                  [--search-days 7] [--weather-tool] [--weather-city \"Dar es Salaam\"]
                  [--wiki | --wiki-tool] [--wiki-results 3] [--wiki-chars 800]
                  [--tool-examples]

--gpu-layers defaults to all layers when built with a GPU backend; 0 = CPU only.
--expert-cache-gb is the memory for the experts of an MoE model larger than the GPU's memory
(Metal), the rest being read from disk as they are needed; by default what a 5 GB margin leaves.
--repack copies Q4_K weights into a layout x86 decodes faster from, for about their size in
extra memory.
--coarse-acts quantizes CPU prompt activations with one scale per 256 values, not per 32: faster
for K-quant models on ARM, less accurate.
--fp4-acts runs NVFP4 prompts on FP4 tensor cores (CUDA, RTX 50 series) with 4-bit activations,
as llama.cpp does: faster over long prompts, much less accurate than the int8 default.
--threads defaults to one CPU thread per logical core.
--repeat-penalty is the repetition penalty of a request that doesn't set `repeat_penalty`: each
token among the last 64 has its logit divided by it (a negative logit multiplied). 1, the default, is
none, as OpenAI's API has; a small model that loops can be given a little, such as 1.05.
--stop-loops ends a reply that repeats one piece (up to 64 tokens) at least 4 times and over 96 tokens or
more, token for token, or a piece with letters in it at least 24 times with only its numbers changing
(line 1, line 2, ...). For small models; it would also cut such a repetition that was asked for.
--linebreak-lists puts each numbered-list item on its own line when the model ran them together on
one line (\"1. a 2. b 3. c\"). A streaming text filter; bullets already break, so numbered only.
--draft speculates with a smaller model of the same vocabulary (Qwen3-0.6B for a larger Qwen3):
it guesses --draft-tokens tokens a pass, which the model checks in one pass. Replies stay the
model's own (at temperature 0 the same text, above it the same distribution); only their speed
changes.
--lookup guesses up to N tokens a pass from the conversation instead, without another model: where
the reply's last 8 tokens stood before, what followed them there. For replies that repeat what
was read, as a coding agent's edits do. The default is 12 for Qwen4 with every layer on Metal,
else 0, none.
--prompt-cache keeps evaluated prompts on disk (CPU and Metal), so one that starts like an earlier
one, as every conversation of a coding agent does, goes on from there, after a restart too. It
takes at most --prompt-cache-gb, the least recently used going first; the files hold what the
prompts say, readable by their owner only.
--sessions keeps the caches of the last N prompts that don't go on from each other, each with
memory for up to --ctx tokens. 2 suits the chat page's tools, whose decisions all start with the
same examples: with 1, the replies between them evict those.
--parallel answers up to N requests at once instead of one after another. They take turns at the
model, so a short one no longer waits for a long one to end, but together they are no faster. Each
has a session of its own (--sessions is raised to N), with its memory.
--batch has the replies that --parallel runs share the model's passes instead of taking turns while
they are written (prompts still do). Qwen4 and Novaki with every layer on Metal only. Worth it for a
model that fits in memory (Novaki: four at once 2.5x one's speed); Qwen4-35B-A3B on a 24 GB Mac gained
1.3x with four and nothing with two. A reply may be worded differently from the same one written alone.
--preload reads the model into memory before serving, for 20 s at most, so that the first request
doesn't wait for the disk. For a model that fits in memory.
--search searches Google News for the user's last message before each chat reply and puts the
headlines found, with today's date, ahead of it, asking for an answer from them only (needs a build
with --features search). Every question then goes to Google. A request with `\"search\": false`
skips it; a request with tools never searches. Replies carry the headlines in a `sources` field.
--news-tool searches only when the model asks: the chat page offers it news search as a tool where
the reader has let it use tools, and Google gets the model's search words, never a message by itself.
--weather-tool offers the model the weather the same way (needs --features search): Open-Meteo gets the
town's name, --weather-city where a question names none. Its free API is for non-commercial use.
--wiki looks the user's last message up on Wikipedia before each chat reply (Swahili Wikipedia first
for a Swahili question, then English) and puts the openings of the articles found ahead of it, as
--search does with headlines; every question then goes to Wikipedia. --wiki-tool looks up only when
the model asks, through the chat page's search_wikipedia tool: Wikipedia gets the model's search
words. Both need --features search. --wiki-results articles go in, each cut to about --wiki-chars.
--tool-examples puts a few example exchanges before a chat request that offers tools named read or write,
so that Novaki (minigpt-hybrid) calls them for a coding agent. They count as prompt tokens. A request with
`\"tool_examples\": false` goes without.
--search-lang and --search-country choose the Google News edition (Google's hl and gl; sw for
Swahili), --search-results how many headlines go in, --search-days how recent they must be.

Endpoints: GET / (chat page), GET /healthz, GET /livez, GET /v1/models,
POST /v1/chat/completions, POST /v1/completions

With RLI_API_KEY set in the environment, /v1/* requires `Authorization: Bearer <key>`; the chat
page asks for the key in its settings. With RLI_GOOGLE_CLIENT_ID (an OAuth client ID; needs a
build with --features google-auth), it also accepts Google ID tokens issued to that client, and the
page shows a Sign in with Google button. Either credential then works.

With DATABASE_URL (a Postgres URL; needs a build with --features history), the chat page keeps
each user's chats on the server, under /app/*, with their ratings of replies, and every
completion's token counts are recorded with who asked. DB_MAX_CONNECTIONS caps the connections
(default 5). `rli-server migrate` creates or updates the tables, from DATABASE_URL_DIRECT or else
DATABASE_URL, and exits.

With RLI_ADMIN_EMAILS too (addresses separated by commas; needs Google sign-in and DATABASE_URL),
GET /admin shows those accounts every user's ratings and feedback.
";

/// For the whole request, not each read: a client sending a byte every few seconds would
/// otherwise hold its thread indefinitely.
const READ_TIMEOUT: Duration = Duration::from_secs(30);
/// Connections served at once, each a thread; those waiting for a session hold their body.
/// More are answered 503 at once.
const MAX_CONNECTIONS: usize = 64;
/// A client that stops reading fails its next write after this long, which ends its generation
/// and frees its session.
const WRITE_TIMEOUT: Duration = Duration::from_secs(30);

struct Args {
    model: String,
    host: String,
    port: u16,
    ctx: usize,
    gpu_layers: Option<usize>,
    expert_cache_gb: Option<usize>,
    repack: bool,
    coarse_acts: bool,
    fp4_acts: bool,
    draft: Option<String>,
    draft_tokens: usize,
    lookup: Option<usize>,
    sessions: usize,
    parallel: usize,
    batch: bool,
    preload: bool,
    stop_loops: bool,
    linebreak_lists: bool,
    prompt_cache: Option<String>,
    prompt_cache_gb: u64,
    repeat_penalty: f32,
    search: bool,
    news_tool: bool,
    weather_tool: bool,
    wiki: bool,
    wiki_tool: bool,
    wiki_url: String,
    wikidata_url: String,
    wiki_results: usize,
    wiki_chars: usize,
    tool_examples: bool,
    weather_city: String,
    weather_urls: [String; 2],
    search_url: String,
    search_lang: String,
    search_country: String,
    search_results: usize,
    search_days: u32,
}

fn parse_args() -> Result<Args, String> {
    let mut it = std::env::args().skip(1);
    let mut a = Args {
        model: String::new(),
        host: "127.0.0.1".into(),
        port: 8080,
        ctx: 4096,
        gpu_layers: None,
        expert_cache_gb: None,
        repack: false,
        coarse_acts: false,
        fp4_acts: false,
        draft: None,
        draft_tokens: 4,
        lookup: None,
        sessions: 1,
        parallel: 1,
        batch: false,
        preload: false,
        stop_loops: false,
        linebreak_lists: false,
        prompt_cache: None,
        prompt_cache_gb: 4,
        repeat_penalty: 1.0,
        search: false,
        news_tool: false,
        weather_tool: false,
        wiki: false,
        wiki_tool: false,
        wiki_url: wiki::WIKIPEDIA.into(),
        wikidata_url: wikidata::WIKIDATA.into(),
        wiki_results: 3,
        wiki_chars: 800,
        tool_examples: false,
        weather_city: "Dar es Salaam".into(),
        weather_urls: weather::OPEN_METEO.map(String::from),
        search_url: search::GOOGLE_NEWS.into(),
        search_lang: "en-TZ".into(),
        search_country: "TZ".into(),
        search_results: 6,
        search_days: 7,
    };
    let mut model = None;
    while let Some(flag) = it.next() {
        let mut val = || it.next().ok_or_else(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "-m" | "--model" => model = Some(val()?),
            "--host" => a.host = val()?,
            "--port" => a.port = val()?.parse().map_err(|_| "--port: invalid value")?,
            "-c" | "--ctx" => a.ctx = val()?.parse().map_err(|_| "--ctx: invalid value")?,
            "--gpu-layers" => {
                a.gpu_layers = Some(val()?.parse().map_err(|_| "--gpu-layers: invalid value")?)
            }
            "--expert-cache-gb" => {
                a.expert_cache_gb = Some(
                    val()?
                        .parse()
                        .map_err(|_| "--expert-cache-gb: invalid value")?,
                )
            }
            "--repack" => a.repack = true,
            "--coarse-acts" => a.coarse_acts = true,
            "--fp4-acts" => a.fp4_acts = true,
            "--draft" => a.draft = Some(val()?),
            "--lookup" => a.lookup = Some(val()?.parse().map_err(|_| "--lookup: invalid value")?),
            "--draft-tokens" => {
                a.draft_tokens = val()?
                    .parse()
                    .map_err(|_| "--draft-tokens: invalid value")?
            }
            "--sessions" => {
                a.sessions = val()?
                    .parse()
                    .ok()
                    .filter(|&n| n > 0)
                    .ok_or("--sessions: must be a positive integer")?
            }
            "--parallel" => {
                a.parallel = val()?
                    .parse()
                    .ok()
                    .filter(|&n| n > 0)
                    .ok_or("--parallel: must be a positive integer")?
            }
            "--batch" => a.batch = true,
            "--preload" => a.preload = true,
            "--stop-loops" => a.stop_loops = true,
            "--linebreak-lists" => a.linebreak_lists = true,
            "--prompt-cache" => a.prompt_cache = Some(val()?),
            "--prompt-cache-gb" => {
                a.prompt_cache_gb = val()?
                    .parse()
                    .map_err(|_| "--prompt-cache-gb: invalid value")?
            }
            "--repeat-penalty" => {
                a.repeat_penalty = val()?
                    .parse()
                    .ok()
                    .filter(|p: &f32| p.is_finite() && *p > 0.0)
                    .ok_or("--repeat-penalty: must be a positive number")?
            }
            "-t" | "--threads" => {
                let n = val()?.parse().map_err(|_| "--threads: invalid value")?;
                rli_models::set_threads(n)?
            }
            "--search" => a.search = true,
            "--news-tool" => a.news_tool = true,
            "--weather-tool" => a.weather_tool = true,
            "--wiki" => a.wiki = true,
            "--wiki-tool" => a.wiki_tool = true,
            // Not in the usage: for the tests; `{lang}` becomes en or sw.
            "--wiki-url" => a.wiki_url = val()?,
            "--wikidata-url" => a.wikidata_url = val()?,
            "--wiki-results" => {
                a.wiki_results = val()?
                    .parse()
                    .ok()
                    .filter(|&n| (1..=10).contains(&n))
                    .ok_or("--wiki-results: 1 to 10")?
            }
            "--wiki-chars" => {
                a.wiki_chars = val()?
                    .parse()
                    .ok()
                    .filter(|&n| (100..=4000).contains(&n))
                    .ok_or("--wiki-chars: 100 to 4000")?
            }
            "--tool-examples" => a.tool_examples = true,
            "--weather-city" => a.weather_city = val()?,
            // As --search-url: one address for both questions.
            "--weather-url" => {
                let url = val()?;
                a.weather_urls = [url.clone(), url]
            }
            // Not in the usage: for the tests, which serve a feed of their own.
            "--search-url" => a.search_url = val()?,
            "--search-lang" => a.search_lang = val()?,
            "--search-country" => a.search_country = val()?,
            "--search-results" => {
                a.search_results = val()?
                    .parse()
                    .ok()
                    .filter(|&n| n > 0)
                    .ok_or("--search-results: must be a positive integer")?
            }
            "--search-days" => {
                a.search_days = val()?
                    .parse()
                    .ok()
                    .filter(|&n| n > 0)
                    .ok_or("--search-days: must be a positive integer")?
            }
            "-h" | "--help" => return Err(String::new()),
            other => return Err(format!("unknown argument {other:?}")),
        }
    }
    a.model = model.ok_or("--model is required")?;
    Ok(a)
}

/// Reads `stream` until `until`, each read's timeout set to the time left.
struct Deadline<'a> {
    stream: &'a TcpStream,
    until: Instant,
}

impl Read for Deadline<'_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let left = self.until.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(std::io::ErrorKind::TimedOut.into());
        }
        self.stream.set_read_timeout(Some(left))?;
        self.stream.read(buf)
    }
}

/// A connection's place under `MAX_CONNECTIONS`, given back when its thread ends, panicking or not.
struct Slot(Arc<AtomicUsize>);

impl Drop for Slot {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

fn serve(app: &App, mut stream: TcpStream) {
    if let Err(e) = stream.set_write_timeout(Some(WRITE_TIMEOUT)) {
        eprintln!("connection error: {e}");
        return;
    }
    let deadline = Deadline {
        stream: &stream,
        until: Instant::now() + READ_TIMEOUT,
    };
    let json = "application/json";
    let result = match http::read_request(deadline) {
        Ok(req) => api::handle(app, req, &mut &stream, || http::peer_gone(&stream)),
        Err(http::ParseError::Closed) => Ok(()),
        Err(http::ParseError::TooLarge) => http::respond(
            &mut stream,
            413,
            json,
            &api::error_body("request too large"),
        ),
        Err(http::ParseError::LengthRequired) => http::respond(
            &mut stream,
            411,
            json,
            &api::error_body("send the body with Content-Length, not Transfer-Encoding"),
        ),
        Err(http::ParseError::Malformed(m)) => {
            http::respond(&mut stream, 400, json, &api::error_body(m))
        }
    };
    if let Err(e) = result {
        eprintln!("connection error: {e}");
    }
}

#[cfg(feature = "google-auth")]
fn google_check(client_id: String) -> Result<(String, IdTokenCheck), String> {
    let g = google::GoogleAuth::new(client_id);
    let id = g.client_id().to_owned();
    Ok((id, Box::new(move |t| g.verify(t).ok())))
}

#[cfg(not(feature = "google-auth"))]
fn google_check(_: String) -> Result<(String, IdTokenCheck), String> {
    Err("RLI_GOOGLE_CLIENT_ID needs rli-server built with --features google-auth".into())
}

fn env(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.is_empty())
}

#[cfg(feature = "history")]
fn open_store(url: String) -> Result<Arc<dyn Store>, String> {
    let max = match env("DB_MAX_CONNECTIONS") {
        Some(n) => n.parse().map_err(|_| "DB_MAX_CONNECTIONS: invalid value")?,
        None => 5,
    };
    Ok(Arc::new(pg::Pg::new(url, max)?))
}

#[cfg(not(feature = "history"))]
fn open_store(_: String) -> Result<Arc<dyn Store>, String> {
    Err("DATABASE_URL needs rli-server built with --features history".into())
}

#[cfg(feature = "history")]
fn migrate() -> Result<(), String> {
    let url = env("DATABASE_URL_DIRECT")
        .or_else(|| env("DATABASE_URL"))
        .ok_or("migrate needs DATABASE_URL_DIRECT or DATABASE_URL")?;
    let n = pg::migrate(&url)?;
    eprintln!("migrate: {n} step(s) applied");
    Ok(())
}

#[cfg(not(feature = "history"))]
fn migrate() -> Result<(), String> {
    Err("migrate needs rli-server built with --features history".into())
}

fn run(a: Args) -> Result<(), String> {
    // Before the model, which can take minutes to load, so a build without search says so at once.
    if a.search && a.news_tool {
        return Err(
            "--search searches before every reply, --news-tool only when the model asks: give one"
                .into(),
        );
    }
    if a.wiki && a.wiki_tool {
        return Err(
            "--wiki looks up before every reply, --wiki-tool only when the model asks: give one"
                .into(),
        );
    }
    if a.wiki && a.search {
        return Err("--search and --wiki both go before every reply: give one".into());
    }
    let search = (a.search || a.news_tool)
        .then(|| {
            search::Search::new(
                a.search_url.clone(),
                a.search_lang.clone(),
                a.search_country.clone(),
                a.search_results,
                a.search_days,
            )
        })
        .transpose()?;
    let wiki = (a.wiki || a.wiki_tool)
        .then(|| {
            wiki::Wiki::new(
                a.wiki_url.clone(),
                a.wikidata_url.clone(),
                a.wiki_results,
                a.wiki_chars,
            )
        })
        .transpose()?;
    let weather = a
        .weather_tool
        .then(|| weather::Weather::new(a.weather_urls.clone(), a.weather_city.clone()))
        .transpose()?;
    let mut engine = Engine::load(&a.model).map_err(|e| format!("{}: {e}", a.model))?;
    if a.tool_examples && engine.template != rli_models::ChatTemplate::Hybrid {
        return Err("--tool-examples is for Novaki's chat format (minigpt-hybrid)".into());
    }
    if let Some(w) =
        rli_models::backend::attach_default(&mut engine.model, a.gpu_layers, a.expert_cache_gb)
            .map_err(|e| e.to_string())?
    {
        eprintln!("warning: {w}");
    }
    engine.model.coarse_acts = a.coarse_acts;
    engine.model.fp4_acts = a.fp4_acts;
    if a.repack {
        match engine.model.repack() {
            0 => eprintln!("warning: --repack does nothing here: it needs Q4_K weights and AVX2"),
            n => eprintln!("repacked:  {} MiB of weights copied", n >> 20),
        }
    }
    if let Some(w) = &engine.template_warning {
        eprintln!("warning: {w}");
    }
    let mut draft_name = String::new();
    if let Some(path) = &a.draft {
        let mut d = Engine::load(path).map_err(|e| format!("{path}: {e}"))?;
        if let Some(w) = rli_models::backend::attach_default(&mut d.model, a.gpu_layers, None)
            .map_err(|e| e.to_string())?
        {
            eprintln!("warning: draft: {w}");
        }
        d.model.coarse_acts = a.coarse_acts;
        d.model.fp4_acts = a.fp4_acts;
        draft_name = format!(", draft {} ({} a pass)", d.model_name, a.draft_tokens);
        engine
            .set_draft(d, a.draft_tokens)
            .map_err(|e| format!("--draft: {e}"))?;
    }
    engine.set_stop_loops(a.stop_loops);
    engine.set_linebreak_lists(a.linebreak_lists);
    if a.batch && a.parallel < 2 {
        return Err("--batch: needs --parallel 2 or more".into());
    }
    engine
        .set_batch(a.batch)
        .map_err(|e| format!("--batch: {e}"))?;
    let lookup = a.lookup.unwrap_or_else(|| engine.default_lookup());
    engine
        .set_lookup(lookup)
        .map_err(|e| format!("--lookup: {e}"))?;
    if lookup > 0 && a.draft.is_none() {
        draft_name = format!(", guessing {lookup} tokens a pass from the text");
    }
    if let Some(dir) = &a.prompt_cache {
        let max = a.prompt_cache_gb.saturating_mul(1 << 30);
        let c = rli_models::PromptCache::open(dir, max, &engine.model, &a.model)
            .map_err(|e| format!("--prompt-cache: {e}"))?;
        engine.prompt_cache = Some(c);
    }
    if a.preload {
        let start = Instant::now();
        let gguf = engine.model.gguf();
        let mib = gguf.preload(PRELOAD_LIMIT) >> 20;
        let secs = start.elapsed().as_secs_f64();
        eprintln!("preloaded: {mib} MiB of the model in {secs:.1} s");
    }
    let max_ctx = a.ctx.min(engine.model.cfg.n_ctx_train);
    let sessions = Sessions::new(&engine, max_ctx, a.sessions, a.parallel);
    // From the environment, not a flag, so the key isn't in the process list.
    let auth = Auth {
        api_key: env("RLI_API_KEY"),
        google: env("RLI_GOOGLE_CLIENT_ID").map(google_check).transpose()?,
    };
    let auth_note = match (&auth.api_key, &auth.google) {
        (None, None) => "",
        (Some(_), None) => ", API key required",
        (None, Some(_)) => ", Google sign-in required",
        (Some(_), Some(_)) => ", Google sign-in or API key required",
    };
    let app = Arc::new(App {
        max_ctx,
        sessions,
        engine,
        auth,
        chat_page: api::chat_page(env("RLI_CHAT_BRAND").as_deref())
            .map_err(|e| format!("RLI_CHAT_BRAND: {e}"))?,
        store: env("DATABASE_URL").map(open_store).transpose()?,
        repeat_penalty: a.repeat_penalty,
        search,
        search_first: a.search,
        weather,
        wiki,
        wiki_first: a.wiki,
        tool_examples: a.tool_examples,
        admins: env("RLI_ADMIN_EMAILS").map_or_else(Vec::new, |l| api::admins(&l)),
    });
    if !app.admins.is_empty() && (app.store.is_none() || app.auth.google.is_none()) {
        return Err("RLI_ADMIN_EMAILS needs DATABASE_URL and RLI_GOOGLE_CLIENT_ID".into());
    }
    let store_note = if app.store.is_some() {
        ", chats kept in Postgres"
    } else {
        ""
    };
    let search_note = match &app.search {
        Some(s) => format!(
            ", news search {} (Google News {}, {})",
            if app.search_first {
                "before each reply"
            } else {
                "when the model asks"
            },
            s.lang,
            s.country
        ),
        None => String::new(),
    };
    let listener = TcpListener::bind((a.host.as_str(), a.port))
        .map_err(|e| format!("bind {}:{}: {e}", a.host, a.port))?;
    let addr = listener.local_addr().map_err(|e| e.to_string())?;
    let backend = app
        .engine
        .model
        .accelerator()
        .map_or("cpu".into(), |(n, l)| format!("{n}, {l} layers"));
    eprintln!(
        "serving {} [{backend}{draft_name}] on http://{addr}{auth_note}{store_note}{search_note}",
        app.engine.model_name
    );
    let warming = Arc::clone(&app);
    std::thread::spawn(move || warming.warm());
    let open = Arc::new(AtomicUsize::new(0));
    for stream in listener.incoming() {
        match stream {
            Ok(mut s) => {
                if open.fetch_add(1, Ordering::AcqRel) >= MAX_CONNECTIONS {
                    open.fetch_sub(1, Ordering::AcqRel);
                    // A few bytes into a fresh socket's buffer: this doesn't block the loop.
                    let _ = s.set_write_timeout(Some(Duration::from_secs(1)));
                    let _ = http::respond(
                        &mut s,
                        503,
                        "application/json",
                        &api::error_body("too many connections"),
                    );
                    continue;
                }
                let (app, slot) = (Arc::clone(&app), Slot(Arc::clone(&open)));
                std::thread::spawn(move || {
                    let _slot = slot;
                    serve(&app, s);
                });
            }
            Err(e) => eprintln!("accept failed: {e}"),
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    if std::env::args().nth(1).as_deref() == Some("migrate") {
        return match migrate() {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::FAILURE
            }
        };
    }
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            if !e.is_empty() {
                eprintln!("error: {e}\n");
            }
            eprint!("{USAGE}");
            return ExitCode::FAILURE;
        }
    };
    match run(args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
