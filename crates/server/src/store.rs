//! What the chat page keeps for each user on the server: their chats, their ratings of replies,
//! their feedback, a record of every completion, and who signs in and how often the page is opened. `pg::Pg` keeps them in Postgres (feature `history`); with no
//! store the page keeps chats in the browser, and there are no ratings or records.

use serde_json::Value;

/// Who a request is from, as its credential says.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct User {
    /// `google:<sub>` for a Google sign-in, `api-key` for the API key, `anonymous` on an open server.
    pub id: String,
    pub email: Option<String>,
}

/// A chat in the list: the chat itself is the page's own JSON, stored and returned as it is.
pub struct ChatSummary {
    pub id: String,
    pub title: String,
    /// Milliseconds since the Unix epoch.
    pub updated_ms: i64,
}

/// A user's rating of one reply: `turn` is the reply's place in its chat, and `messages` the
/// conversation up to and including it, so the rating can be read without the chat.
#[cfg_attr(
    not(feature = "history"),
    allow(dead_code, reason = "only pg.rs reads every field")
)]
pub struct Rating<'a> {
    pub chat_id: &'a str,
    pub turn: i32,
    /// 1 or -1; 0 takes a rating back.
    pub rating: i16,
    pub messages: &'a Value,
    pub model: &'a str,
    pub comment: Option<&'a str>,
    /// What was wrong, from `REASONS` in api.rs.
    pub reasons: &'a [&'a str],
    /// What a good reply would have said, in the user's words.
    pub better: Option<&'a str>,
}

/// Feedback on the whole experience rather than one reply: a note, or the survey's answers.
#[cfg_attr(
    not(feature = "history"),
    allow(dead_code, reason = "only pg.rs reads every field")
)]
pub struct Feedback<'a> {
    /// `problem`, `idea`, `quality`, `other` or `survey`.
    pub kind: &'a str,
    pub text: &'a str,
    /// The survey's overall score, 1 to 5.
    pub score: Option<i16>,
    /// The survey's "would you use it again": `yes`, `maybe` or `no`.
    pub again: Option<&'a str>,
    /// The chat the user chose to attach, as the page keeps it.
    pub chat: Option<&'a Value>,
    pub model: &'a str,
}

/// One completion's numbers; never its text.
#[cfg_attr(
    not(feature = "history"),
    allow(dead_code, reason = "only pg.rs reads every field")
)]
pub struct Usage {
    pub model: String,
    pub prompt_tokens: i32,
    pub cached_tokens: i32,
    pub completion_tokens: i32,
    pub prompt_ms: f64,
    pub completion_ms: f64,
    pub finish: &'static str,
}

/// Every method but `report` acts on the given user's rows only.
pub trait Store: Send + Sync {
    fn chats(&self, user: &str) -> Result<Vec<ChatSummary>, String>;
    fn chat(&self, user: &str, id: &str) -> Result<Option<Value>, String>;
    fn put_chat(&self, user: &str, id: &str, title: &str, chat: &Value) -> Result<(), String>;
    fn delete_chat(&self, user: &str, id: &str) -> Result<(), String>;
    fn rate(&self, user: &str, rating: &Rating) -> Result<(), String>;
    fn feedback(&self, user: &str, feedback: &Feedback) -> Result<(), String>;
    /// Adds one to today's count of `event`, from `EVENTS` in api.rs.
    fn count(&self, event: &str) -> Result<(), String>;
    /// A Google sign-in: when the user was first and last seen and how often they signed in,
    /// and today's `signed_in` count.
    fn signed_in(&self, user: &User) -> Result<(), String>;
    fn record(&self, user: &User, usage: &Usage) -> Result<(), String>;
    /// Every user's ratings and feedback, with who came and how much they used it, as the JSON
    /// `admin.html` shows. For admins only: the caller checks.
    fn report(&self) -> Result<Value, String>;
}
