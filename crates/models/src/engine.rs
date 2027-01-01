//! Model + tokenizer + chat template, and the token generation loop shared by the CLI and server.

use crate::chat::{self, ChatDefaults, ChatTemplate, Message, RenderOpts, Rendered};
use crate::list_format::ListFormatter;
use crate::lookup::Lookup;
use crate::model::qwen4::MAX_MARKS;
use crate::model::{Model, Routing, Session};
use crate::prompt_cache::PromptCache;
use crate::sampler::{Dist, Sampler, SamplerConfig};
use crate::stop::{StopMatcher, counts_on, loops};
use crate::tokenizer::Tokenizer;
use crate::tools::{Constraint, Grammar, TokenTable, ToolFormat};
use crate::turns::{Job, Turn, Turns};
use rli_gguf::{Error, Gguf, Result};
use std::path::Path;
use std::sync::{Arc, OnceLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

pub struct Engine {
    pub model: Model,
    pub tokenizer: Tokenizer,
    pub template: ChatTemplate,
    pub chat_defaults: ChatDefaults,
    /// Set when `template` is a guess, for binaries to show if they use chat formatting.
    pub template_warning: Option<String>,
    pub model_name: String,
    stop: Vec<u32>,
    /// The vocabulary as bytes, for constrained tool calls; built on first use.
    token_table: OnceLock<TokenTable>,
    draft: Option<Draft>,
    lookup: usize,
    /// See [`Engine::set_batch`].
    batch: bool,
    /// See [`Engine::set_stop_loops`].
    stop_loops: bool,
    /// See [`Engine::set_linebreak_lists`].
    linebreak_lists: bool,
    /// Keeps evaluated prompts on disk, for sessions that start with the same tokens.
    pub prompt_cache: Option<PromptCache>,
    /// Whose pass runs next, of the replies [`Engine::generate`] is writing.
    turns: Turns,
}

/// A smaller model with the same vocabulary, whose guesses at the next tokens
/// [`Engine::generate`] checks in one pass of the main model.
struct Draft {
    model: Model,
    /// The most tokens it guesses a pass.
    tokens: usize,
}

#[derive(Clone, Debug, Default)]
pub struct GenParams {
    pub max_tokens: usize,
    pub sampler: SamplerConfig,
    /// Generation ends before the first of these appears in the output.
    pub stop: Vec<String>,
    /// Restricts what `<tool_call>` blocks in the reply can contain to calls of these tools.
    pub tools: Option<Arc<Grammar>>,
    /// Record the experts the reply's tokens are sent to, not the prompt's: `on_text` finds those
    /// of the text it is given in [`Model::take_trace`], and [`GenOutput::trace`] has what is left,
    /// that of tokens without text. Such a reply lets no other have a pass until it ends. Turns
    /// guessing off, so that every pass is a token of the reply (`tools` would still force several).
    pub trace: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Finish {
    /// End-of-turn token generated, or a stop string reached.
    Stop,
    /// `max_tokens` or the context limit was reached.
    Length,
    /// `is_cancelled` or the token callback asked to stop.
    Cancelled,
}

#[derive(Clone, Debug)]
pub struct GenOutput {
    pub text: String,
    pub prompt_tokens: usize,
    /// Prompt tokens actually evaluated (the rest were reused from the session's KV cache).
    pub prompt_evaluated: usize,
    pub completion_tokens: usize,
    /// Tokens guessed ahead, by a draft or from the text before, and how many of them stood.
    pub guessed: usize,
    pub guesses_kept: usize,
    pub finish: Finish,
    pub prefill_secs: f64,
    pub decode_secs: f64,
    /// See [`GenParams::trace`].
    pub trace: Vec<Routing>,
}

/// Tokens a recurrent state must run again before a pass of their own is worth it.
const SPLIT_MIN: usize = 32;

/// What is left of a prompt after its last full pass goes into that pass if it is at most this long,
/// where a pass can keep the state it had on the way ([`Model::marks`]): alone, 46 tokens took 0.7 s
/// with Qwen4-35B-A3B's experts streamed, and 0.1 that way.
pub(crate) const PROMPT_REST: usize = 1024;

/// Fewer tokens than this are not worth the threads of [`Model::touch`].
const TOUCH_MIN: usize = 64;

/// The share of a draft's recent guesses that must stand for [`Engine::generate`] to keep
/// drafting: about where a batch pass of 1.6-2x a token's time pays for itself.
const MIN_DRAFT_RATE: f32 = 0.6;
/// Most passes it goes without the draft while the draft keeps missing.
const MAX_DRAFT_PAUSE: usize = 16;
/// See [`Engine::default_lookup`].
const LOOKUP_TOKENS: usize = 12;

/// End-of-turn markers used by common chat formats, in addition to the declared EOS/EOT.
const STOP_TOKENS: [&str; 7] = [
    "</s>",
    "<|end_of_turn|>",
    "<|im_end|>",
    "<|eot_id|>",
    "<|end_of_text|>",
    "<|endoftext|>",
    "<|end|>",
];

impl Engine {
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let gguf = Gguf::open(path)?;
        let tokenizer = Tokenizer::from_gguf(&gguf)?;
        let jinja = gguf.get("tokenizer.chat_template").and_then(|v| v.as_str());
        // minimal-llm's hybrid carries no Jinja: its format is its architecture's.
        let hybrid =
            gguf.get("general.architecture").and_then(|v| v.as_str()) == Some("minigpt-hybrid");
        let detected = if hybrid {
            Some(ChatTemplate::Hybrid)
        } else {
            jinja.and_then(ChatTemplate::detect)
        };
        let template = detected.unwrap_or(ChatTemplate::ChatMl);
        let chat_defaults = if hybrid {
            ChatDefaults {
                tools: Some(ToolFormat::Hermes),
                ..ChatDefaults::default()
            }
        } else {
            jinja.map_or_else(ChatDefaults::default, |j| {
                ChatDefaults::from_jinja(template, j)
            })
        };
        let template_warning = detected.is_none().then(|| {
            let problem = if jinja.is_some() {
                "has an unrecognized chat template"
            } else {
                "has no chat template"
            };
            format!("model {problem}; assuming ChatML, so chat output may be wrong")
        });
        let model_name = gguf
            .get("general.name")
            .and_then(|v| v.as_str())
            .map(str::to_owned)
            .unwrap_or_else(|| {
                path.file_stem()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_default()
            });
        let mut stop: Vec<u32> = tokenizer.eos.into_iter().collect();
        if let Some(eot) = gguf
            .get("tokenizer.ggml.eot_token_id")
            .and_then(|v| v.as_u64())
        {
            stop.push(eot as u32);
        }
        stop.extend(
            STOP_TOKENS
                .iter()
                .filter_map(|s| tokenizer.token_id(s))
                .filter(|&id| tokenizer.is_control(id)),
        );
        stop.sort_unstable();
        stop.dedup();
        let model = Model::load(gguf)?;
        if model.n_vocab() != tokenizer.vocab_size() {
            return Err(Error::Format(format!(
                "{} tokens but {} embedding rows",
                tokenizer.vocab_size(),
                model.n_vocab()
            )));
        }
        Ok(Self {
            model,
            tokenizer,
            template,
            chat_defaults,
            template_warning,
            model_name,
            stop,
            token_table: OnceLock::new(),
            draft: None,
            lookup: 0,
            batch: false,
            stop_loops: false,
            linebreak_lists: false,
            prompt_cache: None,
            turns: Turns::default(),
        })
    }

    /// Speculates with `draft` (loaded, its backend attached): it guesses `tokens` tokens a
    /// pass. At temperature 0 the replies stay what this model alone writes, up to float
    /// rounding (a batch is evaluated in a different order than one token); above it they are
    /// drawn from the same distribution, though not the same text for a seed.
    pub fn set_draft(&mut self, draft: Engine, tokens: usize) -> std::result::Result<(), String> {
        let (a, b) = (&self.tokenizer, &draft.tokenizer);
        let same = a.vocab_size() == b.vocab_size()
            && draft.model.n_vocab() == self.model.n_vocab()
            && (0..a.vocab_size() as u32)
                .all(|i| a.token_str(i) == b.token_str(i) && a.is_special(i) == b.is_special(i));
        if !same {
            return Err(format!(
                "{} doesn't have {}'s vocabulary",
                draft.model_name, self.model_name
            ));
        }
        if self.model.logit_rows() < 2 {
            return Err("this backend can't check drafted tokens in one pass".into());
        }
        if tokens == 0 {
            return Err("a draft must guess at least one token".into());
        }
        self.draft = Some(Draft {
            model: draft.model,
            tokens,
        });
        Ok(())
    }

    /// Guesses up to `tokens` tokens a pass from the text before them ([`Lookup`]), where no
    /// draft model does; 0 for none. Replies are then as [`Engine::set_draft`] has them.
    pub fn set_lookup(&mut self, tokens: usize) -> std::result::Result<(), String> {
        if tokens > 0 && self.model.logit_rows() < 2 {
            return Err("this backend can't check guessed tokens in one pass".into());
        }
        self.lookup = tokens;
        Ok(())
    }

    /// Replies written at the same time share their passes, a token (and its guesses) of each in one,
    /// instead of taking turns; prompts still take turns. Such a pass rounds differently from a
    /// token's own, so a reply may be worded otherwise than alone.
    pub fn set_batch(&mut self, on: bool) -> std::result::Result<(), String> {
        if on && !self.model.batches() {
            return Err("only Qwen4 with every layer on Metal takes several replies a pass".into());
        }
        if on && self.draft.is_some() {
            return Err("a draft model takes one reply at a time".into());
        }
        self.batch = on;
        Ok(())
    }

    /// Ends a reply that has begun to repeat one piece over and over, also one with only its numbers
    /// changing, as with an end-of-turn token. For small models: it would also cut a long repetition
    /// that was asked for.
    pub fn set_stop_loops(&mut self, on: bool) {
        self.stop_loops = on;
    }

    /// Puts each numbered-list item on its own line when the model ran them together inline
    /// ("1. a 2. b"). A streaming text filter over the reply; bullets already break, so only
    /// numbered markers are touched. See [`crate::list_format`].
    pub fn set_linebreak_lists(&mut self, on: bool) {
        self.linebreak_lists = on;
    }

    /// What to give [`Engine::set_lookup`] unless told otherwise: 12 for Qwen4 with every layer on
    /// Metal, the only place it has been measured (replies that repeat a file 2.3x as fast, new text
    /// up to 3% slower), else 0.
    pub fn default_lookup(&self) -> usize {
        let m = &self.model;
        let metal = cfg!(all(feature = "metal", target_os = "macos"));
        if metal && m.all_accelerated() && m.cfg.qwen4.is_some() {
            LOOKUP_TOKENS
        } else {
            0
        }
    }

    /// [`Model::warm`] while no reply is being written.
    pub fn warm(&self) -> bool {
        let _turn = self.turns.when_idle();
        self.model.warm()
    }

    pub fn new_session(&self, max_ctx: usize) -> Session {
        let max_ctx = max_ctx.min(self.model.cfg.n_ctx_train);
        let mut s = self.model.new_session(max_ctx);
        s.draft = self
            .draft
            .as_ref()
            .map(|d| Box::new(d.model.new_session(max_ctx)));
        s
    }

    /// Up to `room` tokens the draft expects after `tokens` and `batch` (which its session `ds`
    /// is brought up to first): `d.tokens` of its own choosing (`true`), each followed by the
    /// text a tool call's grammar then forces (`false`), as `generate` would add it. None
    /// without a draft.
    ///
    /// With no `sampler` the guesses are the draft's argmax. With one, each is drawn from the
    /// draft's distribution after the sampler's transforms, which is returned with it, and a
    /// stop token drawn ends the guesses as the last of them, for `generate` to check too.
    fn propose(
        &self,
        ds: &mut Session,
        mut c: Option<&mut Constraint>,
        mut sampler: Option<&mut Sampler>,
        tokens: &[u32],
        batch: &[u32],
        room: usize,
    ) -> (Vec<(u32, bool)>, Vec<Dist>) {
        let Some(d) = &self.draft else {
            return (Vec::new(), Vec::new());
        };
        let all = || tokens.iter().chain(batch).copied();
        let total = tokens.len() + batch.len();
        let common = ds.tokens.iter().zip(all()).take_while(|(a, b)| **a == *b);
        let keep = common.count().min(total - 1);
        ds.truncate(keep, d.model.cfg.kv_dim());
        let rest: Vec<u32> = all().skip(keep).collect();
        let mut logits = d
            .model
            .forward_batch(ds, &rest, true)
            .expect("logits requested");
        let mut out = Vec::new();
        let mut dists = Vec::new();
        let mut history: Vec<u32> = match sampler {
            Some(_) => all().collect(),
            None => Vec::new(),
        };
        for i in 0..d.tokens {
            if let Some(c) = c.as_deref_mut() {
                c.mask(&mut logits);
            }
            let t = match sampler.as_deref_mut() {
                None => argmax(&logits),
                Some(s) => {
                    // Whether a position gets a guess must not depend on the guess drawn.
                    if out.len() >= room {
                        break;
                    }
                    let q = s.probs(&mut logits, &history);
                    let t = s.pick(&q);
                    dists.push(q);
                    if self.is_stop(t) {
                        out.push((t, true));
                        break;
                    }
                    t
                }
            };
            if out.len() >= room || self.is_stop(t) {
                break;
            }
            out.push((t, true));
            let mut fresh = vec![t];
            if let Some(c) = c.as_deref_mut() {
                c.advance(t);
                let forced = c.jump(|s| self.tokenizer.encode(s, false, false), room - out.len());
                out.extend(forced.iter().map(|&f| (f, false)));
                fresh.extend(forced);
            }
            if sampler.is_some() {
                history.extend(&fresh);
            }
            // The last guess needs no logits; the next pass brings the session up to date.
            if i + 1 < d.tokens && out.len() < room {
                logits = d
                    .model
                    .forward_batch(ds, &fresh, true)
                    .expect("logits requested");
            }
        }
        (out, dists)
    }

    /// The chat prompt for `messages`, with today's date (UTC) where the template wants one.
    pub fn render_chat(&self, messages: &[Message], opts: &RenderOpts) -> Rendered {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        self.template
            .render_with(messages, &self.chat_defaults, &chat::format_date(now), opts)
    }

    pub fn chat_tokens(&self, messages: &[Message]) -> Vec<u32> {
        self.chat_tokens_with(messages, &RenderOpts::default())
    }

    pub fn chat_tokens_with(&self, messages: &[Message], opts: &RenderOpts) -> Vec<u32> {
        let p = self.render_chat(messages, opts);
        self.tokenizer
            .encode_rendered(&p.text, self.tokenizer.add_bos, &p.untrusted, &p.opaque)
    }

    pub fn token_table(&self) -> &TokenTable {
        self.token_table
            .get_or_init(|| TokenTable::new(&self.tokenizer))
    }

    pub fn is_stop(&self, id: u32) -> bool {
        self.stop.binary_search(&id).is_ok()
    }

    /// [`Model::forward_rows`] in a pass that other replies may share.
    fn shared_rows(
        &self,
        turn: &mut Turn<'_>,
        sess: &mut Session,
        tokens: &[u32],
        rows: usize,
    ) -> Vec<f32> {
        let max_ctx = sess.max_ctx;
        let job = Job {
            sess: std::mem::replace(sess, Session::placeholder(max_ctx)),
            tokens: tokens.to_vec(),
            rows,
        };
        let done = turn.share(job, |jobs| {
            let lanes = jobs
                .iter_mut()
                .map(|j| (&mut j.sess, &j.tokens[..], j.rows));
            self.model.forward_many(&mut lanes.collect::<Vec<_>>())
        });
        let Some((back, logits)) = done else {
            *sess = self.model.new_session(max_ctx);
            panic!("the pass this reply shared failed");
        };
        *sess = back;
        logits
    }

    /// Generates a continuation of `prompt` (the full token sequence, BOS included).
    ///
    /// If the session already holds a prefix of `prompt`, that prefix's KV cache is reused.
    /// `on_text` receives decoded text as it becomes valid UTF-8 and returns `false` to cancel.
    /// `is_cancelled` is polled before any work, between prompt slices and before each token, so
    /// a caller that has lost interest doesn't need text to arrive to stop. Cancelling leaves the
    /// session consistent: a retry reuses what was evaluated.
    ///
    /// Several threads may each write a reply at once, in a session of their own: they take turns
    /// at the model, pass by pass, and each writes what it would alone. The times in the output
    /// include the others' turns; `on_text` holds up no reply but its own.
    pub fn generate(
        &self,
        sess: &mut Session,
        prompt: &[u32],
        params: &GenParams,
        is_cancelled: impl Fn() -> bool,
        mut on_text: impl FnMut(&str) -> bool,
    ) -> GenOutput {
        let mut turn = self.turns.join();
        turn.take();
        // Before truncating: a request cancelled while queued, or one that can't fit, must not
        // evict the cached prefix.
        let fits = !prompt.is_empty() && prompt.len() <= sess.max_ctx;
        let cancelled = is_cancelled();
        if cancelled || !fits {
            return GenOutput {
                text: String::new(),
                prompt_tokens: prompt.len(),
                prompt_evaluated: 0,
                completion_tokens: 0,
                guessed: 0,
                guesses_kept: 0,
                finish: if cancelled {
                    Finish::Cancelled
                } else {
                    Finish::Length
                },
                prefill_secs: 0.0,
                decode_secs: 0.0,
                trace: Vec::new(),
            };
        }
        // A traced reply that panicked may have left it on.
        self.model.set_trace(false);
        let t0 = Instant::now();
        let kv_dim = self.model.cfg.kv_dim();
        // Always re-evaluate at least the last prompt token: its logits are not cached.
        let reusable = |sess: &Session| {
            let pairs = sess.tokens.iter().zip(&prompt[..prompt.len() - 1]);
            pairs.take_while(|(a, b)| a == b).count()
        };
        let cache = self.prompt_cache.as_ref();
        if let Some(c) = cache {
            let keep = reusable(sess);
            c.restore(&self.model, sess, prompt, keep);
        }
        let keep = reusable(sess);
        // A recurrent state may have to start earlier than `keep`.
        let from = sess.resume_at(keep);
        // Then a pass ends at `keep` and leaves a checkpoint there: prompts that share a beginning
        // go on from its very end from the third on.
        let split = keep - from >= SPLIT_MIN && self.model.accelerator().is_none();
        let start = if split { from } else { keep };
        sess.truncate(start, kv_dim);

        let mut out = GenOutput {
            text: String::new(),
            prompt_tokens: prompt.len(),
            prompt_evaluated: prompt.len() - from,
            completion_tokens: 0,
            guessed: 0,
            guesses_kept: 0,
            finish: Finish::Length,
            prefill_secs: 0.0,
            decode_secs: 0.0,
            trace: Vec::new(),
        };
        let to_eval = &prompt[start..];
        let mut evaluated = 0;
        let mut last = None;
        while evaluated < to_eval.len() {
            let left = to_eval.len() - evaluated;
            // A short rest goes with the pass before it.
            let rest = if self.model.marks() { PROMPT_REST } else { 0 };
            let slice = self.model.prompt_slice();
            let mut n = if left <= slice + rest { left } else { slice };
            if start + evaluated < keep {
                n = n.min(keep - start - evaluated);
            }
            // The cache gets the state at the end of every block: that of a pass, or on its way.
            let mut marks = Vec::new();
            if let Some((c, to)) = cache.map(|c| (c, c.to_boundary(start + evaluated)))
                && to < n
            {
                if n < left {
                    n -= (n - to) % c.block();
                }
                marks.extend((to..n).step_by(c.block()));
                if !self.model.marks() || marks.len() > MAX_MARKS {
                    (n, marks) = (to, Vec::new());
                }
            }
            let slice = &to_eval[evaluated..evaluated + n];
            if evaluated > 0 {
                turn.release();
                turn.take();
            }
            if evaluated > 0 && is_cancelled() {
                out.prompt_evaluated = start + evaluated - from;
                out.finish = Finish::Cancelled;
                out.prefill_secs = t0.elapsed().as_secs_f64();
                return out;
            }
            evaluated += slice.len();
            let (at, rows) = (sess.len(), usize::from(evaluated == to_eval.len()));
            // The first pass's own come first: it waits for them.
            let done = start + evaluated;
            let from = if evaluated == n { done - n } else { done };
            let to = done + self.model.prompt_slice() + PROMPT_REST;
            let soon = from..prompt.len().min(to);
            last = std::thread::scope(|s| {
                if soon.len() >= TOUCH_MIN {
                    s.spawn(|| self.model.touch(prompt, soon));
                }
                self.model.forward_marked(sess, slice, rows, &marks)
            });
            if let Some(c) = cache {
                for m in marks {
                    c.save(&self.model, sess, at + m);
                }
                c.save(&self.model, sess, sess.len());
            }
        }
        let mut logits = last.expect("logits requested");
        out.prefill_secs = t0.elapsed().as_secs_f64();

        if params.trace {
            self.model.set_trace(true);
        } else {
            turn.release();
        }
        let t1 = Instant::now();
        let mut sampler = Sampler::new(params.sampler.clone());
        let mut constraint = params
            .tools
            .as_deref()
            .map(|g| Constraint::new(g, self.token_table()));
        let mut pending: Vec<u8> = Vec::new();
        let mut stops = StopMatcher::new(&params.stop);
        let mut lister = self.linebreak_lists.then(ListFormatter::new);
        let mut stopped = false;
        let guess = !params.trace;
        let mut draft_sess = self.draft.as_ref().filter(|_| guess).and(sess.draft.take());
        let mut lookup = (guess && self.lookup > 0).then(Lookup::default);
        // Above temperature 0 the draft samples its guesses, from a stream of its own, and the
        // target keeps or replaces each by speculative sampling (`Sampler::verify`), so what is
        // written is distributed as without a draft. At 0 it guesses argmax, kept if the
        // target's argmax agrees.
        let sampling = params.sampler.temperature > 0.0;
        let mut draft_sampler = Sampler::new(SamplerConfig {
            seed: params.sampler.seed ^ 0xD1B5_4A32_D192_ED03,
            ..params.sampler.clone()
        });
        // A token already chosen for the next position, by a rejection's residual draw.
        let mut chosen = None;
        let mut draft_constraint = params
            .tools
            .as_deref()
            .map(|g| Constraint::new(g, self.token_table()));
        let vocab = self.model.n_vocab();
        // Checking guesses costs a batch pass, nearly the same for 2 rows as for 6 (Qwen3-14B
        // on Metal: 1.75x a one-token pass, 2.1x for 5), so a draft guesses all it may, and
        // only while enough of its recent guesses stand to pay for that: below that it waits
        // `backoff` passes, doubled each time it is still below, before trying again. Qwen3-0.6B
        // guesses ~86% of Qwen3-14B's tool calls and ~35% of its Swahili prose.
        let mut rate = 1.0f32;
        let (mut pause, mut backoff) = (0usize, 1);
        'tokens: loop {
            if out.completion_tokens >= params.max_tokens || sess.len() >= sess.max_ctx {
                out.finish = Finish::Length;
                break;
            }
            if is_cancelled() {
                out.finish = Finish::Cancelled;
                break;
            }
            let next = match chosen.take() {
                Some(t) => t,
                None => {
                    if let Some(c) = &mut constraint {
                        c.mask(&mut logits);
                    }
                    sampler.sample(&mut logits, &sess.tokens)
                }
            };
            if let Some(c) = &mut constraint {
                c.advance(next);
            }
            if self.is_stop(next) {
                out.finish = Finish::Stop;
                break;
            }
            // Inside a tool call, the text the schema leaves no choice over follows the token
            // sampled, all evaluated in one pass.
            let room =
                (params.max_tokens - out.completion_tokens).min(sess.max_ctx - sess.len()) - 1;
            let mut batch = vec![next];
            if let Some(c) = &mut constraint {
                batch.extend(c.jump(|s| self.tokenizer.encode(s, false, false), room));
            }
            // And the draft's guesses at what comes next, checked in the same pass.
            let room = room + 1 - batch.len();
            let shared = self.batch && !params.trace;
            if !shared {
                turn.take();
            }
            let drafting = pause == 0;
            pause = pause.saturating_sub(1);
            let (drafts, dists) = match (draft_sess.as_deref_mut(), &mut lookup) {
                (Some(ds), _) if room > 0 && drafting => {
                    if let (Some(dc), Some(c)) = (&mut draft_constraint, &constraint) {
                        dc.follow(c);
                    }
                    let dc = draft_constraint.as_mut();
                    let ds_sampler = sampling.then_some(&mut draft_sampler);
                    self.propose(ds, dc, ds_sampler, &sess.tokens, &batch, room)
                }
                (None, Some(l)) if room > 0 => {
                    let found = l.guess(&sess.tokens, &batch, self.lookup.min(room));
                    let found = found.iter().take_while(|&&t| !self.is_stop(t));
                    // As drawn from a draft that is sure of each.
                    found.map(|&t| ((t, true), vec![(t, 1.0)])).unzip()
                }
                _ => (Vec::new(), Vec::new()),
            };
            // A stop token the draft drew is checked against the last row, not evaluated.
            let evaluated =
                drafts.len() - usize::from(drafts.last().is_some_and(|d| self.is_stop(d.0)));
            let base = sess.len();
            let mut seq = batch.clone();
            seq.extend(drafts[..evaluated].iter().map(|d| d.0));
            let rows = if shared {
                self.shared_rows(&mut turn, sess, &seq, 1 + evaluated)
            } else {
                let rows = self.model.forward_rows(sess, &seq, 1 + evaluated);
                rows.expect("logits requested")
            };
            // The others go on while this one picks its next token and its client takes the text.
            if !params.trace {
                turn.release();
            }
            // A guess stands if the model would have chosen it there (at temperature 0), or
            // if `Sampler::verify` keeps it; the text forced after it stands with it. Row j is
            // the logits after `seq[batch.len() - 1 + j]`.
            let mut kept = batch.len();
            let (mut missed, mut hits) = (false, 0);
            let mut q = dists.iter();
            for &(tok, guessed) in &drafts {
                if guessed {
                    let row = kept - batch.len();
                    let mut l = rows[row * vocab..(row + 1) * vocab].to_vec();
                    if let Some(c) = &mut constraint {
                        c.mask(&mut l);
                    }
                    let history = &sess.tokens[..base + kept];
                    if sampling {
                        let p = sampler.probs(&mut l, history);
                        let q = q.next().expect("a distribution per guess");
                        if let Some(t) = sampler.verify(&p, q, tok) {
                            chosen = Some(t);
                            missed = true;
                            break;
                        }
                        if self.is_stop(tok) {
                            chosen = Some(tok);
                            hits += 1;
                            break;
                        }
                    } else if sampler.sample(&mut l, history) != tok {
                        missed = true;
                        break;
                    }
                    hits += 1;
                }
                if let Some(c) = &mut constraint {
                    c.advance(tok);
                }
                kept += 1;
            }
            if draft_sess.is_some() && !drafts.is_empty() {
                // Of the guesses checked: those that stood, and the one that didn't.
                rate = (rate + hits as f32 / (hits + usize::from(missed)) as f32) / 2.0;
                if rate < MIN_DRAFT_RATE {
                    pause = backoff;
                    backoff = (2 * backoff).min(MAX_DRAFT_PAUSE);
                } else {
                    backoff = 1;
                }
            }
            out.guessed += drafts.len();
            out.guesses_kept += kept - batch.len();
            sess.truncate(base + kept, kv_dim);
            logits = if drafts.is_empty() {
                rows
            } else {
                let row = kept - batch.len();
                rows[row * vocab..(row + 1) * vocab].to_vec()
            };
            for (i, &id) in seq[..kept].iter().enumerate() {
                out.completion_tokens += 1;
                self.tokenizer.decode_bytes(id, &mut pending);
                let valid = complete_utf8(&pending);
                if valid == 0 {
                    continue;
                }
                let chunk = String::from_utf8_lossy(&pending[..valid]).into_owned();
                pending.drain(..valid);
                let (ready, hit) = stops.push(&chunk);
                let wanted;
                if let Some(l) = lister.as_mut() {
                    let shaped = l.push(&ready);
                    out.text.push_str(&shaped);
                    wanted = shaped.is_empty() || on_text(&shaped);
                } else {
                    out.text.push_str(&ready);
                    wanted = ready.is_empty() || on_text(&ready);
                }
                if hit {
                    out.finish = Finish::Stop;
                    stopped = true;
                    // The token that completed the stop is counted but not kept.
                    sess.truncate(base + i, kv_dim);
                    break 'tokens;
                }
                if !wanted {
                    out.finish = Finish::Cancelled;
                    // Keep the KV cache consistent with the tokens actually produced.
                    sess.truncate(base + i + 1, kv_dim);
                    break 'tokens;
                }
            }
            if self.stop_loops && (loops(&sess.tokens[prompt.len()..]) || counts_on(&out.text)) {
                out.finish = Finish::Stop;
                break;
            }
        }
        if draft_sess.is_some() {
            sess.draft = draft_sess;
        }
        if !stopped {
            let rest = String::from_utf8_lossy(&pending).into_owned();
            let (ready, hit) = stops.push(&rest);
            let mut tail = ready.into_owned();
            if hit {
                out.finish = Finish::Stop;
            } else {
                tail.push_str(&stops.finish());
            }
            let shaped = match lister.as_mut() {
                Some(l) => l.push(&tail),
                None => tail,
            };
            if !shaped.is_empty() {
                on_text(&shaped);
                out.text.push_str(&shaped);
            }
        }
        // Flush any trailing partial marker the list formatter is still holding (it kept back a
        // few digits in case they grew into a marker); on a stop, this is the text before the stop.
        if let Some(mut l) = lister {
            let tail = l.finish();
            if !tail.is_empty() {
                on_text(&tail);
                out.text.push_str(&tail);
            }
        }
        out.decode_secs = t1.elapsed().as_secs_f64();
        if params.trace {
            out.trace = self.model.take_trace();
            self.model.set_trace(false);
        }
        if let Some(c) = cache {
            turn.take();
            c.save_usage(&self.model);
        }
        out
    }
}

fn argmax(l: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &v) in l.iter().enumerate() {
        if v > l[best] {
            best = i;
        }
    }
    best as u32
}

/// How many leading bytes of `pending` can be emitted: everything but an incomplete trailing
/// sequence, which waits for the next token. Invalid bytes are emitted (lossily) so a bad token
/// can't stall output, but only up to the end of the last one: a character that starts after it
/// and is still incomplete keeps waiting.
fn complete_utf8(pending: &[u8]) -> usize {
    let mut n = 0;
    loop {
        match std::str::from_utf8(&pending[n..]) {
            Ok(s) => return n + s.len(),
            Err(e) => match e.error_len() {
                None => return n + e.valid_up_to(),
                Some(bad) => n += e.valid_up_to() + bad,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::complete_utf8;

    #[test]
    fn complete_utf8_holds_back_an_unfinished_character_after_an_invalid_byte() {
        // 0x80 is invalid; E6 97 starts "日" (E6 97 A5) and must wait for its last byte.
        assert_eq!(complete_utf8(&[b'a', 0x80, 0xE6, 0x97]), 2);
        assert_eq!(complete_utf8("日".as_bytes()), 3);
        assert_eq!(complete_utf8(&[0xE6, 0x97]), 0);
        assert_eq!(complete_utf8(&[0x80, 0x80]), 2);
    }
}
