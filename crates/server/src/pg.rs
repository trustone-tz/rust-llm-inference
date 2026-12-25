//! `Store` in Postgres. Built for a pooler in transaction mode (Neon's PgBouncer): every call is one
//! transaction, so nothing depends on which server connection the pooler gives it.

use crate::store::{ChatSummary, Feedback, Rating, Store, Usage, User};
use postgres::{Client, Config, Transaction};
use serde_json::Value;
use std::str::FromStr;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;
use tokio_postgres_rustls::MakeRustlsConnect;

/// Waking a suspended Neon compute takes a few seconds.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);

/// The schema, one step per entry, applied in order by `migrate`. Never edit an applied step:
/// add another.
const MIGRATIONS: &[&str] = &[
    r"
CREATE TABLE chats (
    user_id    text        NOT NULL,
    id         text        NOT NULL,
    title      text        NOT NULL,
    data       jsonb       NOT NULL,
    updated_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (user_id, id)
);
CREATE TABLE ratings (
    user_id    text        NOT NULL,
    chat_id    text        NOT NULL,
    turn       integer     NOT NULL,
    rating     smallint    NOT NULL CHECK (rating IN (-1, 1)),
    messages   jsonb       NOT NULL,
    model      text        NOT NULL,
    comment    text,
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (user_id, chat_id, turn)
);
CREATE TABLE usage (
    id                bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    user_id           text        NOT NULL,
    email             text,
    model             text        NOT NULL,
    prompt_tokens     integer     NOT NULL,
    cached_tokens     integer     NOT NULL,
    completion_tokens integer     NOT NULL,
    prompt_ms         double precision NOT NULL,
    completion_ms     double precision NOT NULL,
    finish            text        NOT NULL,
    created_at        timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX usage_created_at ON usage (created_at);
",
    r"
ALTER TABLE ratings ADD COLUMN reasons text[] NOT NULL DEFAULT '{}',
                    ADD COLUMN better  text;
CREATE TABLE feedback (
    id         bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    user_id    text        NOT NULL,
    kind       text        NOT NULL CHECK (kind IN ('problem', 'idea', 'quality', 'other', 'survey')),
    text       text        NOT NULL,
    score      smallint    CHECK (score BETWEEN 1 AND 5),
    again      text        CHECK (again IN ('yes', 'maybe', 'no')),
    chat       jsonb,
    model      text        NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX feedback_created_at ON feedback (created_at);
",
    r"
CREATE TABLE visitors (
    user_id    text        PRIMARY KEY,
    email      text,
    first_seen timestamptz NOT NULL DEFAULT now(),
    last_seen  timestamptz NOT NULL DEFAULT now(),
    sign_ins   integer     NOT NULL DEFAULT 1
);
CREATE TABLE daily_counts (
    day   date    NOT NULL,
    event text    NOT NULL CHECK (event IN ('page', 'signin_shown', 'signed_in')),
    count integer NOT NULL,
    PRIMARY KEY (day, event)
);
",
];

/// What `report` returns, in one statement so that its lists and totals agree. The lists hold
/// the newest 200 rows and texts are cut, since a tester can store megabytes; the totals count
/// everything. API-key use is left out: visitors and replies are people's.
const REPORT: &str = r"
WITH people AS (
    SELECT user_id, max(email) AS email FROM (
        SELECT user_id, email FROM visitors
        UNION ALL SELECT user_id, email FROM usage
    ) seen WHERE email IS NOT NULL GROUP BY user_id
), rated AS (
    SELECT r.created_at, p.email, r.model, r.rating, r.reasons, r.comment, r.better,
           left(r.messages -> -2 ->> 'content', 10000) AS question,
           left(r.messages -> -1 ->> 'content', 10000) AS reply
    FROM ratings r LEFT JOIN people p USING (user_id)
    ORDER BY r.created_at DESC LIMIT 200
), notes AS (
    SELECT f.created_at, p.email, f.model, f.kind, f.text, f.score, f.again,
           f.chat IS NOT NULL AS has_chat
    FROM feedback f LEFT JOIN people p USING (user_id)
    ORDER BY f.created_at DESC LIMIT 200
), came AS (
    SELECT v.email, v.first_seen, v.last_seen, v.sign_ins,
           (SELECT count(*) FROM usage u WHERE u.user_id = v.user_id) AS replies,
           (SELECT count(*) FROM ratings r WHERE r.user_id = v.user_id) AS ratings
    FROM visitors v ORDER BY v.last_seen DESC LIMIT 200
), daily AS (
    SELECT d::date AS day,
           coalesce((SELECT count FROM daily_counts
                     WHERE day = d::date AND event = 'page'), 0) AS pages,
           coalesce((SELECT count FROM daily_counts
                     WHERE day = d::date AND event = 'signed_in'), 0) AS sign_ins,
           (SELECT count(*) FROM usage WHERE email IS NOT NULL
            AND created_at >= d AND created_at < d + interval '1 day') AS replies,
           (SELECT count(DISTINCT user_id) FROM usage WHERE email IS NOT NULL
            AND created_at >= d AND created_at < d + interval '1 day') AS people
    FROM generate_series(current_date - 13, current_date, interval '1 day') d
)
SELECT jsonb_build_object(
    'generated_at', now(),
    'totals', jsonb_build_object(
        'up', (SELECT count(*) FROM ratings WHERE rating = 1),
        'down', (SELECT count(*) FROM ratings WHERE rating = -1),
        'notes', (SELECT count(*) FROM feedback WHERE kind <> 'survey'),
        'surveys', (SELECT count(*) FROM feedback WHERE kind = 'survey'),
        'mean_score', (SELECT round(avg(score), 1) FROM feedback WHERE kind = 'survey'),
        'people', (SELECT count(*) FROM people),
        'replies', (SELECT count(*) FROM usage WHERE email IS NOT NULL)),
    'ratings', (SELECT coalesce(jsonb_agg(to_jsonb(rated) ORDER BY created_at DESC), '[]') FROM rated),
    'feedback', (SELECT coalesce(jsonb_agg(to_jsonb(notes) ORDER BY created_at DESC), '[]') FROM notes),
    'visitors', (SELECT coalesce(jsonb_agg(to_jsonb(came) ORDER BY last_seen DESC), '[]') FROM came),
    'daily', (SELECT coalesce(jsonb_agg(to_jsonb(daily) ORDER BY day DESC), '[]') FROM daily))
";

fn connect(url: &str) -> Result<Client, String> {
    let mut config = Config::from_str(url).map_err(|e| format!("database URL: {e}"))?;
    config.connect_timeout(CONNECT_TIMEOUT);
    let roots = rustls::RootCertStore::from_iter(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
    let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
    let tls = rustls::ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(|e| e.to_string())?
        .with_root_certificates(roots)
        .with_no_client_auth();
    config
        .connect(MakeRustlsConnect::new(tls))
        .map_err(|e| format!("connecting to the database: {e}"))
}

/// Applies the steps of `MIGRATIONS` the database doesn't have yet. Several at once (two
/// deploys) take turns on a lock.
pub fn migrate(url: &str) -> Result<usize, String> {
    let mut c = connect(url)?;
    let mut t = c.transaction().map_err(|e| e.to_string())?;
    let run = |t: &mut Transaction| -> Result<usize, postgres::Error> {
        t.batch_execute(
            "SELECT pg_advisory_xact_lock(7262011); \
             CREATE TABLE IF NOT EXISTS rli_migrations \
             (version integer PRIMARY KEY, applied_at timestamptz NOT NULL DEFAULT now())",
        )?;
        let done: i32 = t
            .query_one("SELECT count(*)::integer FROM rli_migrations", &[])?
            .get(0);
        let mut applied = 0;
        for (i, step) in MIGRATIONS.iter().enumerate().skip(done as usize) {
            t.batch_execute(step)?;
            t.execute(
                "INSERT INTO rli_migrations (version) VALUES ($1)",
                &[&(i as i32 + 1)],
            )?;
            applied += 1;
        }
        Ok(applied)
    };
    let applied = run(&mut t).map_err(|e| format!("migrating: {e}"))?;
    t.commit().map_err(|e| e.to_string())?;
    Ok(applied)
}

/// Connections made as they are needed, at most `max`, kept for the next call.
pub struct Pg {
    url: String,
    max: usize,
    /// Idle connections, and how many exist in all.
    pool: Mutex<(Vec<Client>, usize)>,
    freed: Condvar,
}

impl Pg {
    /// Connects nothing yet: the first call does, so a sleeping database never delays startup.
    pub fn new(url: String, max: usize) -> Result<Self, String> {
        Config::from_str(&url).map_err(|e| format!("database URL: {e}"))?;
        Ok(Pg {
            url,
            max: max.max(1),
            pool: Mutex::new((Vec::new(), 0)),
            freed: Condvar::new(),
        })
    }

    fn take(&self) -> Result<Client, String> {
        let mut p = self.pool.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(c) = p.0.pop() {
                return Ok(c);
            }
            if p.1 < self.max {
                p.1 += 1;
                drop(p);
                return connect(&self.url).inspect_err(|_| self.forget());
            }
            p = self.freed.wait(p).unwrap_or_else(|e| e.into_inner());
        }
    }

    fn give(&self, c: Client) {
        self.pool
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .0
            .push(c);
        self.freed.notify_one();
    }

    fn forget(&self) {
        self.pool.lock().unwrap_or_else(|e| e.into_inner()).1 -= 1;
        self.freed.notify_one();
    }

    /// Runs `f` in a transaction. A connection the database closed meanwhile (a compute that
    /// slept, a pooler restart) is replaced and the call tried once more.
    fn with<T>(
        &self,
        f: impl Fn(&mut Transaction) -> Result<T, postgres::Error>,
    ) -> Result<T, String> {
        for retry in [true, false] {
            let mut c = self.take()?;
            let r = c.transaction().and_then(|mut t| {
                let v = f(&mut t)?;
                t.commit()?;
                Ok(v)
            });
            if c.is_closed() {
                self.forget();
                if retry {
                    continue;
                }
            } else {
                self.give(c);
            }
            return r.map_err(|e| format!("database: {e}"));
        }
        unreachable!("the second attempt returns")
    }
}

impl Store for Pg {
    fn chats(&self, user: &str) -> Result<Vec<ChatSummary>, String> {
        self.with(|t| {
            let rows = t.query(
                "SELECT id, title, (extract(epoch FROM updated_at) * 1000)::bigint \
                 FROM chats WHERE user_id = $1 ORDER BY updated_at DESC",
                &[&user],
            )?;
            Ok(rows
                .iter()
                .map(|r| ChatSummary {
                    id: r.get(0),
                    title: r.get(1),
                    updated_ms: r.get(2),
                })
                .collect())
        })
    }

    fn chat(&self, user: &str, id: &str) -> Result<Option<Value>, String> {
        self.with(|t| {
            let row = t.query_opt(
                "SELECT data FROM chats WHERE user_id = $1 AND id = $2",
                &[&user, &id],
            )?;
            Ok(row.map(|r| r.get(0)))
        })
    }

    fn put_chat(&self, user: &str, id: &str, title: &str, chat: &Value) -> Result<(), String> {
        self.with(|t| {
            t.execute(
                "INSERT INTO chats (user_id, id, title, data) VALUES ($1, $2, $3, $4) \
                 ON CONFLICT (user_id, id) \
                 DO UPDATE SET title = $3, data = $4, updated_at = now()",
                &[&user, &id, &title, chat],
            )
            .map(drop)
        })
    }

    fn delete_chat(&self, user: &str, id: &str) -> Result<(), String> {
        self.with(|t| {
            t.execute(
                "DELETE FROM chats WHERE user_id = $1 AND id = $2",
                &[&user, &id],
            )
            .map(drop)
        })
    }

    fn rate(&self, user: &str, r: &Rating) -> Result<(), String> {
        self.with(|t| {
            if r.rating == 0 {
                return t
                    .execute(
                        "DELETE FROM ratings WHERE user_id = $1 AND chat_id = $2 AND turn = $3",
                        &[&user, &r.chat_id, &r.turn],
                    )
                    .map(drop);
            }
            t.execute(
                "INSERT INTO ratings (user_id, chat_id, turn, rating, messages, model, comment, \
                 reasons, better) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9) \
                 ON CONFLICT (user_id, chat_id, turn) DO UPDATE SET rating = $4, messages = $5, \
                 model = $6, comment = $7, reasons = $8, better = $9, created_at = now()",
                &[
                    &user, &r.chat_id, &r.turn, &r.rating, r.messages, &r.model, &r.comment,
                    &r.reasons, &r.better,
                ],
            )
            .map(drop)
        })
    }

    fn feedback(&self, user: &str, f: &Feedback) -> Result<(), String> {
        self.with(|t| {
            t.execute(
                "INSERT INTO feedback (user_id, kind, text, score, again, chat, model) \
                 VALUES ($1, $2, $3, $4, $5, $6, $7)",
                &[
                    &user, &f.kind, &f.text, &f.score, &f.again, &f.chat, &f.model,
                ],
            )
            .map(drop)
        })
    }

    fn count(&self, event: &str) -> Result<(), String> {
        self.with(|t| {
            t.execute(
                "INSERT INTO daily_counts (day, event, count) VALUES (current_date, $1, 1) \
                 ON CONFLICT (day, event) DO UPDATE SET count = daily_counts.count + 1",
                &[&event],
            )
            .map(drop)
        })
    }

    fn signed_in(&self, user: &User) -> Result<(), String> {
        self.with(|t| {
            t.execute(
                "INSERT INTO visitors (user_id, email) VALUES ($1, $2) \
                 ON CONFLICT (user_id) DO UPDATE SET email = $2, last_seen = now(), \
                 sign_ins = visitors.sign_ins + 1",
                &[&user.id, &user.email],
            )?;
            t.execute(
                "INSERT INTO daily_counts (day, event, count) \
                 VALUES (current_date, 'signed_in', 1) \
                 ON CONFLICT (day, event) DO UPDATE SET count = daily_counts.count + 1",
                &[],
            )
            .map(drop)
        })
    }

    fn report(&self) -> Result<Value, String> {
        self.with(|t| {
            t.batch_execute("SET TRANSACTION READ ONLY")?;
            Ok(t.query_one(REPORT, &[])?.get(0))
        })
    }

    fn record(&self, user: &User, u: &Usage) -> Result<(), String> {
        self.with(|t| {
            t.execute(
                "INSERT INTO usage (user_id, email, model, prompt_tokens, cached_tokens, \
                 completion_tokens, prompt_ms, completion_ms, finish) \
                 VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)",
                &[
                    &user.id,
                    &user.email,
                    &u.model,
                    &u.prompt_tokens,
                    &u.cached_tokens,
                    &u.completion_tokens,
                    &u.prompt_ms,
                    &u.completion_ms,
                    &u.finish,
                ],
            )
            .map(drop)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Against a real Postgres, which CI starts: `RLI_TEST_DATABASE_URL`. Every call, the pool
    /// under more threads than connections, and migrating twice.
    #[test]
    #[ignore = "needs a Postgres at RLI_TEST_DATABASE_URL"]
    fn store_round_trip() {
        let url = std::env::var("RLI_TEST_DATABASE_URL").expect("RLI_TEST_DATABASE_URL");
        migrate(&url).unwrap();
        assert_eq!(migrate(&url).unwrap(), 0, "a second run applies nothing");
        let mut sql = connect(&url).unwrap();
        sql.batch_execute(
            "DELETE FROM chats WHERE user_id LIKE 'u_'; DELETE FROM ratings WHERE user_id = 'u1'; \
             DELETE FROM usage WHERE user_id = 'u1'; \
             DELETE FROM feedback WHERE user_id = 'u1'; DELETE FROM visitors WHERE user_id = 'u1'; \
             DELETE FROM daily_counts",
        )
        .unwrap();
        let pg = Arc::new(Pg::new(url, 2).unwrap());
        let chat = json!({"title": "Hi", "turns": [{"role": "user", "text": "héllo"}]});
        pg.put_chat("u1", "c1", "Hi", &chat).unwrap();
        pg.put_chat("u1", "c1", "Hi again", &chat).unwrap();
        let list = pg.chats("u1").unwrap();
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].title, "Hi again");
        assert!(list[0].updated_ms > 1_700_000_000_000);
        assert_eq!(pg.chat("u1", "c1").unwrap(), Some(chat));
        assert_eq!(pg.chat("u2", "c1").unwrap(), None);
        assert!(pg.chats("u2").unwrap().is_empty());

        let messages = json!([{"role": "assistant", "content": "x"}]);
        let rating = |rating| Rating {
            chat_id: "c1",
            turn: 1,
            rating,
            messages: &messages,
            model: "m",
            comment: None,
            reasons: &[],
            better: None,
        };
        pg.rate("u1", &rating(-1)).unwrap();
        pg.rate("u1", &rating(1)).unwrap();
        pg.rate("u1", &rating(0)).unwrap();
        pg.rate("u1", &rating(1)).unwrap();
        let rows = sql
            .query(
                "SELECT rating, messages FROM ratings WHERE user_id = 'u1'",
                &[],
            )
            .unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].get::<_, i16>(0), 1);
        assert_eq!(rows[0].get::<_, Value>(1), messages);
        pg.rate(
            "u1",
            &Rating {
                rating: -1,
                comment: Some("off"),
                reasons: &["wrong_facts", "other"],
                better: Some("Dodoma"),
                ..rating(0)
            },
        )
        .unwrap();
        let row = sql
            .query_one(
                "SELECT rating, comment, reasons, better FROM ratings WHERE user_id = 'u1'",
                &[],
            )
            .unwrap();
        assert_eq!(row.get::<_, i16>(0), -1);
        assert_eq!(row.get::<_, Option<String>>(1).as_deref(), Some("off"));
        assert_eq!(row.get::<_, Vec<String>>(2), ["wrong_facts", "other"]);
        assert_eq!(row.get::<_, Option<String>>(3).as_deref(), Some("Dodoma"));

        let chat_json = json!({"turns": []});
        for f in [
            Feedback {
                kind: "idea",
                text: "dark mode",
                score: None,
                again: None,
                chat: Some(&chat_json),
                model: "m",
            },
            Feedback {
                kind: "survey",
                text: "",
                score: Some(4),
                again: Some("yes"),
                chat: None,
                model: "m",
            },
        ] {
            pg.feedback("u1", &f).unwrap();
        }
        let rows = sql
            .query(
                "SELECT kind, score, chat FROM feedback WHERE user_id = 'u1' ORDER BY id",
                &[],
            )
            .unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].get::<_, Option<Value>>(2), Some(chat_json.clone()));
        assert_eq!(rows[1].get::<_, Option<i16>>(1), Some(4));

        let visitor = User {
            id: "u1".into(),
            email: Some("u1@example.com".into()),
        };
        pg.signed_in(&visitor).unwrap();
        pg.signed_in(&visitor).unwrap();
        for event in ["page", "page", "signin_shown"] {
            pg.count(event).unwrap();
        }
        let n: i32 = sql
            .query_one("SELECT sign_ins FROM visitors WHERE user_id = 'u1'", &[])
            .unwrap()
            .get(0);
        assert_eq!(n, 2);
        let counts: Vec<(String, i32)> = sql
            .query(
                "SELECT event, count FROM daily_counts WHERE day = current_date ORDER BY event",
                &[],
            )
            .unwrap()
            .iter()
            .map(|r| (r.get(0), r.get(1)))
            .collect();
        assert_eq!(
            counts,
            [
                ("page".into(), 2),
                ("signed_in".into(), 2),
                ("signin_shown".into(), 1)
            ]
        );
        assert!(
            pg.count("anything").is_err(),
            "the table's check refuses it"
        );

        let user = User {
            id: "u1".into(),
            email: Some("u1@example.com".into()),
        };
        let threads: Vec<_> = (0..6)
            .map(|_| {
                let (pg, user) = (Arc::clone(&pg), user.clone());
                std::thread::spawn(move || {
                    let usage = Usage {
                        model: "m".into(),
                        prompt_tokens: 10,
                        cached_tokens: 2,
                        completion_tokens: 5,
                        prompt_ms: 1.5,
                        completion_ms: 20.0,
                        finish: "stop",
                    };
                    pg.record(&user, &usage).unwrap();
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        let pool = pg.pool.lock().unwrap();
        assert!(
            pool.1 <= 2 && pool.0.len() == pool.1,
            "connections: {}",
            pool.1
        );
        drop(pool);
        let n: i64 = sql
            .query_one(
                "SELECT count(*) FROM usage WHERE user_id = 'u1' AND email = 'u1@example.com'",
                &[],
            )
            .unwrap()
            .get(0);
        assert_eq!(n, 6);

        let two = json!([{"role": "user", "content": "Mji mkuu?"},
            {"role": "assistant", "content": "Dar"}]);
        pg.rate(
            "u1",
            &Rating {
                rating: -1,
                messages: &two,
                reasons: &["wrong_facts"],
                better: Some("Dodoma"),
                ..rating(0)
            },
        )
        .unwrap();
        // An API key's use has no email, and is nobody's.
        let key = User {
            id: "api-key".into(),
            email: None,
        };
        let usage = Usage {
            model: "m".into(),
            prompt_tokens: 1,
            cached_tokens: 0,
            completion_tokens: 1,
            prompt_ms: 1.0,
            completion_ms: 1.0,
            finish: "stop",
        };
        pg.record(&key, &usage).unwrap();
        let r = pg.report().unwrap();
        assert_eq!(
            r["totals"],
            json!({"up": 0, "down": 1, "notes": 1, "surveys": 1, "mean_score": 4.0,
                "people": 1, "replies": 6})
        );
        let rated = &r["ratings"][0];
        assert_eq!(rated["question"], "Mji mkuu?");
        assert_eq!(rated["reply"], "Dar");
        assert_eq!(rated["better"], "Dodoma");
        assert_eq!(rated["reasons"], json!(["wrong_facts"]));
        assert_eq!(rated["email"], "u1@example.com");
        assert_eq!(r["feedback"][0]["kind"], "survey", "newest first");
        assert_eq!(r["feedback"][1]["has_chat"], true);
        assert_eq!(r["visitors"][0]["replies"], 6);
        assert_eq!(r["visitors"][0]["ratings"], 1);
        assert_eq!(r["daily"].as_array().unwrap().len(), 14);
        let today = &r["daily"][0];
        assert_eq!(
            [
                &today["pages"],
                &today["sign_ins"],
                &today["replies"],
                &today["people"]
            ],
            [2, 2, 6, 1]
        );

        pg.delete_chat("u1", "c1").unwrap();
        assert!(pg.chats("u1").unwrap().is_empty());
    }
}
