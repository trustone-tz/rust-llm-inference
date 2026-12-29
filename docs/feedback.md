# Reading the chat page's feedback

With `DATABASE_URL` set (feature `history`), the chat page stores what its users say about it in
two tables. The admin page shows them; the queries below are for anything it doesn't.

## The admin page

`/admin` shows every user's ratings, notes and survey answers, who came, and the last 14 days. Set
`RLI_ADMIN_EMAILS` to the Google accounts that may read it, separated by commas; it also needs
`RLI_GOOGLE_CLIENT_ID` and `DATABASE_URL`. Without it `/admin` and the page's data,
`GET /app/admin/feedback`, are 404. Any other account gets 403, and so does the API key. The page
reloads its data every 5 minutes while it is visible. Lists hold the newest 200 entries and long
texts are cut at 10000 characters; the totals count everything.

## The tables

- `ratings`: one row per rated reply (`rating` 1 or -1), with the conversation up to that reply
  (`messages`), the model's name, and the details the user added: `reasons` (from `wrong_facts`,
  `made_up`, `instructions`, `language`, `incomplete`, `unsafe`, `other`), a `comment`, and
  `better`, the reply they would have wanted.
- `feedback`: notes from the "Send feedback" form (`kind` problem, quality, idea or other; `chat`
  holds the chat when the user attached it), and the survey's answers (`kind` survey, `score` 1-5,
  `again` yes, maybe or no, `text` what's missing).

Two more record who comes:

- `visitors`: one row per Google account that signed in on the page: `first_seen`, `last_seen`
  and `sign_ins` (each new Google token counts, so an hour-long visit can count twice).
- `daily_counts`: per day (UTC) and event, `page` (the page loaded), `signin_shown` (the sign-in
  card was shown) and `signed_in`. The first two come from an open endpoint, `POST /events`,
  which anyone can call: treat them as approximate.

A brand folder (`RLI_CHAT_BRAND`) with a `preview.txt` turns on the preview notice and the survey,
which asks once per browser after 10 replies. A `tasks.json` there (`[{"title", "prompt"}]`, `[]` for no suggestions, at
most 12) replaces the starters with tasks for testers.

## Queries

Bad replies and what was wrong, newest first:

```sql
SELECT created_at, model, reasons, comment, better,
       messages -> -1 ->> 'content' AS reply,
       messages -> -2 ->> 'content' AS question
FROM ratings WHERE rating = -1 ORDER BY created_at DESC;
```

How often each reason comes up, per model:

```sql
SELECT model, reason, count(*)
FROM ratings, unnest(reasons) AS reason
WHERE rating = -1 GROUP BY 1, 2 ORDER BY 1, 3 DESC;
```

Preference pairs, where a user wrote the reply they wanted (`chosen`) for one they rated down
(`rejected`); `prompt` is the conversation before it:

```sql
SELECT jsonb_path_query_array(messages, '$[0 to last - 1]') AS prompt,
       better AS chosen, messages -> -1 ->> 'content' AS rejected, model
FROM ratings WHERE rating = -1 AND better IS NOT NULL;
```

Notes, newest first:

```sql
SELECT created_at, kind, text, chat IS NOT NULL AS has_chat
FROM feedback WHERE kind <> 'survey' ORDER BY created_at DESC;
```

The survey:

```sql
SELECT count(*) AS answers, round(avg(score), 2) AS mean_score,
       count(*) FILTER (WHERE again = 'yes') AS again_yes,
       count(*) FILTER (WHERE again = 'maybe') AS again_maybe,
       count(*) FILTER (WHERE again = 'no') AS again_no
FROM feedback WHERE kind = 'survey';
```

Visits by day, and how many of those who saw the sign-in card signed in:

```sql
SELECT day,
       sum(count) FILTER (WHERE event = 'page') AS pages,
       sum(count) FILTER (WHERE event = 'signin_shown') AS asked_to_sign_in,
       sum(count) FILTER (WHERE event = 'signed_in') AS sign_ins
FROM daily_counts GROUP BY day ORDER BY day DESC;
```

Who came, and whether they used it (`usage` has a row per reply):

```sql
SELECT v.email, v.first_seen, v.last_seen, v.sign_ins,
       (SELECT count(*) FROM usage u WHERE u.user_id = v.user_id) AS replies
FROM visitors v ORDER BY v.last_seen DESC;
```

Users are `google:<sub>` ids; `usage.email` maps them to addresses where needed. A deleted chat
leaves its ratings, which carry their own copy of the conversation.
