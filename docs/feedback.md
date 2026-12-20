# Reading the chat page's feedback

With `DATABASE_URL` set (feature `history`), the chat page stores what its users say about it in
two tables. Nothing reads them back through the server, so read them with `psql`.

- `ratings`: one row per rated reply (`rating` 1 or -1), with the conversation up to that reply
  (`messages`), the model's name, and the details the user added: `reasons` (from `wrong_facts`,
  `made_up`, `instructions`, `language`, `incomplete`, `unsafe`, `other`), a `comment`, and
  `better`, the reply they would have wanted.
- `feedback`: notes from the "Send feedback" form (`kind` problem, quality, idea or other; `chat`
  holds the chat when the user attached it), and the survey's answers (`kind` survey, `score` 1-5,
  `again` yes, maybe or no, `text` what's missing).

A brand folder (`RLI_CHAT_BRAND`) with a `preview.txt` turns on the preview notice and the survey,
which asks once per browser after 10 replies. A `tasks.json` there (`[{"title", "prompt"}]`, at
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

Users are `google:<sub>` ids; `usage.email` maps them to addresses where needed. A deleted chat
leaves its ratings, which carry their own copy of the conversation.
