# Teaching Novaki to use the chat page's tools

For the training project (minimal-llm). The chat page can offer Novaki a calculator, today's date
and news search (Settings, "Let the model use tools"), run the calls it makes and send back the
results. The server and page work; the model rarely calls anything. This says what it needs to learn
and how to measure it.

## Where it stands (2026-12-26, novaki-p5r6g on UAT and novaki-sw2, Q8_0)

`python3 scripts/novaki_tools_eval.py <server url>` asks 40 short questions. Both models score the same:

| | English | Swahili | Goal |
|---|---:|---:|---:|
| 1. Right tool called | 0/12 | 0/12 | 10/12 each |
| 2. And with the right arguments | 0/12 | 0/12 | 9/12 each |
| 3. Uses the result it is given | 12/12 | 8/12 | 11/12 each |
| 4. No tool when none is needed | 8/8 | 8/8 | 7/8 each |

Row 4 means nothing while row 1 is 0: a model that never calls passes it. Row 3 counts a reply that
holds the answer: of novaki-p5r6g's 8 in Swahili, 6 are in English and one of those is about something else.
novaki-p5 and novaki-p5r6 called no tool either, on 12 questions much like these.

Asked in the long form ("I need an accurate figure for my report. Please call the appropriate function
to calculate 248 times 36 and provide me with the result."), novaki-p5r6g called the calculator in the
chat page on UAT and gave the right answer.

## What the chat page does until then (2026-12-26)

For Novaki, with tools on, the page first asks only whether the message needs a tool, after a short rule
for each tool and 25 example questions answered with a call or "No function needed."
(`decisionBody()` in `chat.html`, for models with `tool_examples` in `/v1/models`). The reply is a second request without the examples. novaki-p5r6g on UAT, news
offered, with `--examples`; "new" are the 24 questions of `--fresh`, written after the examples were
chosen, asked alone and after an ordinary exchange (`--chat`):

| | The 40 | New | New, in a chat | All, English | All, Swahili |
|---|---:|---:|---:|---:|---:|
| 1. Right tool called | 23/24 | 14/14 | 14/14 | 25/26 | 26/26 |
| 2. And with the right arguments | 21/24 | 9/14 | 11/14 | 24/26 | 17/26 |
| 3. Uses the result it is given | 20/24 | 11/14 | 12/14 | 25/26 | 18/26 |
| 4. No tool when none is needed | 14/16 | 9/10 | 10/10 | 17/18 | 16/18 |

So the model can choose; what a round has to teach most is **Swahili sums** ("Soda moja ni shilingi 600.
Soda 7 ni shilingi ngapi?" gave `600 + 7`) and Swahili replies that state the result. The step cost
about 3.5 s a message on UAT while the server kept one conversation's cache, and 0.75 s since it keeps two
(`--sessions 2`); a model that calls without the examples needs no such step.

Tried and worse: the examples in the reply's request too (phrases and languages from them turned up in
ordinary replies); examples with a date in the result (the model gave that date as today's); fewer
examples without a call (a tool for half the ordinary questions).

## Round 7: novaki-p5r7g (2026-12-26, on UAT, temperature 0)

Without the examples it still calls nothing (0/24). With them, the 40 questions and the 24 new ones:

| | novaki-p5r6g | novaki-p5r7g |
|---|---:|---:|
| 1. Right tool called | 37/38 | 37/38 |
| 2. And with the right arguments | 30/38 | **35/38** |
| 3. Uses the result it is given | 31/38 | 30/38 |
| 4. No tool when none is needed | 23/26 | 24/26 |
| Date and time questions, Swahili (as below) | 8/12 | 6/12 |
| Date and time questions, English | 10/12 | 10/12 |
| Right president after a date check (as below) | 7/12 | 9/12 |

Better: Swahili sums (the sodas give `7 * 600`). Still wrong: "Kumi na tano ongeza saba" gave `7 * 5`; "Ondoa 480
kwenye 2000" gave `2000 / 480`; shillings became dollars ("Soda moja ni $4200."); "Which year are we in?" was
answered in Swahili with a wrong day; Samia Suluhu Hassan was named as South Africa's president.

**Code.** 12 small Python tasks, the answers run against a test: 10 pass, at temperature 0 and at 0.3. FizzBuzz
fails, as does the one in Swahili. In 5 prompts tried by hand in opencode at 0.3, 3 answers were right; one of two
versions of `word_count` removed the spaces before splitting on them; and a task with a rule of its own failed:

> Write a Python function total_price(price, quantity) that returns the price times the quantity. If the quantity
> is 10 or more, take 10% off. (Examples: 600 and 7 give 4200, 600 and 10 give 5400.)

It returned `price` up to a quantity of 10 and `price * (1 - (price / quantity))` above, with the right results
written beside the calls as comments. Elsewhere it used a `math.flo` that doesn't exist, and its explanations
often don't fit its code ("uses recursion" for a loop).

**Coding tools** (`read_file`, `write_file`, `run_command`; 10 requests such as "Read the file main.py"): 0 calls;
with 6 examples, 6 right tools and 5 right calls. Asked for `src/utils/math.rs` it opened `src/utils.js`. Given
"3 passed, 1 failed: test_login" it said that the tests had passed.

**Coding questions with the page's tools offered.** 21 of 30 led to a call, most of them code sent to the
calculator (`n * (n - 1) / 2` for `is_prime(n)`). The error it got back spoiled the reply: of 7 tasks it can do, 3
still passed. The page now ignores a calculation that has no result, which leaves 4 of 30 ("How do I print the
date in Python?" calls `get_date`). Four coding examples left 1, but two Swahili percentages went wrong
(`15 / 60000`), so they were not kept.

## Round 8: novaki-p5r8 (2026-12-28, on UAT, temperature 0; opencode at 0.3)

The same rli as for round 7's last results (`8c78a43`), so only the model differs. Round 7's numbers are the recorded ones.

| | novaki-p5r7g | novaki-p5r8 |
|---|---:|---:|
| 1. Right tool called | 37/38 | 37/38 |
| 2. And with the right arguments | 35/38 | 34/38 |
| 3. Uses the result it is given | 30/38 | 32/38 |
| 4. No tool when none is needed | 24/26 | 23/26 |
| Follow-ups (`--follow`): right choice | not recorded | 18/20 |
| Python tasks that pass their test, temperature 0 / 0.3 | 10/12, 10/12 | 9/12, 10/12 |
| Coding tools with 6 examples: right tool / right call | 6/10, 5/10 | 7/10, 7/10 |
| The page's tools called on 16 coding questions (before the page ignores useless sums) | 12 | 9 |
| opencode sessions of 10 requests | 18/40 | 44/80 |

The tool questions are level. Still wrong: the sodas (`600 / 7`), "Kumi na tano ongeza saba" (`7 + 5`), 6 of 10 Swahili
sums answered in English, "Jumatatu" when given Saturday, a date check for "Hello, how are you?", and `10 + 12` for "Add 10
to that." after 108. `total_price` still fails (it adds 10%), as do FizzBuzz and the Swahili task (it defines `orodha()`).

**Files.** Round 7's sessions went through the proxy and these straight to UAT with `--tool-examples`, the same examples.
Right, of 8 (round 7 of 4):

| Request | p5r7g | p5r8 |
|---|---:|---:|
| Create a list exactly as given | 2 | **8** |
| Say what is in it, having read it | 0 | 5 |
| Create a file of a word or two | 4 | 7 |
| A two-line function | 2 | 4 |
| Add an item to the list | 0 | 3 |
| Read it again, asked in Swahili | 3 | 3 |
| A file with one Swahili word | 0 | 0 |
| Answer a question, no tool | 4 | 7 |
| Say which file came first | 3 | 7 |
| Copy a file | 0 | 0 |

"Add salt to shopping.txt" replaced the list with `salt` 2 times of 3, and the function was right for the larger of two
numbers (4 of 4) but took one argument for a rectangle's area (0 of 3).

**Counting loops.** In one session "What is in shopping.txt?" was answered rightly and then went on with "2. Read file
shopping, lines 1-1", "3. Read file shopping, lines 2-1" and so on to the limit of 1024 tokens. opencode asked it to
go on, it did the same again, and the other 8 requests failed on the full context (they count as wrong above). `--stop-loops`
missed it, as the numbers change; since 2026-12-28 it ends such replies too. Teach: the reply to a `read` ends with the
file's last line, and leaves out the result's own heading ("Read file ..., lines 1-1").

## The five P5 releases compared (2026-12-28, on UAT)

Each release on the revision it was deployed with, so with the rli of its day, through a tagged address without traffic.
Facts: 20 about Tanzania and East Africa and 20 global ones, each asked in English and in Swahili, no system prompt,
temperature 0, marked by the answer's words and then read by Claude. The Swahili wording needs a speaker's check.

| | p5 | p5r6 | p5r6g | p5r7g | p5r8 |
|---|---:|---:|---:|---:|---:|
| Tanzania and East Africa, English | 14/20 | **15/20** | 7/20 | 10/20 | 10/20 |
| Tanzania and East Africa, Swahili | 9/20 | 7/20 | 7/20 | 5/20 | **10/20** |
| Global, English | **20/20** | 15/20 | 13/20 | 18/20 | 16/20 |
| Global, Swahili | 7/20 | 4/20 | 3/20 | **9/20** | 7/20 |
| All facts | **50/80** | 41/80 | 30/80 | 42/80 | 43/80 |
| "The text does not say." in place of an answer (facts and chat) | **0** | 10 | 21 | 5 | 7 |
| Knowledge probe at release (rli, Q8_0) | 287/338 | 284 | 279 | 282 | **290** |
| Python tasks, temperature 0 / 0.3 | 10, 9 of 12 | 10, 9 | 10, 10 | 10, 10 | 9, 10 |
| Right tool called | - | - | 37/38 | **38/38** | 37/38 |
| And with the right arguments | - | - | 32/38 | **37/38** | 34/38 |
| Uses the result it is given | - | - | 31/38 | 30/38 | **32/38** |
| No tool when none is needed (with 2 about rain) | - | - | 23/28 | 23/28 | **25/28** |
| Follow-ups | - | - | - | 16/20 | **18/20** |
| opencode sessions, with 2026-12-27's for p5r7g | - | - | 20/40 | 33/80 | **44/80** |

"-": that rli refuses the requests. p5r6g's sessions went through a relay that simplified opencode's tools.

- **"The text does not say."** came with round 6, whose mix added SQuAD 2.0 and other sets of questions without an answer,
  and is most of what p5r6g lost. A question without a passage should not be answered so: keep such refusals to
  requests that give a text, and add plain questions answered from memory.
- **Swahili is far behind English on the same facts** (global: 7 against 16 to 20). "Nani" (who) is often taken for a
  person's name ("Nani alizaliwa mnamo mwaka 1904."), and "Mombasa" is Kenya's capital in Swahili for four of the five.
- **Chat.** English is usable in all five. In Swahili none can hold an ordinary conversation: "Ninapikaje wali?" is mostly
  repeated back, "Habari, hujambo?" gets "Jibu: Ndiyo", and requests for a message drift into speeches in parliament
  ("Mheshimiwa Spika"). None says that it is Novaki; p5r6, p5r6g and p5r7g claim to be a software engineer.

## Replies that go beyond the result (2026-12-26, novaki-p5r6g on UAT)

**News.** Novaki gets each headline's title, outlet and date, never the article, and writes as if it had
read it. "Join the EU Youth Sounding Board in Tanzania!, EEAS" became a meeting of the "European Union Youth
(UEFA)" for "young people aged 18-25"; "Mulhat's next move, Unicef" became a UNICEF Youth Forum in Arusha. An
instruction beside the headlines to add nothing didn't help: novaki-sw2 copied it into its replies. The page now
says under such replies that details may be made up.

**Who holds an office now.** "Who is the current president of ...?" for Tanzania, Kenya, Uganda, Rwanda, South
Africa and Zimbabwe, in English and Swahili; replies that hold the right name (nothing else in them is counted):

| Novaki answers from | Right name |
|---|---:|
| Memory, no tool offered | 1/12 |
| A date check, which is what it chooses | 7/12 |
| 4 real headlines for "<country> president" | 7/12 |

Three examples in the page made it search for 6 of 6 such questions, and for past ones too ("Who was the first
president of Kenya?"). They were not kept: the replies were no better, and one joined two headlines
("Zimbabwe: President Mnangagwa Warns Against Tribalism" and "Prominent Zimbabwean anti-sanctions activist shot dead
in South Africa") into "President Emmerson Mnangagwa has been shot dead in South Africa." With a date or headlines
it also added a swearing-in on that day, and it named Uhuru Kenyatta as Kenya's president.

**Dates in Swahili.** Given "Saturday" and "16:10", it answered "Sasa ni saa ngapi?" with "Siku ni siku ya Jumanne
Tarehe 26 Desemba 2026". 12 date and time questions in each language, at 6 different times: 4 right in Swahili and 9
in English; since the result has Swahili too (`tarehe`, `saa`), 8 and 10. Several of the 8 hold the answer in a poor
sentence. The scores above are from before that. Still to teach: the time when the time is asked for, and yes or
no to "Leo ni Jumapili?".

## Why

- **Calls follow only long requests.** In the Hermes data (`hermes-func-calling*.json`) the shortest
  request is 239 characters and the median about 1,700. Six of the English questions, reworded as such
  requests, got a call 6 times out of 6; short, 0 of 12. The prompt isn't the cause: the training
  prompt word for word gives the same.
- **Short questions with tools are probably taught as "answer directly".** `toolcall-distract` gives
  20,411 ordinary chats a tool list and keeps their plain replies.
- **The choice between tools is weak.** Of those six calls, three named the right tool.

## What to add

Conversations in the format below, with the page's three tools and others mixed in, half in Swahili:

1. **Short questions that need a tool** (5 to 25 words, everyday wording): sums in digits and in
   words, percentages, prices and change, today's date, day, time and year, recent news.
2. **Several tools offered, one right**: 2 to 6 tools in random order, so the choice is learned from
   the question.
3. **The whole exchange**: call, result, then a short reply that states the result in the language of
   the question. Include dates and days to put into Swahili (Saturday, Jumamosi), and results that are
   errors, where the reply says so and invents nothing.
   For news, the reply names the headlines with their own outlets and adds no fact, number, link or
   explanation that isn't in them; include lists where two headlines share a person or a place, which
   must stay apart. Where the result doesn't hold the answer (a date for "who is the president?",
   headlines on something else), the reply says that it doesn't.
4. **No call**: chats whose question none of the tools helps with, including ones that mention a tool's
   subject ("What is a calculator used for?"). Remove from the distractors the chats whose question
   one of their tools would answer.
   Include requests for code, also ones that name a sum, a date or a price.
5. **Short code tasks with a rule of their own** (a discount from some quantity, a fee by band), with one or two
   examples in the request, in both languages. Keep only answers whose code passes when it is run, on
   the examples and on the rule's edges.
6. **The weather**: `get_weather` with the town the question names, and with no arguments where it names none.
   Without that tool among those offered, the reply says that it can't check the weather. Asked "Whats weather
   today", Novaki makes up a temperature (seen 2026-12-26).
   Replies have to say what the result says: given "chance of rain 80%", novaki-p5r7g answered "It will not rain in
   Dodoma today", and for Tanga "hakuna uwezekano wa mvua". Stating it in words ("rain is likely") fixed those two
   and broke others. The page shows the forecast itself above the reply.
7. **A new question after a short wrong reply**: the answer goes to the question, not back to the reply before.
   Told "Jua ni 100,00 fahrenheit" to "Temp", Novaki said it again to "Whats weather today" (UAT, 2026-12-26), 3
   times of 3 when replayed. For a question that needs a tool the page works around it: it decides on the call
   without the earlier replies, and answers from the result alone. Other questions can still get the copy.
8. **Calls that go on from the last exchange**: "And in Dodoma?" after the weather in Arusha, "Add 10 to that." after a
   sum. With the last reply before them Novaki called nothing in 4 of 4; with the last call in its place, 3 of
   4 were right (`--follow` in the script).
9. **Files, for coding agents**: `write` with exactly the text asked for, `read` before saying what is in a
   file, and changes as read, then `write` with the whole new text. In 20 opencode sessions of 10 requests
   (UAT, novaki-p5r7g, 2026-12-27, five versions of `scripts/novaki_opencode_proxy.py`) Novaki nearly always
   chose a sensible tool, and the text it wrote was the trouble: a list exactly as given 13 times of 20 (else
   `rice: 1, sugar: 2, tea:`), a word or two 12 of 20, one Swahili word 3 of 20, an item added to a file 0
   of 20, a copy of a file 0 of 20, a two-line function 4 of 20. Asked what is in a file it had written, it
   read it 0 times of 20. Neither other examples, nor fewer earlier replies, nor temperature 0 did better than
   the proxy as it is (18 of 40; the others 12 to 14), so this is left to training.

A first try could be 6,000 to 10,000 conversations, with about one in four of kind 4. These numbers
are a guess, not a measurement. Results can be computed by code, so every reply can be checked.

## Format

What the server renders for the model, and so what `sft::encode_chat` should give (`chat.rs`,
`render_hybrid`; line breaks between turns added here for reading):

```
<|system|>You are a function calling AI model. ... <tools>
[{"type": "function", "function": {"name": "calculator", ...}}, ...]
</tools>
For each function call return a json object ... </tool_call><|end_of_turn|>
<|user|>Kumi na tano ongeza saba ni ngapi?<|end_of_turn|>
<|assistant|><tool_call>
{"name": "calculator", "arguments": {"expression": "15 + 7"}}
</tool_call><|end_of_turn|>
<|tool_result|><tool_response>
{"name": "calculator", "content": {"result": 22}}
</tool_response><|end_of_turn|>
<|assistant|>Kumi na tano ongeza saba ni 22.<|end_of_turn|>
```

The results the page sends: `{"result": 22}`; `{"date": "Saturday, 26 December 2026", "time": "14:35",
"tarehe": "Jumamosi, 26 Desemba 2026", "saa": "saa nane na dakika thelathini na tano mchana"}`;
`{"headlines": ["title, outlet, date", ...]}`; `{"weather": "Dodoma, Tanzania: now 21°C, cloudy. Today 20 to 29°C,
chance of rain 95%. Tomorrow 20 to 27°C, chance of rain 90%.", "hali_ya_hewa": "Dodoma, Tanzania: sasa nyuzi 21,
mawingu. Leo nyuzi 20 hadi 29, uwezekano wa mvua 95%. Kesho nyuzi 20 hadi 27, uwezekano wa mvua 90%."}`; or `{"error": "..."}` from any of them. Expressions should
use `*` and `/` rather than LaTeX's `\times`, which isn't valid inside a JSON string.

## Measuring a round

Run the script against the round's GGUF on `rli-server`, and keep its questions, and close
rewordings, out of the training data. One question moves a row by 8 to 13 points, so read small changes
as noise. Keep the coding prompts out too: `add`, `is_even`, `reverse_string`, `largest`, `factorial`, `count_vowels`,
`is_palindrome`, `fizzbuzz`, `is_prime`, `word_count`, `jumla(orodha)`, `average` of an empty list, and
`total_price`. The Swahili questions were drafted by Claude and still need a speaker's check.

## Examples for messages that need no tool (2026-12-28)

Replaying testers' saved chats on `novaki-p5r8`, 10 of the 18 replies that used a tool should not have:
an email, a translation, "yes" or a word of small talk checked the date or worked out a sum. Eight more
examples without a call were added to the chat page. Decisions only, temperature 0, on UAT, with Wikipedia offered:

| Right decision | Before | After |
|---|---:|---:|
| Testers' messages, no tool needed | 40/52 | 50/52 |
| New questions, no tool needed | 20/24 | 24/24 |
| This script's questions, no tool needed | 29/36 | 31/36 |
| This script's questions, a tool needed | 62/68 | 62/68 |
| New questions, a tool needed | 15/17 | 15/17 |
| Testers' messages, a tool needed | 6/6 | 5/6 |

The examples were chosen after seeing the testers' messages, so the new questions are the fair test. A longer
instruction, and more date and sum examples beside these eight, gained nothing over them.

### The releases again with these examples (2026-12-28, on UAT, temperature 0)

This script's questions (the original and `--fresh` together, as in the table of five releases), morning -> with the
eight examples. p5 and p5r6 can't run them.

| | p5r6g | p5r7g | p5r8 |
|---|---:|---:|---:|
| Right tool called | 37 -> 34/38 | 38 -> 37/38 | 37 -> 35/38 |
| And with the right arguments | 32 -> 30/38 | 37 -> 34/38 | 34 -> 31/38 |
| Uses the result it is given | 31 -> 31/38 | 30 -> 30/38 | 32 -> 33/38 |
| No tool when none is needed | 23 -> 25/28 | 23 -> 25/28 | 25 -> 28/28 |
| Follow-ups | - | 16 -> 16/20 | 18 -> 19/20 |

The examples do cost calls, which the decisions-only totals above hid: all three releases lost two or three, mostly date
questions ("Tuko mwaka gani?", "Could you check the date for me?", "Is today a weekday?") and Swahili sums. Runs of
p5r8 three hours apart differed by one question a row.

p5r8's 80 facts: 43 without tools, as in the morning, and 42 through the chat page with Wikipedia (temperature 0.3, one
run; English 24/40, Swahili 18/40). A lookup mends some answers and spoils as many: it finds the wrong article (a book, for
the end of the Second World War) or searches for its own wrong guess ("Moshi", for the largest city in Tanzania).

### novaki-p5r10m against p5r8 (2026-12-28, live on UAT, both on rli `5400531`)

p5r10m is half round 9, half round 8 (weights merged). Same questions, page and examples for both; one run each.

| | p5r8 | p5r10m |
|---|---:|---:|
| Right tool called | 35/38 | 37/38 |
| And with the right arguments | 31/38 | 33/38 |
| Uses the result it is given | 33/38 | 31/38 |
| No tool when none is needed | 28/28 | 27/28 |
| Follow-ups | 19/20 | 18/20 |
| 80 facts, no tools: English / Swahili | 26 / 17 | 29 / 19 |
| 80 facts through the page with Wikipedia (temperature 0.3) | 42 | 45 |
| Python tasks, temperature 0 | 9/12 | 9/12 |
| Four opencode sessions of 10 requests | 23/40 | 20/40 |
| Testers' 81 questions: a reply repeated word for word | 13 | 0 |

Most rows are within a question or two of each other, which is noise. The clear change is that p5r10m no longer gets stuck
on one reply ("Jibu: Ndiyo" 8 times in one chat, now never). Swahili chat, emails and translations are as poor as before,
and "Add salt to shopping.txt" still replaces the file's contents.

### novaki-p6r11 against p5r10m (2027-01-01, GitHub runners, rli `de9f0b1`)

p6r11 is round 11 on the P6 base, live on UAT since 2027-01-01. Both models on the same runner type (AMD EPYC 9V45) with
UAT's settings, `--examples`, then `--fresh` and `--follow`; one run each, the weather tool offered (so more questions
than the tables above).

| | p5r10m | p6r11 |
|---|---:|---:|
| Right tool called | 45/46 | 44/46 |
| And with the right arguments | 42/46 | 39/46 |
| Uses the result it is given | 39/46 | 40/46 |
| No tool when none is needed | 26/28 | 22/28 |
| Follow-ups | 18/20 | 17/20 |

No gain in tool use; p6r11 calls a tool four times more where none is needed (three of them in Swahili). Lists asked
for (minigpt-serve's `list-eval` branch, 81 replies): 23 right against p5r10m's 16. English bullets 16/24 (was 4),
English numbered 7/24 (was 12: numbers asked for now often come as bullets), Swahili 0/24 and nested 0/9 as before.

### Older releases on the 80 facts (2026-12-29, their own servers on UAT, temperature 0, no tools)

| | p4.2 | sw2 | p5 | p5r8 | p5r10m |
|---|---:|---:|---:|---:|---:|
| Facts in English | 36/40 | 33/40 | 34/40 | 26/40 | 29/40 |
| Facts in Swahili | 0/40 | 16/40 | 16/40 | 17/40 | 19/40 |
| Both | 36/80 | 49/80 | 50/80 | 43/80 | 48/80 |

p4.2 knows the English facts best and no Swahili ones: it mostly repeats the question. English facts fell from p5 to the
later rounds, and so did English chat: p4.2, sw2 and p5 begin a day-off email properly ("Dear [Boss's Name], ...") and
answer "I feel sad today" kindly, where p5r8 writes a subject line alone and both p5r8 and p5r10m decline. p4.2 and sw2
ran on servers of their time, so their tool use wasn't tested.
