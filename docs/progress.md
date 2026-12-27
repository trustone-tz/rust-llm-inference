# Progress

Dated notes on how models served by rli behave in use, with screenshots in `progress/`.
Measurements worth comparing go in `benchmarks.md`.

## 2026-12-27: Novaki creates files in opencode

![opencode showing Novaki creating shopping.txt and test.txt, then asking permission to write area.py with a correct function](progress/2026-12-27-novaki-opencode-creates-files.png)
![the same session: area.py created, salt said to be added to shopping.txt, salamu.txt created, and a question answered](progress/2026-12-27-novaki-opencode-edit-and-swahili.png)
![the folder afterwards: shopping.txt 23 bytes, test.txt 5, area.py 55, salamu.txt 53](progress/2026-12-27-novaki-opencode-files.png)

minimal-llm's P5 chat model (novaki-p5r7g) on UAT, 4 vCPUs, used from opencode through
`scripts/novaki_opencode_proxy.py`. It calls opencode's tools for requests in plain words, and
opencode asks before each write. The screenshots show what Novaki says; three of the eight replies
are right when checked against the files:

| Request | In the file or reply | Right |
|---|---|---|
| Create shopping.txt that says rice, sugar, tea | `rice: 1, sugar: 2, tea:` | no |
| What is in shopping.txt? | "rice, sugar, tea", without opening the file | no |
| Create test.txt that says hello | `hello` | yes |
| Make area.py, the area of a rectangle | `get_area(length, width)`; 3 by 4 gives 12 | yes |
| Add salt to shopping.txt | read the file, wrote nothing, said "The salt is added" | no |
| Soma faili shopping.txt (read the file) | the same wrong text, in English, without opening the file | no |
| Tengeneza faili salamu.txt lenye neno Habari (with the word Habari) | right name, but holds `The text in salamu.txt is: The text in salamu.txt is:` | no |
| What is a function? | a correct sentence, no tool | yes |

The times opencode shows for writes include waiting for the approval (2m 17s for `area.py`).

In a separate run of 8 requests, each in a session of its own, 6 were right. Here all 8 shared one
session, and the text written to `salamu.txt` is the beginning of an earlier reply, so earlier replies
seem to be copied into later ones, as in the chat page. Not tested apart.

## 2026-12-20: Novaki (minigpt-hybrid) in opencode, with fenced code

![opencode showing Novaki's Fibonacci function in a highlighted code block](progress/2026-12-20-novaki-opencode-code-block.png)

minimal-llm's P4 chat model (novaki-p4.2, Q8_0) on rli-server, asked from opencode for a Python
Fibonacci function "wrap in code block". The reply opens and closes its code block, so opencode
keeps the indentation and highlights it: 6.5 s, 51 tok/s on 4 vCPUs.

What changed since the same question came back as flat, unindented text:

- rli-server's `--repeat-penalty` (`RLI_REPEAT_PENALTY`), the penalty of requests that set
  none, is 1.05 for this model. On 20 coding prompts at temperature 0.5 with fixed seeds, no
  penalty looped to the 600-token limit once (a Bash script written over and over), 1.05 and 1.1
  never; every Python block compiled at each setting.
- opencode sent no temperature or top_p: settings under an agent didn't reach the request, so
  the server's 1.0 applied. Set under the model (`models.<id>.options`), it sends 0.3 and 0.9.
- The chat page has a Top p setting, 0.9 by default.

Still open, in the model's training (minimal-llm): on 6 of the 20 coding prompts the reply starts
with code and no opening fence, at every temperature and penalty tried, and its explanations of
its own code are often wrong (here "a recursive approach" for a loop).
