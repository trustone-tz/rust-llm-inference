# Progress

Dated notes on how models served by rli behave in use, with screenshots in `progress/`.
Measurements worth comparing go in `benchmarks.md`.

## 2026-12-27: Novaki creates files in opencode

![opencode showing Novaki creating shopping.txt and test.txt, then asking permission to write area.py with a correct function](progress/2026-12-27-novaki-opencode-creates-files.png)

minimal-llm's P5 chat model (novaki-p5r7g) on UAT, 4 vCPUs, used from opencode through
`scripts/novaki_opencode_proxy.py`. Asked in plain words, it calls opencode's write tool, and
opencode asks before each write. `test.txt` holds what was asked, and the function proposed for
`area.py` is correct. The first request took 13.4 s, later ones 1 to 8 s.

Not visible in the screenshot: `shopping.txt` was asked to say "rice, sugar, tea" and holds
`rice: 1, sugar: 2, tea:`. Asked what is in it, Novaki answered "rice, sugar, tea" without opening
the file. So check a file before showing this as a success. In a separate run of 8 requests with
the same setup, 6 were right: it claimed a bug fix it never wrote, and misnamed a file asked for in Swahili.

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
