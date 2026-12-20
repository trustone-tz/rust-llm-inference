# Progress

Dated notes on how models served by rli behave in use, with screenshots in `progress/`.
Measurements worth comparing go in `benchmarks.md`.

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
