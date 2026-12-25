# Expert map

Shows which experts of an MoE model ran for each token, layer by layer, as one HTML page that
works offline:

```sh
cargo run --release -p rli-models --example expert_map -- <model.gguf> \
  crates/models/examples/expert_map_questions.tsv out.html [--max-tokens 48] [--threads N]
```

The questions file has a line of group names, then a question per line in each group, separated by
tabs. The page holds the questions and the replies, so keep private ones out of a page you share.

The page steps through a question and its reply, then shows how often each expert ran, how often a
choice was nearly a tie, and where the first two groups differ. Reading it:

- It shows what was active, not why. To learn what an expert does, turn it off and see what breaks.
- Expert 5 of one layer has nothing to do with expert 5 of another.
- "Never ran" depends on how much text there was: with few tokens most experts are unused.
- Two groups always differ somewhat, since their questions do. The page gives the difference between
  halves of one group beside it; only what is above that can come from the group itself. The halves
  hold different questions, so a group with more varied questions raises it.

It runs on the CPU, a token at a time, with int8 activations as served. `Model::set_trace` starts
recording the choices, `Model::take_trace` returns them; the GPU backends don't record. A prompt evaluated in one
pass can send a near-tie to the other expert than this does.

## Live, in the chat page

An account in `RLI_ADMIN_EMAILS` gets a grid button in the chat page's header. The panel it opens
lights up as a reply is written; after it, pick a piece of the text to see its experts again. It
covers the newest reply only, not the prompt, and nothing of it is saved. The button is missing
where the model has no experts or a GPU runs its layers.

The page asks for it with `"experts": true` in `/v1/chat/completions` (403 for anyone else; needs
`stream`, no `tools`). Each event with text then has a non-standard `experts`: a row per token,
`[expert, weight, expert, weight, ...]` over the layers in turn, weights in hundredths. The size of
the grid is in `/v1/models`, as `experts`, for admins. novaki-sw2 decoded at the same speed with it
on and off (176 tok/s on the M4's CPU, 2026-12-25).
