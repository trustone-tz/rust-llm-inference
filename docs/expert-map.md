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

It runs on the CPU, a token at a time, with int8 activations as served. `Model::trace` records the
choices, `Model::take_trace` returns them; the GPU backends don't record. A prompt evaluated in one
pass can send a near-tie to the other expert than this does.
