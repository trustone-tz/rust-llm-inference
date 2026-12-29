# rust-llm-inference

An LLM inference engine written from scratch in Rust, for machines with little to spare: CPU-only
hosts, Apple unified memory and low-VRAM GPUs.

It has no ML framework underneath (no candle, burn or ggml bindings). The tensors, the SIMD and GPU
kernels, the GGUF loader, the tokenizers and the model graphs are all implemented here.

- **`rli`**: a command-line tool for one-shot prompts and interactive chat.
- **`rli-server`**: an OpenAI-compatible HTTP server (`/v1/chat/completions`, with streaming) that
  also serves a small chat page at `/`.

## What it supports

| Area | Support |
|---|---|
| Weights | GGUF, memory-mapped and read in place |
| Quantization | F16/BF16, Q4_0, Q8_0, Q4_K, Q5_K, Q6_K, NVFP4; Q4_1, Q5_0 and Q5_1 also load |
| Models | Llama family (Llama 2/3, Mistral, dense Qwen) and mixture-of-experts (Mixtral, Qwen MoE, DeepSeek V2 and V3 on the CPU, Metal and CUDA); Spark X2.5/X2.6 on the CPU |
| CPU | AVX2 and AVX-512 VNNI on x86, NEON on ARM, chosen at runtime, with a portable fallback |
| GPU | Apple Metal, and CUDA (checked by hand on an NVIDIA A100; CI only compiles it) |

## Quick start

You need Rust (the version is pinned in `rust-toolchain.toml`) and a GGUF model file.

```sh
cargo build --release                         # macOS: CPU + Metal
cargo build --release --no-default-features   # CPU only

target/release/rli -m model.gguf -p "Explain memory mapping in one paragraph."
target/release/rli -m model.gguf              # interactive chat
target/release/rli-server -m model.gguf --port 8080
```

Useful flags: `--gpu-layers N` (`0` keeps everything on the CPU), `--threads N`, `--ctx N`,
`--temp F`, and `--repack` (see below). `rli --help` lists the rest.

On a Mac, a mixture-of-experts model larger than the GPU's memory still runs there: the experts used
most stay in memory and the others are read from disk as they are needed. On a 24 GB M4,
Qwen4-35B-A3B (33 GB of files) reads prompts at 195-298 tok/s and writes 17-19, or 33-40
where a reply repeats what was read, as edits do: it guesses the next 12 tokens from the
conversation and checks them in one pass (`--lookup 0` turns that off). The cache takes what a
5 GB margin leaves of the GPU's memory, about 11 GB there; `--expert-cache-gb N` makes it smaller, for
other programs' sake, or larger.

## Quantizing

`rli-quantize <in.gguf> <out.gguf> q8_0` rewrites a model's float weight matrices and expert stacks
as Q8_0, about half of F16's size and close to it in quality; norms, MoE routers, metadata and the
tokenizer are copied as they are. Useful for models exported only in F16 (minimal-llm's MiniGPT); llama.cpp's quantized
files already load as they are.

## Docker

`ezrankayamba/rli-server` is a CPU-only image of the server (linux/amd64 and linux/arm64) that
serves one model. The model is not in the image: mount the folder that holds it and name the
file with `RLI_MODEL`.

```sh
docker run -d --name rli --restart unless-stopped -p 8080:8080 \
  -v /srv/models:/models:ro \
  -e RLI_MODEL=/models/Qwen3-4B-Q4_K_M.gguf \
  ezrankayamba/rli-server:latest

curl localhost:8080/healthz   # ok
```

Or with `compose.yaml` from this repo:
`MODEL_DIR=/srv/models RLI_MODEL=/models/Qwen3-4B-Q4_K_M.gguf docker compose up -d`.

With `RLI_MODEL_URL` set, a model missing at `RLI_MODEL` is downloaded there on first start and
reused after that. The folder must then be writable by uid 10001 (drop the `:ro`), or use a
named volume, which already is:

```sh
docker run -d --name rli --restart unless-stopped -p 8080:8080 -v rli-models:/models \
  -e RLI_MODEL=/models/Qwen3-4B-Q4_K_M.gguf \
  -e RLI_MODEL_URL=https://huggingface.co/unsloth/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf \
  ezrankayamba/rli-server:latest
```

The download goes to `<model>.part` and is renamed when whole; a restart resumes it. Set
`RLI_MODEL_SHA256` to have it checked first (a mismatch removes it and stops the container), and
`HF_TOKEN` for gated Hugging Face repos. The healthcheck allows two minutes to start, so the
container shows unhealthy during a longer download (`docker logs rli` says when it is done).

| Variable | Flag | Default |
|---|---|---|
| `RLI_MODEL` | `--model` | `/models/model.gguf` |
| `RLI_MODEL_URL`, `RLI_MODEL_SHA256` | (download, above) | none |
| `RLI_CTX` | `--ctx` | 4096 |
| `RLI_THREADS` | `--threads` | one per core the container may use |
| `RLI_DRAFT`, `RLI_DRAFT_TOKENS` | `--draft`, `--draft-tokens` | none |
| `RLI_REPEAT_PENALTY` | `--repeat-penalty` | 1 (none) |
| `RLI_EXTRA_ARGS` | switches such as `--repack` | none |
| `RLI_PORT` | `--port` | 8080 |
| `RLI_API_KEY` | (environment only) | none |
| `RLI_GOOGLE_CLIENT_ID` | (environment only; build with `--features google-auth`) | none |
| `RLI_CHAT_BRAND` | (environment only) a folder with `name.txt`, `logo.svg` and `icon.svg` for the chat page | plain "rli" |

Arguments after the image name go to `rli-server` as they are. The container runs as uid 10001,
which must be able to read the model (and write its folder to download it), and reports healthy once `/healthz` answers. The weights
are memory-mapped, so give it RAM for the model file plus about 1 GB. With `RLI_API_KEY` set,
`/v1/*` requires `Authorization: Bearer <key>` (the chat page takes it in its settings), while `/`,
`/healthz` and `/livez` stay open. Without it the API has no authentication: keep the port on a
trusted network or behind a reverse proxy.

With `RLI_GOOGLE_CLIENT_ID` set to an OAuth web client ID (its authorized JavaScript origin is the
server's URL), anyone who signs in with Google may use `/v1/*`: the chat page shows the button, and
the server checks each ID token's signature against Google's keys, its audience, issuer, expiry and
verified email. The API key, if set, keeps working alongside it. The image doesn't build this in;
use `cargo build --release -p rli-server --no-default-features --features google-auth`.

Build it yourself with `docker build -t rli-server .`, or for both architectures with
`docker buildx build --platform linux/amd64,linux/arm64 -t <name> --push .`.

## Tool calls

On models whose chat template has Qwen's tool format (Qwen2.5, Qwen3), `/v1/chat/completions`
takes OpenAI `tools` and returns `tool_calls`. Function parameters are limited to an object of
strings (each optionally an `enum`), numbers, integers and booleans, required or optional, each with an
optional `description`. Bounds, patterns and defaults are shown to the model but not enforced, and refused
for a function with `strict: true`; anything else and
`tool_choice` other than `"auto"` or `"none"` are rejected with a 400. With `stream`, calls arrive as OpenAI's `delta.tool_calls`
once each block closes, and Qwen3 reasoning as `delta.reasoning_content`. While the model writes a call, its
sampling is constrained so the call can only name a listed function, give each of its keys once,
pick enum values from their lists and write numbers as JSON numbers (an integer at most 18 digits,
an exponent at most 2). Qwen3 answers tools requests without thinking first.
Spark X2.5/X2.6 templates take tools too, in their own call format
(`<tool_call>name<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>`), but without that
constraint: there is no grammar for it. Novaki (`minigpt-hybrid`) uses Qwen's format, with the same
limits and constraint, and also takes messages with `tool_calls` and `tool` results.
For models that take tool results (Novaki, Qwen4), the chat page has a setting, off by default, that
offers the model a calculator, today's date and, with `--news-tool` or `--search`, news search, and with
`--weather-tool` the weather from Open-Meteo (free for non-commercial use). The page runs the calls
and shows them above the reply. `--sessions 2` lets the server keep what these decisions share between messages, and
`--preload` reads the model into memory before serving. `--stop-loops` ends a reply that has begun to repeat itself
over and over, as small models do.

`--parallel N` answers up to N requests at once instead of one after another (the default, 1). They take turns at the
model pass by pass, the next turn going to the one that has used it least, so a short question no longer waits for a long
reply to end. Together they are no faster: two replies at once are each written at about half the speed. Each request has a
session of its own, with its memory.

`--batch`, with `--parallel`, has replies that are being written share the model's passes instead (prompts still take turns).
It is for Qwen4 and Novaki with every layer on Metal, off by default, and pays where the model fits in memory: four Novaki
replies at once are written about 2.5 times as fast as one, but four of Qwen4-35B-A3B on a 24 GB Mac only 1.3 times as fast as in
turns, and two no faster. A reply may be worded differently from the same one written alone.

`--tool-examples` lets coding agents such as opencode use Novaki's tool calls: it puts a few example exchanges before a
request that offers tools named `read` (with a `path`) or `write` (`path` and `content`), without which Novaki rarely calls them. They
count as prompt tokens, about 430 for both; `"tool_examples": false` in a request leaves them out. The model still often
writes the wrong text into a file (`docs/novaki-tool-training.md`), so have the agent ask before each write.

Qwen4 takes what coding agents send: parameters of any JSON schema, and messages with
`tool_calls`, `reasoning_content` and `tool` results. Its calls are constrained to the listed
functions and their parameters, each given once; values are free text, and the schemas decide
which are read as numbers, booleans or JSON. Nothing checks a value's type, or that every required
parameter is there. For
[opencode](https://opencode.ai), start the server with a larger context and a place to keep
evaluated prompts (`rli-server -m <model> --ctx 32768 --prompt-cache ~/.cache/rli`) and add it to
`~/.config/opencode/opencode.json`:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "model": "rli/qwen4-35b-a3b",
  "agent": { "title": { "disable": true } },
  "permission": { "skill": "deny" },
  "provider": {
    "rli": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "rli (local)",
      "options": { "baseURL": "http://127.0.0.1:8080/v1", "apiKey": "local", "timeout": false, "chunkTimeout": 3600000 },
      "models": {
        "qwen4-35b-a3b": {
          "tool_call": true,
          "reasoning": true,
          "interleaved": { "field": "reasoning_content" },
          "limit": { "context": 32768, "output": 8192 },
          "variants": { "thinking": { "chat_template_kwargs": { "enable_thinking": true } } }
        }
      }
    }
  }
}
```

The title agent is off because its request would replace the conversation in the server's one
KV cache. Denying `skill` leaves the list of installed skills out of the prompt, which can be
half of it.

An agent's first prompt is thousands of tokens of instructions and tools. `--prompt-cache <dir>`
(CPU and Metal) stores it in blocks of 1024 tokens, so later conversations that start the same
way go on from the last block they share, after a restart too: on a 24 GB M4 Mac opencode's first
action with Qwen4-35B-A3B came after about 7 s instead of 31 s. The directory takes up to
`--prompt-cache-gb` (4 by default) and holds what the prompts say. It also keeps which experts of a
mixture-of-experts model larger than memory were used most, and a restarted server reads those in
between requests.

```sh
curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d @- <<'JSON'
{
  "messages": [
    {
      "role": "system",
      "content": "You operate a loan app by calling tools. The loan_application form has the fields amount, full_name and phone. The user may speak English, Swahili or both. Write amounts as digits (elfu = 1000, laki = 100000, milioni = 1000000)."
    },
    {
      "role": "user",
      "content": "Nifungulie fomu ya mkopo, jina ni Asha Juma, kiasi laki tano"
    }
  ],
  "tools": [
    {
      "type": "function",
      "function": {
        "name": "fill_field",
        "description": "Fill one field of a form.",
        "parameters": {
          "type": "object",
          "properties": {
            "form_id": {
              "type": "string",
              "enum": [
                "loan_application"
              ]
            },
            "field_id": {
              "type": "string",
              "enum": [
                "amount",
                "full_name",
                "phone"
              ]
            },
            "value": {
              "type": "string"
            }
          },
          "required": [
            "form_id",
            "field_id",
            "value"
          ],
          "additionalProperties": false
        },
        "strict": true
      }
    }
  ],
  "tool_choice": "auto",
  "temperature": 0
}
JSON
```

A request without a `temperature` gets 0.3 (OpenAI's default is 1).

With Qwen3-8B Q4_K_M this returns two calls, `fill_field` with `full_name` = `Asha Juma` and with
`amount` = `500000` (`finish_reason: "tool_calls"`). On an M4 Mac the request takes 2.3 s on
Metal and 3.0 s on the CPU once the system prompt and tools are in the KV cache, nearly all of
it the 78-token reply. Inside a call, the text the schemas leave no choice over (the JSON around
the values, here the function name too) is evaluated in one batch instead of a token at a time,
which halved that; the constraint itself adds about 0.1 ms a token (`docs/benchmarks.md`,
2026-11-21).

On 60 written English and Swahili requests (`scripts/tool_cases.json`), Qwen3-14B with thinking
off and the draft below gets 59 right at a median of 1.8 s on an M4 Mac, Qwen3-8B 56 at 0.9 s,
when the client first writes spoken amounts as digits (`scripts/number_words.py`); without that
step the models get amounts wrong (elfu ishirini as 2000). Thinking did not help (58 of 60, about
21 s). See `docs/benchmarks.md`, 2026-11-21.

`--draft models/Qwen3-0.6B-Q8_0.gguf --draft-tokens 6` (rli-server and rli) speculates with the
smaller model: it guesses the next tokens and the main model checks them in one pass. At
temperature 0 it keeps those it would have chosen itself, so replies stay the same; above it,
standard speculative sampling keeps the main model's distribution of replies (they did on every request of the
tool-call eval, `scripts/eval_tool_calls.py`). The request above then takes about 1.2 s warm on
Metal, and tool-call requests about half their time on Qwen3-8B and Qwen3-14B. The draft stops
guessing while too few of its guesses stand (Qwen3-0.6B at Swahili prose). It needs its 0.64 GB
of weights in memory, plus 0.3 GB measured for its cache and scratch on two requests (the cache
grows with use, to 0.47 GB at 4096 positions).

## Performance

Against llama.cpp v0.9.0 on the same machines (`docs/verdict.md`, 2026-11-21), rli runs at
1.13x its speed on a weighted average, 1.07x without one outlier, ahead in 37 of 64 cases and
behind in 13. Speed ratios, rli / llama.cpp:

| Backend | Prompts | Decode |
|---|---:|---:|
| CUDA (RTX 5090) | 1.12 | 0.97 |
| Metal (Apple M4) | 0.97 | 1.04 |
| Apple M4 CPU | 1.45 | 0.99 |
| x86 CPU (two Xeons with AMX, an EPYC 7763) | 1.37 | 1.26 |

One thread, Llama-3.2-1B Q4_K_M, on GitHub-hosted runners (CPUs vary from run to run, so
compare within a row only):

| CPU | rli prompt tok/s | llama.cpp | rli decode tok/s | llama.cpp | rli peak memory | llama.cpp |
|---|---:|---:|---:|---:|---:|---:|
| Xeon 6975P-C | 126.4 | 140.9 | 16.3 | 11.8 | 862 MiB | 1661 MiB |
| Xeon 8573C | 100.8 | 71.3 | 12.7 | 10.1 | 862 MiB | 1331 MiB |
| EPYC 7763 (Zen 3) | 52.0 | 48.3 | 17.9 | 17.3 | 862 MiB | 1331 MiB |

By default the weights stay in the file mapping, which is why `rli` needs less memory. `--repack`
copies the Q4_K weights into an interleaved layout at load, as llama.cpp does: one-thread decode
on Zen 4 and Zen 5 gains up to 18%, and memory use rises to about llama.cpp's.

Where rli is behind: Metal prompts on very small models (SmolLM2-135M 15-21%), Llama-3.2-1B on
the M4 CPU (prompts 7-12%, one-thread decode 12%), long Mistral-7B prompts on the RTX 5090 (6-8%
from 512 tokens), and CUDA decode (1-5%).

Every number, the run that produced it, and the experiments that did not work are in
[docs/benchmarks.md](docs/benchmarks.md).

## Accuracy

The fast CPU path quantizes activations to 8 bits. Against 32-bit float activations, on dense models
the next-token choice agrees 96-99.6% of the time and perplexity stays within 0.3%. An exact mode
matches an independent NumPy forward pass (`scripts/ref_forward.py`) to within 4e-5 on the CPU.

NVFP4 models (NVIDIA's ModelOpt checkpoints) keep 8-bit activations too, on GPUs as well: on an
RTX 5090, Qwen3-8B-NVFP4 agrees with 32-bit activations on 99.2% of next tokens. `--fp4-acts`
runs their prompts with 4-bit activations on Blackwell's FP4 tensor cores instead, as llama.cpp
does by default: up to 1.8x faster over long prompts, but 90% agreement.

## Layout

A Cargo workspace; dependencies flow downward only.

| Crate | Contents |
|---|---|
| `crates/core` | Quantized block formats, matrix kernels (CPU SIMD, Metal, CUDA) and basic ops |
| `crates/gguf` | Memory-mapped GGUF parser |
| `crates/models` | Model graphs, KV cache, tokenizers, chat templates, sampling and the generation API |
| `crates/cli` | The `rli` binary |
| `crates/server` | The `rli-server` binary |

`CLAUDE.md` holds the detailed design notes and the validation workflow.

## Tests

```sh
cargo test --workspace --release
cargo clippy --workspace --all-targets -- -D warnings
```

## Licence

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT),
at your option.
