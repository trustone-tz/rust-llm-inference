# Architecture

This is a map of the whole stack, from the client that sends a request to the kernel that
multiplies the weights: what each part does, how a request flows through it, and the design
rules that shape the code. The README covers using it, `CLAUDE.md` holds the detailed design
notes and the measurements behind each decision, and `docs/benchmarks.md` holds every number.
Where this document says a choice "was faster", the run is recorded there.

![The stack, from clients to hardware](architecture/stack.svg)

The same in more detail, with the path of one request and what a forward pass does, on one page:
[low-level.svg](architecture/low-level.svg), or [as a PDF](architecture/low-level.pdf) to print on A3.

The diagrams are Graphviz sources in `docs/architecture/` (`*.dot`). To redraw one after you edit
it, run `dot -Tsvg stack.dot -o stack.svg`.

## Goals and constraints

- **Small machines first.** The targets are CPU-only hosts, Apple unified memory and GPUs with
  little VRAM. Memory, not arithmetic, is the budget that decides most designs. A model larger
  than the machine's memory should still run, for example Qwen4-35B-A3B on a 24 GB MacBook Air.
- **No ML framework.** Tensors, kernels, the GGUF loader, tokenizers, chat templates and model
  graphs are all written here. The only GPU dependencies are the platform APIs: Metal, and the
  CUDA driver and NVRTC, which are loaded at run time.
- **GGUF only, memory-mapped.** Quantized weights are read where they lie in the file.
- **One code path per decision, and it is measured.** A kernel or layout stays because a
  benchmark showed it faster on the hardware it targets. The ones that lost are recorded and
  removed.

## Layers of the stack

| Layer | What | Where |
|---|---|---|
| Clients | Coding agents such as opencode, any OpenAI-compatible client, the built-in chat page, the terminal | outside the repo; `crates/server/src/chat.html`; `crates/cli` |
| Interface | OpenAI-compatible HTTP with SSE streaming; a CLI | `rli-server`, `rli` |
| Generation | Chat formatting, tokenizing, tool calls, sampling, guessing ahead, prompt reuse | `rli-models`: `engine.rs` and its helpers |
| Model | Architecture configs, weight loading, the forward pass on the CPU, sessions and KV caches | `rli-models`: `config.rs`, `model.rs`, `model/qwen4.rs` |
| Backends | Metal and CUDA accelerators behind one trait | `rli-models`: `metal*.rs`, `cuda*.rs`, `backend.rs` |
| Kernels | CPU SIMD kernels, Metal shaders, CUDA kernels | `rli-core` |
| Storage | The GGUF parser over memory-mapped files; the prompt cache directory | `rli-gguf`; `prompt_cache.rs` |
| Hardware | CPU (NEON, AVX2, AVX-512 VNNI, AMX), Apple GPU, NVIDIA GPU | |

## Crates

Dependencies flow downward only: `rli`/`rli-server` → `rli-models` → `rli-core` and `rli-gguf`.

| Crate | Main files | Role |
|---|---|---|
| `rli-gguf` | `lib.rs`, `writer.rs`, `quantize.rs` | Parses the header, metadata and tensor table of a memory-mapped file (split files too), with tensors at absolute file offsets. Rejects malformed headers. Reads experts without the page cache (`Gguf::read`, `F_NOCACHE`) and gives the system access hints (`will_need`, `scattered`). Also a small writer for tests and the Q8_0 re-encoder behind `rli-quantize`. |
| `rli-core` | `quant.rs`, `matrix.rs`, `qdot.rs`, `simd.rs`, `ops.rs`, `half.rs` | Block layouts and the f32 reference dequantization. `QMatrix` matvec and matmul over quantized rows. Int8 dot-product kernels (NEON `dotprod`/`i8mm`, AVX2, AVX-512 VNNI, AMX, portable), picked at run time. RMSNorm, RoPE, softmax, SwiGLU. |
| | `metal.rs`, `metal.metal`, `stream.metal`, `metal/resident.rs` | The Metal device, buffers, batches and shaders (feature `metal`). `stream.metal` holds the expert-streaming kernels, and `resident.rs` asks macOS to keep the weights on the GPU. |
| | `cuda.rs`, `cuda.cu` | The CUDA device, the VRAM arena, launch batching and graphs, and kernels compiled with NVRTC (feature `cuda`). |
| `rli-models` | `config.rs`, `model.rs`, `model/qwen4.rs` | `Arch` covers Llama, Qwen2/3, Qwen2-MoE/Qwen3-MoE, DeepSeek V2/V3 (MLA), Spark X2.5/X2.6, Qwen4 and MiniGPT. Loads weights with shape checks, runs the decoder forward pass on the CPU, and holds the KV `Session` and the `Accelerator` trait. |
| | `backend.rs`, `metal.rs`, `metal/qwen4.rs`, `metal/experts.rs`, `cuda.rs`, `cuda/qwen4.rs` | The two `Accelerator` implementations, Qwen4's GPU forward passes, and Metal's expert streaming (`ExpertCache`). `backend::attach_default` picks the backend and how many layers it takes. |
| | `tokenizer.rs`, `chat.rs`, `tools.rs`, `tools/qwen4.rs` | Tokenizers: SentencePiece, and GPT-2 byte-level BPE with each model's pre-tokenizer. The chat format, chosen by fingerprinting the GGUF's Jinja template. OpenAI tools rendered in each model's format, the parsing of calls out of a reply, and a byte-level grammar that keeps a call well-formed. |
| | `engine.rs`, `sampler.rs`, `stop.rs`, `lookup.rs`, `prompt_cache.rs` | `Engine`, the generation loop both binaries share: prefix reuse, prompt slices, sampling, stop strings, speculative decoding with a draft model or with `lookup` guesses, and the on-disk prompt cache. |
| `rli-server` | `main.rs`, `http.rs`, `api.rs`, `tool_stream.rs`, `google.rs`, `chat.html` | Std-only HTTP/1.1 server: the OpenAI endpoints, SSE, `usage` and `timings`, tool calls streamed as they form, and API-key or Google ID-token auth. |
| `rli` | `main.rs`, `bin/rli-convert.rs`, `bin/rli-quantize.rs` | One-shot and interactive chat in the terminal; convert a Pythia checkpoint to GGUF; re-encode a GGUF to Q8_0. |

## The server

- **Endpoints.** `GET /` is the chat page and `GET /healthz` and `/livez` are liveness checks.
  `GET /v1/models`, `POST /v1/chat/completions` and `POST /v1/completions` are the API, either
  streamed (SSE) or whole. Responses carry OpenAI's `usage` (streams need
  `stream_options.include_usage`) and a non-standard `timings` field.
- **Auth.** With `RLI_API_KEY` set, `/v1/*` needs `Authorization: Bearer <key>`. A build with
  `--features google-auth` and `RLI_GOOGLE_CLIENT_ID` set also accepts Google ID tokens issued to
  that client. The tokens are RS256 JWTs, checked against Google's published keys.
- **Concurrency.** Each connection is a thread (`Connection: close`, at most 64, after which the
  server answers 503). There is one model. Each request being answered has a `Session` to itself
  while it generates, and `--parallel` (1 by default) is how many may at once; the others wait.
  Those that run take turns at the model, a pass at a time, the one that has used it least going
  next; with `--batch` (Qwen4's code on Metal) those past their prompt share passes. A request gets the session that shares the longest beginning with it and reuses that,
  which for an agent's growing conversation is nearly all of it.
- **Cancellation.** A client that disconnects or stops reading for 30 s cancels generation.
  `Engine::generate` checks between prompt passes and before each token, so the session stays
  consistent.
- **Tool calls.** `api.rs` turns the request's `tools` and past calls into the model's format.
  `tool_stream.rs` separates the reasoning, the text and the call blocks while they stream, so
  calls go out as OpenAI `tool_calls` deltas. Inside a call, a grammar masks the logits of tokens
  that would break it.
- **Warm-up.** After a start, `App::warm` fills empty expert slots from the usage the prompt cache
  remembered, between requests.

## Life of a request

1. **Load.** `Engine::load` maps the GGUF file (or every part of a split one), builds `Config`
   from its metadata, and `Model::load` resolves every tensor to a `Weight` (type, shape, file
   offset) after checking its shape. Nothing is copied: a `Weight` is a view into the mapping. The
   tokenizer, chat template and default system text come from the metadata.
2. **Attach a backend.** `backend::attach_default` gives the first *N* layers to the GPU backend
   built in: all of them by default, as many as fit when the model is too large, or the number
   `--gpu-layers N` sets. An MoE model larger than Metal's working set keeps every layer on the
   GPU and streams its experts (see below). A GPU that can't take the model at all falls back to
   the CPU with a warning.
3. **Render.** The server or CLI renders the messages, tools and past tool results with the
   model's chat template and tokenizes them.
4. **Reuse.** `Engine::generate` keeps the common prefix the session already holds. With
   `--prompt-cache`, it also loads a longer stored beginning from disk. That is a run of
   1024-token blocks, each holding its KV rows and, for Qwen4, the recurrent state at its end.
5. **Prompt.** The rest is evaluated in passes (`Model::prompt_slice`: 256 tokens, 512 with
   every layer on a GPU, 2048 for Qwen4 streaming on Metal). `Model::forward_batch` embeds the
   tokens and hands them to the accelerator for its layers. Any remaining layers run on the CPU
   (`cpu_layers`, in chunks of 128 tokens), followed by the final norm and the output head. Only
   the last token's logits are computed. New blocks go to the prompt cache as they complete.
6. **Decode.** Each step samples a token (`Sampler`), checks end-of-turn tokens and stop
   strings, and streams the text out as it becomes valid UTF-8. A draft model or `lookup` may
   guess several tokens, which one pass of the model checks (`Model::forward_rows`). At
   temperature 0 the reply is unchanged, and above it the model's distribution is kept.

## The model graph

A decoder layer is the usual pre-norm block:

1. RMSNorm, then the Q/K/V projections, with biases or per-head Q/K norms where the architecture
   has them.
2. RoPE, then causal attention over the KV cache.
3. The output projection, added to the residual stream.
4. RMSNorm, then the feed-forward network: a SwiGLU MLP, or a routed mixture of experts whose
   router picks the top-k experts per token and sums their outputs by the router's weights.

Some architectures differ from that block:

- **DeepSeek V2/V3:** latent attention (MLA), which caches one compressed row per token, plus
  grouped, biased routing.
- **Spark:** sliding-window layers, a gate per attention head, and GeGLU.
- **Qwen4:** four residual streams mixed per block, gated DeltaNet layers that carry a recurrent
  state instead of a KV cache (30 of its 40 layers), sparse attention over the key blocks an
  indexer picks, and a per-layer n-gram embedding table.

The same graph runs on every backend. Backends differ only in how they schedule and fuse it.

## Memory model

- **Weights stay in the mapping.** The CPU reads them in place. Metal wraps the offloaded
  layers' file ranges as no-copy buffers (unified memory), each under the device's maximum buffer
  size. CUDA copies only the offloaded layers into one VRAM arena. `--repack` (CPU, off by
  default) is the one exception.
- **KV caches are f16** on every backend (f32 in `precise` mode) and grow as tokens arrive.
- **Scratch is sized to the work seen**, not to the worst case. On a model that barely fits, a few
  tens of MB decide whether the GPU can run it, so check peak memory (`/usr/bin/time -l`) after
  changing what is allocated.
- **Model files are untrusted.** Shapes and metadata are checked against each other at load,
  because GPU kernels do no bounds checks. A test corrupts headers and requires an error, never a
  panic.

## Backends

Offload is by layer, never by individual matmul: per-matmul offload measured slower than the
CPU. A model that doesn't fit runs its first *N* layers on the GPU and the rest on the CPU, and
the two hand over the hidden state once per pass.

### CPU (always built)

- Activations are quantized to int8 per 32 values (`Q8Act`). Integer dot-product kernels in
  `qdot.rs`, chosen at run time from the CPU's features, multiply the weights in their own block
  format. Every kernel has a portable fallback.
- Decode is one row at a time. Prompts multiply blocks of weight rows against a chunk of tokens
  while those rows are in cache: `smmla` on ARM, interleaved 8- or 16-row panels with AVX2,
  AVX-512 VNNI or AMX on x86.
- MoE layers route each token, then run each used expert once over the tokens that picked it,
  with the experts side by side.
- Work is spread over rayon's pool (`pool()`), with the calling thread as one of its workers.

### Metal (macOS)

- Each token's offloaded layers are encoded into one command buffer with one sync. The encoder is
  concurrent, and a barrier goes only where a dispatch reads what the one before it wrote.
- Decode is weight streaming, so kernels are fused to cut the dispatches that must wait: a matvec
  that adds into the residual stream, gate, up and the activation in one, and RoPE with the cache
  store.
- Prompts run on `simdgroup_matrix` tiles (8 to 64 tokens) or the few-token kernel. Attention over
  the f16 cache has staged kernels per head size, and decode splits long contexts.
- MoE decode routes on the GPU with no sync. Prompts route on the CPU once per layer and pass.

### CUDA

- Kernels are compiled at run time with NVRTC from `cuda.cu`, in up to four compiles: the base one,
  the tensor-core kernels (compute capability 8.0+), the lean kernels (12.0+, for example the RTX
  5090) and FP4 (12.0 only).
- `Batch` queues a pass's launches. A decoded token, and each prompt-chunk length, is captured as
  a CUDA graph and replayed.
- The matmul kernel is picked per matrix and chunk length (`mm_each`): int8 matvecs for decode,
  and direct, dense or lean tensor-core kernels for longer chunks.
- MoE layers route on the GPU in decode and prompts alike. Long chunks sort (token, expert) pairs
  by expert, so each expert's weights are decoded once.

## Qwen4-35B-A3B on a 24 GB Mac: expert streaming

The opencode setup runs on this path. Its files are 33 GB, 11.5 GB of
which is the n-gram table, so the GPU can hold only part of them.

![A Qwen4 request on the Mac](architecture/qwen4-mac.svg)

- **Experts live in an `ExpertCache`** (`metal/experts.rs`). This is one buffer of equal slots,
  each holding one expert (6213 of the 10240 by default; `--expert-cache-gb` sizes it). Slots
  are evicted by use count. Missing experts are read from the file with `F_NOCACHE`, so they
  aren't held twice.
- **Prompt passes are routed by the CPU**, with one sync a layer. The experts already in slots
  start at once, while a thread reads the next layer's missing experts that the router scores
  say the pass will want.
- **Decode has no sync.** If a token's expert is missing, the GPU posts a request and spins, the
  CPU reads the expert into a staging area, and the GPU copies it into a slot (`stream.metal`).
- **The n-gram table** is read at random, 72-byte rows at a time, 16 rows a token. `MADV_RANDOM`
  stops macOS from reading the pages around each row, and touch threads read the next pass's
  rows while this pass runs.
- **The GPU is kept at speed.** macOS slows a GPU that is idle between syncs, so a thread spins
  only in those gaps (`keep_awake`). `resident.rs` asks for the weights every 0.5 s for 3 minutes
  after the last use, so macOS doesn't take them back.
- **Prompt reuse across requests and restarts.** A pass keeps Qwen4's recurrent state at each
  1024-token block end it crosses, and the prompt cache saves those states with the blocks. It
  also keeps how much each expert was used, which the server reloads after a restart.
- **Guessing.** `--lookup` (12 by default here) guesses the next tokens from where the text's
  last tokens appeared before, which suits an agent's edits that repeat what it read. A wrong
  guess goes back to a checkpoint of the recurrent state.

Peak memory is about 14.4 GB. The side-by-side against Magnitude is in `docs/benchmarks.md`
(2026-12-18).

## Accuracy

There are two numeric modes:

- **Default (fast).** Int8 activations on the CPU and in CUDA's int8 kernels, and f16 tiles and
  caches on the GPUs. Logits differ from f32 by roughly 0.1–0.6, and the top-1 token is
  preserved.
- **`precise`.** f32 activations everywhere. Logits match an independent NumPy forward pass
  (`scripts/ref_forward.py`, `ref_forward_qwen4.py`) to about 4e-5 on the CPU and 1e-4 on Metal.

Tests that compare logits use `precise`. Different SIMD kernels, and some GPU kernels whose parts
add in varying order, can legitimately differ in the last bits, so a kernel is validated against
`precise`, not against another kernel's output. MoE models on long prompts are compared by their
first differing expert choice, since two experts tied to within rounding can send two backends
different ways.

## Deployment

- **Local.** `cargo build --release` gives CPU + Metal on macOS. On Linux, the default build is
  CPU-only; add `--features rli/cuda,rli-server/cuda` for CUDA, which needs no toolkit to build.
  Run `rli-server -m model.gguf --port 8080`, and point an OpenAI client at
  `http://127.0.0.1:8080/v1`.
- **Container.** The `Dockerfile` builds a CPU-only `rli-server` on Debian slim. It runs as a
  non-root user under `tini`, reads the model from `/models` (`RLI_MODEL`), and has a health check
  on `/healthz`. A `bench` stage builds the benchmark tool.
- **CI.** `.github/workflows/ci.yml` runs fmt, clippy and the Linux x86 tests on every push to
  `main` and on PRs. `bench.yml` runs the comparison with llama.cpp on demand. Metal, NEON and
  CUDA are checked by hand (see `CLAUDE.md`).

## Validation and tooling

| What | How |
|---|---|
| Unit and integration tests | `cargo test --workspace --release` (CPU, plus Metal on macOS). CI's Linux x86 run is the only one that runs the AVX2 kernels. |
| CUDA | Checked by hand on an NVIDIA GPU: tests with and without the tensor-core and lean kernels, and logits against the NumPy reference |
| Logits | `dump_logits --precise` against `scripts/ref_forward.py`, both batched and `--per-token` |
| Tokenizer, chat format | `scripts/check_tokenizer.py`, `scripts/check_chat_template.py` |
| Tool calls | `scripts/eval_tool_calls.py` over `scripts/tool_cases.json`; `examples/spec_accept.rs` for draft acceptance |
| Int8 accuracy | `eval_quant`: perplexity, KL divergence and top-1 agreement against f32 |
| Speed | `bench` (fixed-length prompt and decode runs), kernel microbenchmarks, and `scripts/bench_compare.py` against llama.cpp. `RLI_METAL_PROF=1` and `RLI_CUDA_PROF=1` time each kernel. |

## Where to start reading

- **A request:** `handle` and `complete` in `crates/server/src/api.rs`, then `Engine::generate` in
  `crates/models/src/engine.rs`.
- **One token end to end on the CPU:** `Model::forward_batch` and `cpu_layers` in
  `crates/models/src/model.rs`.
- **How a backend plugs in:** the `Accelerator` trait in the same file, then `Metal::pass` in
  `crates/models/src/metal.rs` or `Cuda::pass` in `crates/models/src/cuda.rs`.
- **Qwen4 on the Mac:** `crates/models/src/metal/qwen4.rs` and `metal/experts.rs`.
- **A kernel and its host side:** for example, `attn_flash` in `crates/core/src/cuda.cu` and
  `Batch::attention` in `crates/core/src/cuda.rs`.
