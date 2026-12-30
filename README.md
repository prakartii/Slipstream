# Slipstream

[![CI](https://github.com/prakartii/Slipstream/actions/workflows/ci.yml/badge.svg)](https://github.com/prakartii/Slipstream/actions/workflows/ci.yml)

An LLM inference engine and server written in Go, standard library only: a
from-scratch Llama forward pass, continuous batching, a paged (block-table) KV
cache with paged attention, and prefix caching, measured against a naive
one-request-at-a-time baseline.

It is CPU-only and pure Go, runs small models, and is **far slower than
optimized engines such as llama.cpp**. The point is the serving machinery, built
so that it can be read, tested and measured.

![Live dashboard showing KV cache blocks, throughput, queue depth and prefix cache hit rate under load](docs/images/dashboard.gif)

## Quick start

Needs Go 1.22 or newer. The script downloads a 60 MB model and its tokenizer and
checks their SHA-256 ([sources and licenses](docs/MODELS.md)).

```sh
git clone https://github.com/prakartii/Slipstream.git
cd Slipstream
sh scripts/fetch_model.sh 15M
# Windows: powershell -ExecutionPolicy Bypass -File scripts\fetch_model.ps1 15M
go run ./cmd/slipstream serve
```

Then, in another terminal (the dashboard is at <http://127.0.0.1:8080/dashboard>):

```sh
curl http://127.0.0.1:8080/v1/completions \
  -d '{"prompt": "Once upon a time", "max_tokens": 40, "temperature": 0}'

go run ./cmd/loadgen -concurrency 8 -requests 64    # put some load on it
```

No model to hand? `go run ./cmd/slipstream serve -fake` runs the server and
scheduler with a deterministic stand-in for the model.

## What is in it

- **Model:** llama2.c checkpoint loader, BPE tokenizer and Llama forward pass
  (RMSNorm, RoPE, grouped-query attention, SwiGLU). Matches llama2.c's greedy
  tokens on all four TinyStories checkpoints.
- **Paged KV cache:** fixed-size blocks from one preallocated pool, a block
  table per sequence, reference counting and copy-on-write. Attention reads keys
  and values through the tables, with output bit-identical to a contiguous cache.
- **Continuous batching:** one scheduler goroutine admits and retires sequences
  every iteration, with preemption when the pool runs out, FCFS or
  shortest-prompt-first order and optional chunked prefill.
- **Prefix cache:** an exact block trie that shares the blocks of common prompt
  prefixes, with LRU eviction.
- **Server:** OpenAI-style `/v1/completions` and `/v1/chat/completions` with
  server-sent events, cancellation on disconnect, limits, timeouts, graceful
  shutdown, `/health`, Prometheus `/metrics` and `/dashboard`.

## Architecture

```
HTTP client
    │  JSON / SSE
    ▼
server ──── engine.Engine ───┬── sched     continuous batching ── kv, prefix
                             └── baseline  one request at a time ── kv
                                    │
                             engine.Backend ─┬── model   tokens in, logits out
                                             │     └── tensor  kernels, worker pool
                                             └── fake    no weights, for tests
```

[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) has the data flow and a log of
every design decision.

## Benchmarks

stories15M on a laptop (Intel i7-13700H, 16 GB, Windows 11, Go 1.27.5). Closed
loop, 64 requests per cell, 144 prompt and 48 generated tokens, medians of five
repetitions. The load generator shares the machine with the server. Ranges, raw
data and the full analysis are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

**Shared prompts** (the first 128 tokens are one of 4 common prefixes):

| Clients | Server | Output tok/s | TTFT p50 ms | TTFT p99 ms | Longest token gap ms | End-to-end p99 ms |
|--:|---|--:|--:|--:|--:|--:|
| 1 | naive | 79 | 179 | 222 | 21 | 742 |
| 1 | batching + prefix cache | 99 | 38 | 182 | 21 | 654 |
| 8 | naive | 81 | 4217 | 4784 | 19 | 5273 |
| 8 | batching | 137 | 1259 | 1351 | 1158 | 2913 |
| 8 | batching + prefix cache | 222 | 177 | 1182 | 1017 | 2702 |
| 8 | + chunked prefill | 214 | 81 | 1673 | 118 | 3248 |
| 32 | naive | 91 | 14550 | 19014 | 29 | 19406 |
| 32 | batching | 148 | 4890 | 5700 | 5519 | 11086 |
| 32 | batching + prefix cache | 207 | 678 | 4568 | 4294 | 9541 |
| 32 | + chunked prefill | 204 | 1036 | 7742 | 180 | 12856 |

**Unique prompts:**

| Clients | Server | Output tok/s | TTFT p50 ms | TTFT p99 ms | Longest token gap ms | End-to-end p99 ms |
|--:|---|--:|--:|--:|--:|--:|
| 8 | naive | 83 | 4100 | 4769 | 19 | 5192 |
| 8 | batching | 138 | 1244 | 1335 | 1162 | 3289 |
| 32 | naive | 80 | 18665 | 19238 | 29 | 19591 |
| 32 | batching | 147 | 4985 | 5441 | 5244 | 10760 |
| 32 | + chunked prefill | 150 | 3448 | 8533 | 171 | 15125 |

What to take from it:

- **Batching gives 1.6-1.8x throughput, not more.** It reads the weights once per
  batch; on this CPU the output matmul goes from 3.5 to 6.4 GMAC/s at batch 8
  and hardly further.
- **The prefix cache is the larger win for first-token latency,** when prompts
  share text. With unique prompts it neither helps nor costs anything
  measurable.
- **Batching has a price:** without chunked prefill, decoding sequences stall
  for seconds while a wave of new prompts is computed. Chunking fixes the stall
  and pays for it in tail first-token and end-to-end latency.

**int8 weights** (`-int8`) cut weight memory to a quarter with no measurable
loss of quality, but run **slower** than float32 (89 against 116 tokens/s on
stories15M): without SIMD, integer multiplies cost more instructions than float
ones. [Details](docs/BENCHMARKS.md#int8-quantization-stretch).

## Design decisions

- Keys and values live in blocks from the start, so sharing a prefix is a matter
  of pointing two tables at the same block.
- The prefix cache compares tokens exactly instead of trusting a hash.
- Preemption recomputes rather than swaps: there is nowhere faster to swap to.
- One goroutine owns all scheduling state; handlers talk to it through channels.
- Idle workers sleep. Spinning was 45% faster for one request and used about
  seven times the CPU.

## Testing

```sh
go test ./...        # no downloads needed
go test -race ./...  # needs cgo
```

The tests compare paged with contiguous attention, batched with solo output and
cached with uncached output; check allocator invariants under random
operations; fuzz the tokenizer and request parsing; and stress the server with
cancellations, disconnects and shutdown under load. Tests that need real weights
are skipped without them.

## Limitations

- CPU only, with no SIMD: Go reaches it only through assembly, which this
  project does not use.
- Small TinyStories models. They write simple children's stories; they are not
  useful assistants, and the chat endpoint just continues the message text.
- One model, one process.
- Not hardened for the open internet: no authentication or rate limiting. It
  listens on localhost by default.
- Benchmarks come from one laptop, where repeated runs can differ by 20-30%.

## Roadmap

- SIMD kernels in Go assembly, which would also make int8 worth its while
- Speculative decoding
- Sharing prefix computation between requests admitted together

## License

[MIT](LICENSE). Model weights are not part of this repository; see
[docs/MODELS.md](docs/MODELS.md).
