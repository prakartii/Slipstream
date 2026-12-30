# Slipstream

An LLM inference engine and server in Go: a from-scratch Llama forward pass,
continuous batching, a paged (block-table) KV cache with paged attention, and
prefix caching, benchmarked against a naive one-request-at-a-time baseline.
CPU only, pure Go, standard library only in the core.

## Architecture

See `docs/ARCHITECTURE.md` for the data flow and the decision log.

| Package              | Responsibility |
|----------------------|----------------|
| `internal/tensor`    | float32 kernels, worker pool, parallel and batched matmul |
| `internal/tokenizer` | BPE tokenizer for llama2.c `tokenizer.bin` |
| `internal/model`     | llama2.c checkpoint loader and Llama forward pass (paged attention) |
| `internal/sampler`   | greedy / temperature / top-k / top-p with a per-request seeded RNG |
| `internal/kv`        | block allocator, block tables, refcounts, copy-on-write |
| `internal/prefix`    | prefix cache over chained block hashes, LRU eviction |
| `internal/enginetest`| behaviour tests shared by every engine |
| `internal/engine`    | `Engine` (server-facing) and `Backend` (forward pass) contracts, `Fake` backend |
| `internal/sched`     | continuous-batching scheduler (one goroutine) |
| `internal/baseline`  | naive engine: one request at a time, no batching, no prefix cache |
| `internal/server`    | OpenAI-compatible HTTP API, SSE, health, metrics, dashboard |
| `internal/metrics`   | counters, gauges, histograms in Prometheus text format |
| `cmd/bench`          | benchmark matrix runner and table generator |
| `internal/loadgen`   | open-loop and closed-loop load generation |
| `cmd/slipstream`     | server binary |
| `cmd/loadgen`        | load generator binary |

## Repo layout

```
cmd/            binaries
internal/       all library packages
scripts/        model download and helper scripts
docs/           ARCHITECTURE.md, MODELS.md, BENCHMARKS.md
benchmarks/     results/ holds raw benchmark output
models/         downloaded weights (git-ignored, never committed)
```

## Commands

```sh
go build ./...
go vet ./...
go test ./...
go test -race ./...                              # required before every commit
go test -run '^$' -bench . -benchmem ./...       # Go benchmarks
go test -run '^$' -fuzz '^FuzzCompletionRequest$' -fuzztime 90s ./internal/server
go test -run '^$' -fuzz '^FuzzChatRequest$' -fuzztime 90s ./internal/server
go test -run '^$' -fuzz '^FuzzRoundTrip$' -fuzztime 90s ./internal/tokenizer
go run honnef.co/go/tools/cmd/staticcheck@v0.8.2 ./...   # lint (needs a recent Go)
gofmt -l .                                       # must print nothing
```

On Windows, `-race` needs cgo and a 64-bit mingw-w64 GCC (the old MinGW.org
GCC does not work). Point Go at it for the command:

```powershell
$env:CGO_ENABLED = '1'
$env:CC = "$HOME\tools\w64devkit\bin\gcc.exe"
$env:PATH = "$HOME\tools\w64devkit\bin;$HOME\tools\go\bin;$env:PATH"
go test -race ./...
```

Models and reference comparison:

```sh
sh scripts/fetch_model.sh 260K 15M 42M 110M      # or scripts\fetch_model.ps1
go run ./cmd/slipstream generate -prompt "Once upon a time"
go run ./cmd/slipstream serve                    # continuous batching, 127.0.0.1:8080
go run ./cmd/slipstream serve -mode naive        # the baseline
go run ./cmd/slipstream serve -fake              # no weights needed
go run ./cmd/loadgen -concurrency 8 -requests 64 # drive a running server
go run ./cmd/bench run -out benchmarks/results/15M.json
go run ./cmd/bench report -in benchmarks/results/15M.json
sh scripts/bench_scheduling.sh 3                 # policy and chunking matrix
sh scripts/reference/run.sh 260K 15M             # compare with llama2.c (WSL on Windows)
SLIPSTREAM_ALL_MODELS=1 go test ./internal/model # golden tests incl. 42M and 110M
```

Tests must not need downloaded weights. Tests that do are skipped when the
file under `models/` is absent.

## Conventions

- Idiomatic Go; small packages under `internal/`.
- Cancellation through `context.Context`.
- No global mutable state.
- Deterministic behaviour with explicit seeds.
- Errors are wrapped with context (`fmt.Errorf("...: %w", err)`).
- Go 1.22 is the minimum version; do not use newer APIs.
- Portable across Windows, Linux and macOS. No cgo in the core.

## Git rules

- Remote `origin` is https://github.com/prakartii/Slipstream.git, branch `main`.
- Small Conventional Commits (`feat:`, `fix:`, `test:`, `docs:`, `perf:`,
  `refactor:`, `ci:`, `chore:`), one logical change each.
- Never commit a broken build: build, vet and race tests pass first.
- Push after every phase and after milestone commits.
- No co-author trailers and no AI attribution anywhere in commits or files.
- Never commit secrets, model weights, build artifacts or large binaries.
- If a push fails on authentication, stop and report it.

## Honesty rule

Every number in the README or docs comes from a benchmark or test that was run
on the recorded machine (CPU, cores, RAM, Go version, model). Never invent or
estimate metrics. Disappointing results are reported and explained. Pure-Go CPU
kernels are far slower than optimized engines; never imply otherwise.

## Current status / next steps

- [x] Step 0: scaffold, docs, CI
- [x] Phase 1: tensor and tokenizer (tests pass; real-tokenizer ids are compared with llama2.c in Phase 2)
- [x] Phase 2: model forward pass; matches llama2.c tokens on all four checkpoints
- [x] Phase 3: paged KV cache; paged attention is bit-identical to contiguous
- [x] Phase 4: naive server (`serve -mode naive`)
- [x] Phase 5: continuous batching (`serve -mode batch`, the default)
- [x] Phase 6: prefix caching (`-prefix-cache`, on by default)
- [x] Phase 7: FCFS/SPF and chunked prefill (`-policy`, `-prefill-chunk`)
- [x] Phase 8: `/metrics`, slog, `cmd/loadgen`, `cmd/bench`
- [x] Phase 9: benchmark and analysis (docs/BENCHMARKS.md, benchmarks/results/15M.json)
- [x] Phase 10: robustness (fuzzing, disconnect stress, shutdown under load)
- [x] Phase 11: live dashboard at `/dashboard` (verified in a browser)
- [x] Phase 12: polish (README)
- [x] Stretch: int8 quantization (`-int8`; saves memory, slower)
- [ ] Stretch (optional): llama.cpp backend
