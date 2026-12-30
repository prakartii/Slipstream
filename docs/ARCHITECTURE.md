# Architecture

This document describes the target design. `CLAUDE.md` records which parts are
already built.

## Components and data flow

```
                HTTP  (OpenAI-style /v1/completions, /v1/chat/completions)
                  |                                     ^  SSE tokens
                  v                                     |
        +-------------------+      tokenizer      +-----------+
        |      server       |-------------------->|  detok +  |
        | limits, timeouts  |                     |  stop     |
        +---------+---------+                     +-----^-----+
                  | engine.Engine                       |
        +---------+-----------------------------+       | token events
        |                                       |       |
        v                                       v       |
  +-----------+                     +-------------------+--------+
  | baseline  |                     |  sched (one goroutine)     |
  | one at a  |                     |  waiting -> running        |
  | time      |                     |  admit / preempt / retire  |
  +-----+-----+                     +----+----------+-------+----+
        |                                |          |       |
        |                         blocks |   lookup |       | sampler
        |                                v          v       v
        |                          +---------+  +--------+
        +------------------------->|   kv    |<-| prefix |
        |                          | blocks, |  | hash + |
        |                          | tables  |  | LRU    |
        |                          +----^----+  +--------+
        |                               | K/V through block tables
        v                               |
  +-------------------------------------+---------+
  | engine.Backend:  model.Model  |  engine.Fake  |
  +-------------------+---------------------------+
                      v
                   tensor  (worker pool, batched matmul)
```

One scheduler iteration:

1. Drop cancelled requests and free their blocks.
2. Admit waiting requests while blocks and batch slots allow.
3. Build one batch: one token per decoding sequence, plus a (possibly chunked)
   piece of each prefilling prompt.
4. Reserve KV positions in each sequence's block table.
5. Run one batched forward pass.
6. Sample, stream tokens, and retire finished sequences immediately.

## Decisions

Appended as choices are made.

1. **Two interfaces, not one.** `engine.Engine` is what the server calls
   (submit a request, receive token events). `engine.Backend` is the forward
   pass underneath it, implemented by the real model and by a weightless
   deterministic fake. Faking the forward pass, rather than the whole engine,
   means CI exercises the real scheduler, block manager, prefix cache and server.
2. **Row-major float32 everywhere, pure Go.** No cgo and no assembly in the
   core. Speed is limited by what the Go compiler emits for scalar code.
3. **Standard library only**, including tests.
4. **Lint with staticcheck** rather than golangci-lint: one pinned tool, run the
   same way locally and in CI.
5. **One dot kernel for batched and unbatched matmul.** `MulBatch` loops over
   weight rows on the outside and calls the same four-lane dot product for each
   input, so a batched result is bit-identical to a solo one. Kernels sharing
   weight loads across two or four inputs were measured on the development
   machine and were not faster at hidden-layer sizes, so they were not used.
6. **Dynamic chunking in the worker pool.** The development CPU mixes
   performance and efficiency cores, so static equal splits would wait for the
   slowest core.
7. **One forward-pass shape for prefill and decode.** A batch is a list of
   segments (cache, position, new tokens). Decoding is a one-token segment and
   prefill a many-token one, and both go through the same matmuls, so the naive
   baseline gets batched prefill too and is not handicapped.
8. **Attention sees storage as spans.** The model asks a cache for the
   contiguous run of keys and values starting at a position, so the same
   attention code serves the flat reference cache and the paged one.
9. **Reference check by including `run.c`.** `scripts/reference/dump.c` compiles
   llama2.c unchanged and dumps logits, instead of patching a copy of it.
10. **Block layout is block, layer, position.** A block holds 16 positions
    (configurable) for every layer, so one block id per layer-independent table
    entry is enough and a span inside a block is contiguous.
11. **The block pool is not thread-safe.** Exactly one goroutine (the scheduler,
    or the naive engine) allocates and frees, which avoids locks on the hot path.
12. **`Extend` is all or nothing** and is where copy-on-write happens, so the
    scheduler learns about exhaustion before any computation starts.
13. **Both engines share the end-of-sequence rule.** `Request.Judge` decides
    what each sampled token means (EOS, stop condition, length), so the naive
    engine and the scheduler cannot drift apart. A conformance suite runs
    against both.
14. **Engine sends never block.** A response channel is buffered for
    `max_tokens + 1` events, so a slow client cannot stall the engine.
15. **Stop strings are watched in the engine step.** The server passes a
    `Stop(token)` function, so a sequence is retired in the iteration that
    completes a stop string instead of after a later cancellation.
16. **Chat messages are concatenated.** TinyStories checkpoints are base models
    with no chat format; message contents are joined with newlines and the
    model continues the text.
17. **HTTP defaults follow OpenAI** (temperature 1, top_p 1). A request without
    a seed gets `-seed + request number`, so a run can be reproduced. An
    explicit `max_tokens` beyond the limit is rejected; an omitted one takes
    what fits.
18. **`ignore_eos` and `top_k` are extensions**; the former gives benchmarks
    outputs of a fixed length.
19. **A sequence is its token history plus how much of it is in KV.** Each
    iteration computes `history[stored:]`, so prefill, decode, chunked prefill
    and recomputation after preemption are one operation.
20. **Preemption recomputes.** When the pool runs out, the youngest sequence
    gives up its blocks and returns to the queue in arrival order, keeping its
    tokens and sampler state, so its output is unchanged. Swapping blocks out to
    host memory is pointless on a CPU.
21. **No deadlock, no starvation.** `Submit` rejects a request that could not
    fit in the pool by itself, admission is first come first served, and only
    sequences younger than the one that needs a block are preempted for it, so
    the oldest request always progresses.
22. **Admission keeps headroom** of one block per running sequence, to avoid
    admitting a request only to preempt it on the next iteration.
23. **The prefix cache is a tree of exact blocks,** keyed by parent node and the
    block's token ids rather than by a hash value, so there are no collisions
    to verify. Only full blocks are cached.
24. **Tables adopt cached blocks.** Identical prompts admitted together compute
    duplicate blocks; on insert the table switches to the cached copy. This also
    guarantees that every cached path is referenced by whoever extended it, so
    no block can be both unused and unevictable.
25. **A fully cached prompt recomputes its last token** (its logits are needed),
    appending into a shared block: this is where copy-on-write is used in
    production.
26. **Sharing happens at admission,** after a block has been computed. Requests
    admitted in the same iteration with the same new prefix each compute it.
27. **The KV pool is sized by memory:** 256 MiB by default, capped at twice what
    a full batch of full-length sequences needs.
28. **The policy orders both admission and the prefill budget.** Ordering only
    admission left short prompts stuck behind a long one's chunks.
29. **Shortest-prompt-first ages by count, not by clock:** after 64 passes (of
    admission, or iterations without prefill budget) a request goes first, which
    keeps tests deterministic.
30. **Decoding tokens are not charged to the chunk budget.** The budget bounds
    prompt work per iteration; every decoding sequence always advances.
31. **Metrics are written by hand** (about 150 lines) rather than pulling in a
    client library. Gauges and counters are read from `Engine.Stats` at scrape
    time; only latency histograms live in the server.
32. **One stream event per token,** even when its text is being held back, so a
    client can measure inter-token latency.
33. **Load is generated over HTTP with exact-length token prompts.** The ids are
    random; the cost of a forward pass does not depend on them. Open-loop
    latency is measured from the scheduled arrival time, so a slow server cannot
    hide queueing by slowing the generator.
34. **Each benchmark cell gets a fresh server process** and one unmeasured
    warm-up request, and cells run in a shuffled order each repetition.
35. **Idle workers sleep; they do not spin.** Spinning was measured to be up to
    45% faster for a single request at about seven times the CPU (see
    BENCHMARKS.md). Related matmuls share one parallel loop instead.
36. **The dashboard is one embedded HTML file** with hand-written SVG charts: no
    build step and nothing loaded from elsewhere (its content security policy
    enforces that). The server streams running totals; the page derives rates
    over 2 s and the cache hit rate over 10 s, since lookups happen only at
    admission.
37. **Dashboard streams end when shutdown starts,** or an open browser tab would
    hold the server for the whole grace period.
38. **int8 is symmetric, scaled per row,** for weights and for each input vector
    separately, so a sequence's result does not depend on the rest of its batch.
    Tied embedding and output matrices share one quantized copy. It is off by
    default: it saves memory but is slower here.
