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
