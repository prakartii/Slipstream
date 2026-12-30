# Benchmarks

Every number here was measured on the machine below. Nothing is estimated.

## Test machine

| | |
|---|---|
| CPU | 13th Gen Intel Core i7-13700H (6 P-cores + 8 E-cores, 20 threads) |
| RAM | 16 GB |
| OS  | Windows 11 |
| Go  | 1.27.5 windows/amd64 |

It is a laptop on the "Balanced" power plan with other software running.
Latency-chain microbenchmarks showed an effective clock well below the nominal
2.4 GHz at times, and repeated runs vary by 20-30%. Treat absolute numbers as
specific to this machine and prefer comparisons made in the same session.

## Single-sequence decoding (phase 2, contiguous KV cache)

Greedy decoding of 100 tokens from a 5-token prompt with
`slipstream generate -ignore-eos`, rate measured after the first token. Three
runs at each of 6, 10, 14 and 20 threads; the table gives the median and range
of all twelve, since thread count made no consistent difference.

| Model       | Median tokens/s | Range |
|-------------|----------------:|------:|
| stories15M  | 96.2 | 81.0 - 111.6 |
| stories110M | 18.0 | 15.7 - 21.3 |

With one thread (single run): 42.3 tokens/s (15M), 6.5 tokens/s (110M). One
earlier 110M run at 14 threads gave 4.2 tokens/s and did not reproduce.

## Agreement with llama2.c

`scripts/reference/run.sh` builds llama2.c's `run.c` (commit `350e04f`, `-O2`,
no `-ffast-math`, no OpenMP; inside WSL on this machine) and compares five
prompts, including Unicode, on each checkpoint.

| Model       | Tokenizer ids | Greedy tokens | Positions | Largest logit difference |
|-------------|---------------|---------------|----------:|-------------------------:|
| stories260K | identical | 240/240 identical | 355 | 4.0e-5 |
| stories15M  | identical | 240/240 identical | 311 | 4.5e-5 |
| stories42M  | identical | 240/240 identical | 311 | 6.6e-5 |
| stories110M | identical | 240/240 identical | 311 | 4.7e-5 |

Logits are not bit-identical because the two sum dot products in a different
order.

## Cost of paged attention (phase 3)

`go test -run '^$' -bench Attention -count 3 ./internal/model`: one attention
layer of the 15M shape for one token at position 256, random weights, shuffled
16-position blocks.

| KV layout  | ns/op, three runs |
|------------|-------------------|
| contiguous | 446520, 461527, 473423 |
| paged      | 461857, 485357, 464111 |

The difference is within run-to-run noise.

## Time to first token with a shared prefix (phase 6)

`go test -run '^$' -bench SharedPrefix -benchtime 20x -count 3 ./internal/sched`,
stories15M. Each request has a 192-token prefix in common with the others and 8
tokens of its own, and generates 16. "Clients" requests are submitted at once,
20 rounds. The values are the median time to first token of each of three runs,
in milliseconds.

| Clients | Prefix cache off      | Prefix cache on     |
|--------:|-----------------------|---------------------|
| 1       | 249.6, 253.7, 273.6   | 28.2, 30.2, 29.8    |
| 8       | 1880, 1899, 1847      | 56.3, 113.0, 131.6  |

With 8 clients and no cache, one iteration prefills about 1,600 tokens and every
request waits for all of it. With the cache, each computes 8 to 16 tokens. The
cached 8-client figure varies by more than 2x between runs: a request's first
token waits for whatever iteration is in flight, so it depends on how the eight
arrivals split across iterations.

This is the favourable case by construction (96% of each prompt is shared).

## Scheduling under mixed prompt lengths (phase 7)

`scripts/bench_scheduling.sh 3`, stories15M, raw output in
[benchmarks/results/scheduling-go-bench.txt](../benchmarks/results/scheduling-go-bench.txt).
100 requests arrive as a seeded Poisson process at 4 per second: 80 with
16-token prompts, 20 with 200-token prompts, 32 output tokens each. Prefix cache
off. Each configuration ran in its own process, in a different shuffled order in
each of three repetitions. The scheduler is driven in-process (no HTTP).

Median of three runs, range in parentheses, milliseconds. "p99" of 80 or 20
requests is in effect the worst one, so it is a noisy statistic.

| Slots | Policy | Prefill chunk | Short TTFT p50 | Short TTFT p99 | Long TTFT p99 | Inter-token p50 | Inter-token p99 |
|------:|--------|--------------:|---------------:|---------------:|--------------:|----------------:|----------------:|
| 32 | FCFS | none | 60 (59-61)    | 364 (347-391)    | 363 (338-366)    | 23 (19-24) | 282 (264-310) |
| 32 | FCFS | 64   | 66 (66-69)    | 456 (419-536)    | 562 (561-570)    | 23 (22-23) | 137 (137-140) |
| 32 | FCFS | 16   | 123 (68-129)  | 928 (724-1122)   | 1156 (1070-1227) | 26 (23-31) | 69 (62-70)    |
| 32 | SPF  | none | 54 (54-63)    | 342 (340-386)    | 373 (352-414)    | 20 (20-23) | 280 (268-283) |
| 32 | SPF  | 64   | 64 (64-65)    | 220 (213-271)    | 539 (507-690)    | 24 (23-24) | 127 (126-162) |
| 32 | SPF  | 16   | 64 (59-64)    | 187 (175-197)    | 1637 (1633-1919) | 32 (31-38) | 74 (74-79)    |
| 4  | FCFS | none | 155 (122-164) | 1539 (1478-1770) | 1761 (1154-1816) | 19 (19-19) | 250 (249-261) |
| 4  | FCFS | 64   | 178 (138-233) | 1587 (961-2167)  | 1914 (1284-2494) | 19 (17-19) | 108 (105-115) |
| 4  | FCFS | 16   | 376 (336-408) | 2476 (1936-2667) | 2769 (2236-2954) | 20 (18-20) | 52 (48-54)    |
| 4  | SPF  | none | 80 (69-104)   | 1093 (794-1167)  | 2448 (1901-2548) | 19 (17-19) | 250 (244-252) |
| 4  | SPF  | 64   | 122 (53-122)  | 1213 (600-1256)  | 2626 (1240-2998) | 19 (16-19) | 108 (95-115)  |
| 4  | SPF  | 16   | 63 (62-104)   | 1251 (1042-1287) | 3085 (2820-3388) | 19 (18-20) | 52 (50-56)    |

Output throughput was 99-102 tokens/s everywhere: it is set by the arrival rate,
not by the scheduler.

What this shows:

- **Chunked prefill buys smooth decoding.** Without it, an iteration containing
  a 200-token prompt stalls every decoding sequence (inter-token p99 about
  280 ms). Chunk 64 halves that and chunk 16 cuts it about fourfold.
- **It is paid for in time to first token.** A prompt split over many iterations
  finishes later: long-prompt p99 goes from 363 to 1156 ms with FCFS at chunk 16.
- **Under FCFS, small chunks also hurt short prompts,** because the budget goes
  to the oldest prompt first, so a short one queued behind a long one waits for
  all of its chunks. This was visible in the first measurement and led to the
  policy also ordering the prefill budget.
- **Shortest-prompt-first with chunking is the best for short requests** (p99
  187 ms at chunk 16, against 364 ms for plain FCFS), and the worst for long
  ones (1637 ms). It moves waiting from short requests to long ones.
- **Admission order only matters when something queues.** With 32 slots and no
  chunking, FCFS and SPF are the same within noise. With 4 slots, SPF roughly
  halves short-prompt p50 and raises long-prompt p99.

The defaults stay FCFS without chunking: the right setting depends on whether
first-token or inter-token latency matters more.

## Profiling and optimisation (phase 9)

Profiles were taken with `go test -cpuprofile` on `BenchmarkForward` (one decode
step of the whole model at the shape of stories15M, random weights, sequences 64
tokens long) and `BenchmarkPrefill` (one 192-token prompt). Each before/after
pair below comes from two builds run alternately, three rounds.

### Where the time goes

`tensor.Dot` was 83% of CPU time in the decode profile and 78% in the prefill
profile. That is the arithmetic itself, so the first attempt was a faster
kernel. None was found. Single thread, 288-wide inputs, billions of
multiply-adds per second:

| Kernel | GMAC/s |
|---|---|
| dot product, 4 accumulators (kept) | 0.86 - 0.93 |
| dot product, 8 accumulators | 0.78 - 0.84 |
| dot product, 6 accumulators | 0.73 - 0.79 |
| block of 2 rows x 2 inputs | 0.55 - 0.58 |
| block of 4 rows x 1 input | 0.48 - 0.50 |

Building with `GOAMD64=v3` did not help either. Without SIMD instructions, which
pure Go can only reach through assembly, this is the ceiling here.

### The real bottleneck: synchronisation

With one request, going from 6 threads to 20 gained nothing (1 thread: 47
tokens/s; 6: 93; 14: 92; 20: 90). The matmuls are small, so each parallel loop
spends much of its time waking goroutines and waiting for the last one.

**Fix: fewer synchronisation points.** The Q, K and V projections now run in one
parallel loop instead of three, and the two feed-forward projections in one
instead of two (`tensor.MulBatches`). Decoded tokens/s:

| Batch | Before (three runs) | After (three runs) |
|------:|---------------------|--------------------|
| 1  | 113.1, 112.4, 105.6 | 117.6, 115.5, 116.8 |
| 8  | 280.6, 279.0, 279.3 | 312.0, 289.5, 297.6 |
| 32 | 366.8, 365.8, 360.1 | 371.1, 382.8, 374.9 |

A modest gain, about 3-10%, at no extra CPU.

**A larger gain that was rejected.** Letting idle workers spin briefly before
sleeping raised single-request decoding from 111-120 to 169-174 tokens/s (+45%),
batch 8 from about 292 to 333-345 and batch 32 from 362-374 to 385-398. But CPU
use of the process went from about 2.6 cores to about 18, mostly inside the Go
scheduler (`runtime.lock2`, `osyield`). Burning seven times the CPU is a bad
trade for a server, and it would distort any benchmark that shares the machine
with a load generator, so it was not shipped. Milder variants either gave no
gain or still doubled CPU use.

### Attention value accumulation

`tensor.AddScaled`, the inner loop that sums values weighted by attention, was
unrolled four times. Prefill went from 909, 907, 924 to 943, 975, 939 tokens/s
(about 4%). The change in the one-token attention benchmark was within noise.

### Hot-path benchmarks

Raw output of the current code is in
[benchmarks/results/go-bench-hot-paths.txt](../benchmarks/results/go-bench-hot-paths.txt):

```sh
go test -run '^$' -bench 'MulBatch|ExtendReset|Attention|Forward|Prefill' \
  -benchmem -count 3 ./internal/tensor ./internal/kv ./internal/model
```

- **Matmul** (32000 x 288, the output layer): 3.5 GMAC/s for one input, 6.4 for
  a batch of 8, 6.8 for 32. This is why batching pays: the weights are read from
  memory once per batch.
- **Attention**: contiguous and paged remain within noise of each other.
- **Allocator**: growing a sequence to 32 blocks and releasing them takes about
  1.4 µs, against about 9 ms for a decode step.

The speeds in the phase 2 and phase 3 sections above were measured before these
changes.

## Server benchmark: naive vs batching vs prefix cache vs chunked prefill (phase 9)

```sh
go run ./cmd/bench run -out benchmarks/results/15M.json
go run ./cmd/bench report -in benchmarks/results/15M.json
```

Four server configurations, each adding one feature: `naive` (one request at a
time), `batch` (continuous batching), `batch+prefix` (plus the prefix cache) and
`batch+prefix+chunk` (plus prefill in chunks of 64 tokens). Each cell is a fresh
server process, one warm-up request, then 64 requests in a closed loop over HTTP
with 1, 8 or 32 clients. The whole matrix ran five times in shuffled order (120
cells, about an hour), on AC power. The load generator runs on the same machine
as the server.

Raw results: [15M.json](../benchmarks/results/15M.json) and
[15M.records.jsonl.gz](../benchmarks/results/15M.records.jsonl.gz) (every
request). "Longest gap" is the largest time between two tokens of one request,
the median over repetitions of each cell's maximum.

Model stories15M.bin (SHA-256 `cd590644d963...`), 13th Gen Intel(R) Core(TM) i7-13700H, windows/amd64, 20 logical CPUs, 15.7 GB, go1.27.5, commit c96a361, 2026-12-31 02:05.
64 requests per cell, 5 repetitions. Values are the median over repetitions with the range in
parentheses; latencies in milliseconds.

### Shared prompts

144 prompt tokens, the first 128 common to all requests with one of 4 prefixes; 48 generated tokens.

| Clients | Configuration | Output tok/s | TTFT p50 | TTFT p99 | Inter-token p99 | Longest gap | E2E p50 | E2E p99 |
|--------:|---------------|---|---|---|---|---|---|---|
| 1 | naive | 79 (70-102) | 179 (171-184) | 222 (220-231) | 15 (8-17) | 21 (18-29) | 604 (467-691) | 742 (545-788) |
| 1 | batch | 78 (76-90) | 176 (174-189) | 226 (205-493) | 15 (15-17) | 26 (19-78) | 613 (493-632) | 760 (709-1201) |
| 1 | batch+prefix | 99 (86-138) | 38 (28-45) | 182 (78-409) | 15 (10-16) | 21 (19-29) | 481 (324-582) | 654 (598-854) |
| 1 | batch+prefix+chunk | 101 (84-136) | 38 (29-44) | 221 (200-251) | 15 (10-17) | 23 (18-32) | 470 (332-581) | 713 (626-756) |
| 8 | naive | 81 (79-88) | 4217 (3586-4422) | 4784 (4602-5779) | 14 (14-16) | 19 (17-28) | 4644 (3883-4877) | 5273 (5014-6134) |
| 8 | batch | 137 (126-140) | 1259 (1201-1620) | 1351 (1232-1915) | 47 (41-61) | 1158 (1067-1729) | 2790 (2730-2988) | 2913 (2847-3342) |
| 8 | batch+prefix | 222 (207-225) | 177 (165-185) | 1182 (1125-1980) | 42 (37-47) | 1017 (964-1750) | 1589 (1420-1746) | 2702 (2609-3616) |
| 8 | batch+prefix+chunk | 214 (208-238) | 81 (68-83) | 1673 (1537-1905) | 105 (91-116) | 118 (109-153) | 1644 (1414-1719) | 3248 (3129-3399) |
| 32 | naive | 91 (79-100) | 14550 (13984-17917) | 19014 (15317-20779) | 14 (10-17) | 29 (19-46) | 14913 (14119-18305) | 19406 (15584-21231) |
| 32 | batch | 148 (107-155) | 4890 (4861-7657) | 5700 (5316-7872) | 268 (255-353) | 5519 (5103-7862) | 9851 (9642-14235) | 11086 (10371-14675) |
| 32 | batch+prefix | 207 (147-218) | 678 (654-757) | 4568 (4240-6960) | 132 (115-281) | 4294 (4049-6717) | 5473 (5278-6721) | 9541 (8792-14133) |
| 32 | batch+prefix+chunk | 204 (188-207) | 1036 (1019-1234) | 7742 (7488-8219) | 171 (157-244) | 180 (162-260) | 6438 (6212-7221) | 12856 (12602-14253) |

### Unique prompts

144 prompt tokens; 48 generated tokens.

| Clients | Configuration | Output tok/s | TTFT p50 | TTFT p99 | Inter-token p99 | Longest gap | E2E p50 | E2E p99 |
|--------:|---------------|---|---|---|---|---|---|---|
| 1 | naive | 77 (74-107) | 177 (151-190) | 302 (206-485) | 15 (9-21) | 38 (21-120) | 604 (435-660) | 743 (689-1008) |
| 1 | batch | 86 (69-179) | 171 (44-186) | 228 (221-309) | 14 (9-16) | 33 (18-64) | 552 (177-692) | 714 (659-761) |
| 1 | batch+prefix | 80 (68-100) | 176 (169-189) | 231 (219-292) | 16 (9-19) | 31 (28-43) | 575 (469-710) | 813 (617-863) |
| 1 | batch+prefix+chunk | 76 (65-98) | 203 (171-211) | 251 (238-643) | 15 (11-16) | 25 (20-134) | 634 (468-743) | 789 (744-1195) |
| 8 | naive | 83 (79-109) | 4100 (3206-4433) | 4769 (3430-4955) | 14 (8-15) | 19 (17-32) | 4506 (3493-4857) | 5192 (3717-5458) |
| 8 | batch | 138 (111-143) | 1244 (1225-1801) | 1335 (1270-2279) | 70 (40-111) | 1162 (1105-2076) | 2781 (2682-3235) | 3289 (2811-4239) |
| 8 | batch+prefix | 137 (110-142) | 1239 (1218-1887) | 1413 (1312-1969) | 44 (40-102) | 1230 (1132-1767) | 2746 (2699-3367) | 3054 (2838-4361) |
| 8 | batch+prefix+chunk | 130 (125-133) | 398 (353-411) | 1653 (1582-2009) | 131 (109-220) | 189 (119-401) | 2897 (2667-2931) | 4106 (3986-5040) |
| 32 | naive | 80 (67-96) | 18665 (15103-20983) | 19238 (15992-23790) | 14 (13-24) | 29 (16-60) | 19083 (15408-21497) | 19591 (16286-24300) |
| 32 | batch | 147 (117-153) | 4985 (4959-5270) | 5441 (5314-8279) | 259 (255-271) | 5244 (5141-8092) | 10038 (9909-11907) | 10760 (10219-14330) |
| 32 | batch+prefix | 147 (146-153) | 5098 (4824-5428) | 5485 (5332-5705) | 272 (240-310) | 5226 (5155-5507) | 10283 (9651-10425) | 10590 (10365-10861) |
| 32 | batch+prefix+chunk | 150 (143-166) | 3448 (3324-3491) | 8533 (7489-9314) | 165 (153-188) | 171 (160-231) | 9462 (8221-9610) | 15125 (13127-15880) |

### Reading the results

**How steady the numbers are.** Repetitions 2 to 4 agree closely for nearly
every cell. The first cells of repetition 1 ran about 15% slow, and repetition 5
was disturbed, with cells from 0.71 to 1.39 times their median. That is where
the wide ranges come from; the medians are not much affected.

One cell is a clear outlier: `batch`, unique prompts, 1 client, repetition 2 ran
at 179 tokens/s against 69-104 in the other four, with a median inter-token time
of 3.0 ms against 6-11 ms. All its requests succeeded with full outputs. The
likely cause is that single-request speed depends on how quickly sleeping
threads are woken (see the spinning experiment above), which varies with the
processor's power state, but this was not verified.

**Batching raises throughput 1.6-1.8x, not more.** With unique prompts it goes
from 83 to 138 tokens/s at 8 clients and from 80 to 147 at 32. The gain comes
from reading the weights once per batch, and it matches the matmul benchmark:
the output layer does 3.5 GMAC/s for one input and 6.4 for eight, 1.8x. It is
capped by memory and arithmetic on this CPU, so 32 clients give no more
throughput than 8 while waiting about four times as long for a first token.
Each request here is 144 prompt tokens and 48 generated, so most of the work is
prefill.

**Most of the naive server's latency is queueing.** At 32 clients the median
time to first token is 14.5-18.7 s naive against about 4.9 s batched. The naive
server has the best inter-token latency in the table (14 ms) for the same
reason: while it decodes one request it does nothing else.

**The prefix cache pays off only for shared prefixes, and costs nothing
measurable otherwise.** With shared prompts, median time to first token falls
from 176 to 38 ms at 1 client, 1259 to 177 ms at 8 and 4890 to 678 ms at 32, and
throughput at 8 clients rises from 137 to 222 tokens/s (2.7x naive). With unique
prompts, `batch` and `batch+prefix` are the same within noise.

The tail stays high (p99 1.2 s at 8 clients, 4.6 s at 32) because the cache is
cold for the first wave: requests admitted together with the same new prefix
each compute it ([decision 26](ARCHITECTURE.md)). With 32 clients that wave is
half of the 64 requests, so only about 54% of prompt tokens come from the cache,
against 79% at 8 clients. A longer run would show a higher hit rate than this.

**Without chunking, decoding stalls for seconds.** A wave of new requests is
prefilled in one pass, and every sequence that is decoding waits for it: the
longest gap is about 1.2 s at 8 clients and 4-5 s at 32. Chunked prefill cuts it
to 0.12-0.19 s.

**p99 inter-token latency hides this, and can get worse with chunking.** At 8
clients with unique prompts, chunking raises p99 from 44 to 131 ms while cutting
the longest gap from 1230 to 189 ms. Without chunking the stalls are so rare
(about 0.3% of gaps exceed 100 ms) that the 99th percentile does not see them.
With chunking the same work is spread over many iterations, so about 11% of gaps
exceed 100 ms. Many short pauses replace a few long ones. Which is better
depends on the application.

**Chunking trades first-token latency in both directions.** With unique prompts
the median improves (1239 to 398 ms at 8 clients, 5098 to 3448 ms at 32),
because early requests in a wave no longer wait for the whole wave. The last
ones pay: p99 time to first token rises from 5.5 to 8.5 s at 32 clients and p99
end-to-end from 10.6 to 15.1 s. With shared prompts at 32 clients even the
median gets worse (678 to 1036 ms). At 1 client with unique prompts it adds
about 27 ms to the first token, since a 144-token prompt takes three passes
instead of one.

### Summary

On this machine and workload, continuous batching is worth 1.6-1.8x throughput
and the prefix cache a further 1.4-1.6x when prompts share most of their text.
Chunked prefill adds no throughput; it is a latency trade-off, and it stays off
by default. All of these are small-model, CPU, pure-Go figures: optimised
engines are far faster in absolute terms.

## int8 quantization (stretch)

`-int8` keeps every weight matrix as 8-bit integers with one scale per row, and
quantizes each input vector as it arrives. Normalisation weights and the KV cache
stay in float32.

**Result: a quarter of the weight memory with no measurable loss of quality, but
slower.** In pure Go it is not a speed optimisation.

### Accuracy and memory

`SLIPSTREAM_ALL_MODELS=1 go test -run Int8Accuracy -v ./internal/model`. Both
forms read the same 126-token text, written for this test, and predict each next
token.

| Model | Same top token as float32 | Mean KL | Perplexity float32 / int8 | Weights float32 / int8 |
|---|---|---|---|---|
| stories15M  | 94.4% | 0.0065 nats | 13.06 / 12.88 | 60.8 / 15.4 MB |
| stories42M  | 95.2% | 0.0070 nats | 13.01 / 12.98 | 166.8 / 42.0 MB |
| stories110M | 95.2% | 0.0028 nats | 11.65 / 11.62 | 438.1 / 110.1 MB |

int8 perplexity comes out slightly lower, which on 126 tokens is noise, not an
improvement. The test text is short, so this would not detect small differences.
Greedy continuations do diverge from float32 sooner or later.

### Speed

Raw benchmark output:
[go-bench-int8.txt](../benchmarks/results/go-bench-int8.txt). Medians of three.

`BenchmarkForward`, decoded tokens/s, 15M shape:

| Batch | float32 | int8 |
|------:|--------:|-----:|
| 1  | 170 | 135 |
| 8  | 271 | 255 |
| 32 | 318 | 180 |

`slipstream generate -n 100 -ignore-eos [-int8]`, alternating runs:

| Model | float32 tokens/s | int8 tokens/s |
|---|---:|---:|
| stories15M  | 116 | 89 |
| stories110M | 24 | 17 |

The kernels on their own, one thread, billions of multiply-adds per second:

| | weights in cache | weights in memory |
|---|---|---|
| float32 | 0.88 | 0.96 |
| int8 | 0.74 | 0.74 |

The compiled int8 loop needs two sign-extending loads, a multiply and an add for
every element, one at a time, where float32 needs fewer instructions. Smaller
data does not help when arithmetic instructions, not memory, are the limit. int8
pays off with SIMD instructions that multiply many bytes at once, which pure Go
cannot issue without assembly. The wider gap at batch 32 was not investigated
further.
