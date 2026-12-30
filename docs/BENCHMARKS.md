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
