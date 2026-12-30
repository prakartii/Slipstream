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
