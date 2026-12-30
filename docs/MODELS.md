# Models

Weights are downloaded by `scripts/fetch_model.sh` or `scripts/fetch_model.ps1`
into `models/`, which is git-ignored. Nothing here is redistributed by this
repository. No account or token is required.

## Checkpoints

Source: [karpathy/tinyllamas](https://huggingface.co/karpathy/tinyllamas),
revision `0bd21da7698eaf29a0d7de3992de8a46ef624add`. These are small Llama 2
architecture models trained on TinyStories, for use with
[llama2.c](https://github.com/karpathy/llama2.c).

License: **MIT**, as declared on the model card (checked 2026-12-31). The
training data, [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories),
is declared CDLA-Sharing-1.0.

| File              |        Bytes | SHA-256 |
|-------------------|-------------:|---------|
| `stories260K.bin` |    1,056,540 | `b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696` |
| `stories15M.bin`  |   60,816,028 | `cd590644d963867a2b6e5a1107f51fad663c41d79c149fbecbbb1f95fa81f49a` |
| `stories42M.bin`  |  167,020,572 | `9f65a1000e17d0bc167dd6332e0ce5119a0222a3d920cead5bce413bfab2ee7b` |
| `stories110M.bin` |  438,381,596 | `515267168726a1ed1317a64a408492e6af3b67c1f71c5bd98c01d9d721803a24` |

## Tokenizers

| File            |   Bytes | Source | SHA-256 |
|-----------------|--------:|--------|---------|
| `tok512.bin`    |   6,227 | tinyllamas `stories260K/`, same revision | `037cb335abb25d1fa9e8ecae30ed2a3a8ace9302862ebcdc05d51a6bbb10c312` |
| `tokenizer.bin` | 433,869 | karpathy/llama2.c, commit `350e04fe35433e6d2941dce5a1f53308f87058eb` | `50a52ef822ee9e83de5ce9d0be0a025a773d019437f58b5ff9dcafb063ece361` |

`tok512.bin` is covered by the tinyllamas MIT declaration.

`tokenizer.bin` is distributed in the MIT-licensed llama2.c repository, but it
is a conversion of Meta's Llama 2 tokenizer, which Meta released under the
[Llama 2 Community License](https://ai.meta.com/llama/license/). If you plan to
use it beyond local experiments, read that license and do not rely on the MIT
notice of the repository that hosts the conversion.
