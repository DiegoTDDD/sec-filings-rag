Retrieval on 60 synthetic questions, each written from one known chunk.

Questions written from a chunk tend to reuse its words, which favours BM25; compare strategies with each other rather than reading BM25's scores as absolute.

| Strategy | hit@1 | hit@5 | hit@5 95% interval | MRR@5 | recall@20 | hit@5 (adjacent) |
|---|---|---|---|---|---|---|
| Dense (nomic-embed-text) | 0.15 | 0.42 | 0.30 to 0.53 | 0.25 | 0.73 | 0.55 |
| BM25 keyword | 0.45 | 0.93 | 0.87 to 0.98 | 0.64 | 0.97 | 0.93 |
| Hybrid (dense + BM25, RRF) | 0.25 | 0.73 | 0.62 to 0.83 | 0.43 | 0.97 | 0.82 |
| Dense + cross-encoder re-rank (previous pipeline) | 0.35 | 0.65 | 0.53 to 0.77 | 0.47 | 0.73 | 0.68 |
| BM25 + cross-encoder re-rank | 0.42 | 0.88 | 0.80 to 0.95 | 0.58 | 0.97 | 0.92 |
| Hybrid + cross-encoder re-rank (current pipeline) | 0.40 | 0.78 | 0.68 to 0.88 | 0.54 | 0.97 | 0.83 |

Hybrid + re-rank (the pipeline) against the alternatives, hit@5 on the same questions (paired bootstrap, 95%):

| Compared with | Difference | 95% interval |
|---|---|---|
| Dense + cross-encoder re-rank (previous pipeline) | +0.13 | +0.03 to +0.23 |
| BM25 + cross-encoder re-rank | -0.10 | -0.18 to -0.03 |
| Hybrid (dense + BM25, RRF) | +0.05 | -0.05 to +0.15 |

Source: GitHub Actions run 48093254283 (rag-eval.yml), 2026-12-08.
