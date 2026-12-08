RAGAS scores. Answers by `llama3.2:3b`, judged by `qwen2.5:7b` (local, via Ollama).

| Questions | n | faithfulness | answer_relevancy | context_precision | context_recall |
|---|---|---|---|---|---|
| All | 66 | 0.86 [0.79-0.93] | 0.52 [0.41-0.63] | 0.70 [0.60-0.79] | 0.90 [0.83-0.96] |
| Curated (hand-written) | 6 | 0.98 | 0.73 | 0.96 | 0.79 |
| Synthetic | 60 | 0.85 [0.77-0.92] | 0.50 [0.38-0.62] | 0.67 [0.56-0.77] | 0.91 [0.82-0.97] |

Brackets: 95% bootstrap interval over the questions (groups of 20 or more).

Source: GitHub Actions run 48093254283 (rag-eval.yml), 2026-12-08.
