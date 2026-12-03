RAGAS scores. Answers by `llama3.2:3b`, judged by `qwen2.5:7b` (local, via Ollama).

| Questions | n | faithfulness | answer_relevancy | context_precision | context_recall |
|---|---|---|---|---|---|
| All | 66 | 0.83 [0.75-0.89] | 0.54 [0.43-0.65] | 0.72 [0.62-0.81] | 0.94 [0.89-0.98] |
| Curated (hand-written) | 6 | 0.98 | 0.73 | 0.98 | 0.82 |
| Synthetic | 60 | 0.81 [0.73-0.88] | 0.52 [0.39-0.64] | 0.69 [0.58-0.79] | 0.95 [0.89-1.00] |

Brackets: 95% bootstrap interval over the questions (groups of 20 or more).

Source: GitHub Actions run 47062151508 (rag-eval.yml), 2026-12-03.
