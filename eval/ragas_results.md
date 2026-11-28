RAGAS scores. Answers by `llama3.2:3b`, judged by `qwen2.5:7b` (local, via Ollama).

| Questions | n | faithfulness | answer_relevancy | context_precision | context_recall |
|---|---|---|---|---|---|
| All | 66 | 0.85 [0.78-0.91] | 0.53 [0.42-0.64] | 0.75 [0.65-0.84] | 0.93 [0.87-0.98] |
| Curated (hand-written) | 6 | 0.97 | 0.72 | 0.98 | 0.91 |
| Synthetic | 60 | 0.83 [0.76-0.90] | 0.52 [0.39-0.63] | 0.73 [0.63-0.82] | 0.93 [0.87-0.98] |

Brackets: 95% bootstrap interval over the questions (groups of 20 or more).

Source: GitHub Actions run 46083501666 (rag-eval.yml), 2026-11-28.
