RAGAS scores. Answers by `llama3.2:3b`, judged by `qwen2.5:7b` (local, via Ollama).

| Questions | n | faithfulness | answer_relevancy | context_precision | context_recall |
|---|---|---|---|---|---|
| All | 66 | 0.82 [0.75-0.89] | 0.52 [0.41-0.64] | 0.73 [0.63-0.82] (1 unscored) | 0.93 [0.87-0.98] |
| Curated (hand-written) | 6 | 0.94 | 0.58 | 0.97 (1 unscored) | 0.87 |
| Synthetic | 60 | 0.81 [0.73-0.89] | 0.52 [0.41-0.64] | 0.71 [0.60-0.81] | 0.93 [0.87-0.99] |

Brackets: 95% bootstrap interval over the questions (groups of 20 or more).

"Unscored" = the judge call failed every retry for that question and metric; it is reported, not dropped.
Source: GitHub Actions run 44301667578 (rag-eval.yml), 2026-11-18, 6 judge shards in parallel.
