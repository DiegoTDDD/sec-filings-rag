# 0007. Intervals on every evaluation number, and runs that publish themselves

**Status:** Accepted. Extends [0006](0006-evaluation-method.md).

## Context
The README compared strategies a few points apart (hybrid + re-rank 0.80 hit@5, BM25 + re-rank
0.90, dense + re-rank 0.70) on 60 questions without saying how much of a gap 60 questions can
resolve. The evaluation workflow also kept per-question results only in an artifact that
expires, and the README tables were copied from it by hand.

## Decision
- **Intervals.** `src/evaluation/eval_stats.py` gives a 95% bootstrap interval for any
  per-question mean (a hit is 1 or 0, a RAGAS score is in [0, 1]) and a paired interval for the
  difference between two strategies on the same questions. Pure Python, seeded.
- **Retrieval.** `retrieval_eval.py` saves every question's rank for every strategy, the hit@5
  interval of each strategy and the pipeline's paired gain over dense + re-rank, BM25 + re-rank
  and hybrid without re-ranking.
- **Answers.** `merge_ragas.py` shows the interval of each metric for groups of 20 questions or
  more; the 6 hand-written questions are too few and get none.
- **Publishing.** A successful full run on `main` commits its tables and per-question files
  (`retrieval_results.json`, `ragas_results.csv`) and rewrites the README tables from them with
  `scripts/readme_eval.py`, so the README always shows a complete run, with its run id.

## Consequences
- RAGAS on the published run, 66 questions: faithfulness 0.82 (0.75 to 0.89), answer relevancy
  0.52 (0.41 to 0.64), context recall 0.93 (0.87 to 0.98). Answer relevancy, the weak point, is
  uncertain by about a tenth either way.
- The published retrieval run (44301667578) kept only totals. The next run (46083501666) recorded
  the ranks and published itself: hit@5 intervals about ±0.1, the pipeline's gain over dense +
  re-rank real (+0.03 to +0.23), its gap to BM25 + re-rank real too (-0.18 to -0.03), and the gap
  to plain hybrid not (-0.07 to +0.15). Its RAGAS: faithfulness 0.85 (0.78 to 0.91), answer
  relevancy 0.53 (0.42 to 0.64), context recall 0.93 (0.87 to 0.98), every score produced.
- A monthly run now changes the README. If it differs, the history is in Git, run by run.
