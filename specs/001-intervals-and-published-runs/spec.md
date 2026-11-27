# Spec 001: intervals on evaluation numbers; runs that publish themselves

## Problem
Strategies a few points apart were compared on 60 questions with no measure of uncertainty;
per-question results lived only in an expiring artifact, and the README tables were hand-copied.

## Requirements
- R1. 95% bootstrap intervals for per-question means; paired intervals for strategy differences.
- R2. retrieval_eval saves per-question ranks, hit@5 intervals and the pipeline's paired gains.
- R3. merge_ragas shows intervals for groups of 20+ questions.
- R4. A successful full run on main commits its result files and regenerates the README tables.
- R5. The current README RAGAS table gets intervals from the published run's per-question CSV.
