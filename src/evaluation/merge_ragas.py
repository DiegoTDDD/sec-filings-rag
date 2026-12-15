"""Merge the RAGAS shard results into one table.

Reports the mean of each metric overall and per question set (curated and
synthetic), plus how many questions got no score for a metric (a judge call that
failed every retry). A missing score is shown, never silently dropped.

Input:  eval/ragas/shard_*.csv, eval/answers.json
Output: eval/ragas_results.csv, eval/ragas_results.md
"""

from __future__ import annotations

import csv
import glob
import json
import logging
import math
import os
import time
from pathlib import Path
from typing import Any

from eval_stats import mean_interval
from evaluate_ragas import METRIC_NAMES

log = logging.getLogger(__name__)

Row = dict[str, str]  # one CSV row

OUT_CSV = Path("eval/ragas_results.csv")
OUT_MD = Path("eval/ragas_results.md")
MIN_FOR_INTERVAL = 20  # the 6 hand-written questions are too few for a meaningful interval


def _number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(number) else number


def summarize(rows: list[Row]) -> dict[str, dict[str, Any]]:
    """Mean and missing count per metric for a list of CSV rows (dicts)."""
    summary: dict[str, dict[str, Any]] = {}
    for metric in METRIC_NAMES:
        values = [_number(r.get(metric)) for r in rows]
        scored = [v for v in values if v is not None]
        summary[metric] = {
            "mean": sum(scored) / len(scored) if scored else None,
            "missing": len(values) - len(scored),
        }
    return summary


def intervals(rows: list[Row]) -> dict[str, tuple[float, float] | None]:
    """95% bootstrap interval of each metric's mean over the scored questions."""
    out: dict[str, tuple[float, float] | None] = {}
    for metric in METRIC_NAMES:
        scored = [v for v in (_number(r.get(metric)) for r in rows) if v is not None]
        out[metric] = mean_interval(scored) if len(scored) >= MIN_FOR_INTERVAL else None
    return out


def source_line() -> str:
    """Which run produced the table, when it runs in GitHub Actions."""
    run = os.environ.get("GITHUB_RUN_ID")
    day = time.strftime("%Y-%m-%d")
    return f"\nSource: GitHub Actions run {run} (rag-eval.yml), {day}.\n" if run else ""


def to_markdown(groups: list[tuple[str, list[Row]]], judge: str, generator: str) -> str:
    """One table row per question group, with unscored counts shown next to each mean, and a
    95% interval for groups large enough to have one."""
    header = "| Questions | n | " + " | ".join(METRIC_NAMES) + " |"
    lines = [
        f"RAGAS scores. Answers by `{generator}`, judged by `{judge}` (local, via Ollama).",
        "",
        header,
        "|" + "---|" * (len(METRIC_NAMES) + 2),
    ]
    for label, rows in groups:
        cells = []
        ci = intervals(rows)
        for metric, stats in summarize(rows).items():
            mean = "n/a" if stats["mean"] is None else f"{stats['mean']:.2f}"
            iv = ci[metric]
            interval = f" [{iv[0]:.2f}-{iv[1]:.2f}]" if iv else ""
            missing = f" ({stats['missing']} unscored)" if stats["missing"] else ""
            cells.append(mean + interval + missing)
        lines.append(f"| {label} | {len(rows)} | " + " | ".join(cells) + " |")
    lines += [
        "",
        f"Brackets: 95% bootstrap interval over the questions (groups of {MIN_FOR_INTERVAL} or "
        "more).",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    files = sorted(glob.glob("eval/ragas/shard_*.csv"))
    rows: list[Row] = []
    for f in files:
        with open(f, newline="", encoding="utf-8") as handle:
            rows.extend(csv.DictReader(handle))
    if not rows:
        raise SystemExit("no shard results found")
    rows.sort(key=lambda r: r["id"])

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    generator = json.loads(Path("eval/answers.json").read_text(encoding="utf-8"))["generator"]
    judge = os.environ.get("JUDGE_MODEL", "qwen2.5:7b")
    groups = [
        ("All", rows),
        ("Curated (hand-written)", [r for r in rows if r["origin"] == "curated"]),
        ("Synthetic", [r for r in rows if r["origin"] == "synthetic"]),
    ]
    table = to_markdown([g for g in groups if g[1]], judge, generator) + source_line()
    OUT_MD.write_text(table, encoding="utf-8")
    log.info("merged %d shards, %d questions\n\n%s", len(files), len(rows), table)


if __name__ == "__main__":
    main()
