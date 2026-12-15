"""Write the README's evaluation tables from the committed evaluation files.

    python scripts/readme_eval.py

Retrieval: eval/retrieval_results.json. RAGAS: eval/ragas_results.csv (per question), so the
means and 95% bootstrap intervals are recomputed from the scores. Replaces the blocks between
<!-- RETRIEVAL:START --> / <!-- RETRIEVAL:END --> and <!-- RAGAS:START --> / <!-- RAGAS:END -->;
nothing else in the README changes. The RAG evaluation workflow runs it before committing, with
GITHUB_RUN_ID set, so the retrieval block names the run; a local rerun keeps the run already named.
"""

from __future__ import annotations

import csv
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "evaluation"))
from eval_stats import mean_interval  # noqa: E402

LABELS = [
    ("dense", "Dense (nomic-embed-text)"),
    ("bm25", "BM25 keyword"),
    ("hybrid", "Hybrid (dense + BM25, RRF)"),
    ("dense_rerank", "Dense + re-rank (previous pipeline)"),
    ("bm25_rerank", "BM25 + re-rank"),
    ("hybrid_rerank", "**Hybrid + re-rank (current pipeline)**"),
]
METRICS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
GROUPS = [("All", None), ("Hand-written", "curated"), ("Generated", "synthetic")]
MIN_FOR_INTERVAL = 20


def retrieval_table(data: dict) -> str:
    res = data["results"]
    ci = (data.get("uncertainty") or {}).get("hit@5_interval", {})
    lines = [
        "| Strategy | hit@5 | hit@5 95% interval | MRR@5 | recall@20 |",
        "|---|---|---|---|---|",
    ]
    for key, label in LABELS:
        s = res[key]["strict"]
        interval = f"{ci[key][0]:.2f} to {ci[key][1]:.2f}" if key in ci else "next run"
        values = [f"{s['hit@5']:.2f}", f"{s['mrr@5']:.2f}", f"{s['recall@20']:.2f}"]
        if label.startswith("**"):
            values = [f"**{v}**" for v in values]
        lines.append(f"| {label} | {values[0]} | {interval} | {values[1]} | {values[2]} |")
    diffs = (data.get("uncertainty") or {}).get("hybrid_rerank_minus")
    if diffs:
        labels = dict(LABELS)
        lines += [
            "",
            "| Hybrid + re-rank against | hit@5 difference | 95% interval (paired) |",
            "|---|---|---|",
        ]
        for key, d in diffs.items():
            name = labels[key].strip("*")
            lines.append(
                f"| {name} | {d['difference']:+.2f} | {d['low']:+.2f} to {d['high']:+.2f} |"
            )
    return "\n".join(lines)


def _num(v: object) -> float | None:
    try:
        x = float(v)  # type: ignore[arg-type]  # anything float() rejects returns None below
    except (TypeError, ValueError):
        return None
    return None if x != x else x


def ragas_table(rows: list[dict]) -> str:
    lines = [
        "| Questions | n | Faithfulness | Answer relevancy | Context precision "
        "| Context recall |",
        "|---|---|---|---|---|---|",
    ]
    for label, origin in GROUPS:
        group = [r for r in rows if origin is None or r["origin"] == origin]
        cells = []
        for m in METRICS:
            scored = [x for x in (_num(r.get(m)) for r in group) if x is not None]
            cell = f"{sum(scored) / len(scored):.2f}" if scored else "n/a"
            if len(scored) >= MIN_FOR_INTERVAL:
                lo, hi = mean_interval(scored)
                cell += f" ({lo:.2f} to {hi:.2f})"
            if len(scored) < len(group):
                cell += f", {len(group) - len(scored)} unscored"
            cells.append(cell)
        lines.append(f"| {label} | {len(group)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def replace(text: str, name: str, block: str) -> str:
    start, end = f"<!-- {name}:START -->", f"<!-- {name}:END -->"
    if text.count(start) != 1 or text.count(end) != 1:
        raise SystemExit(f"README.md must contain {start} and {end} exactly once")
    head, rest = text.split(start)
    _, tail = rest.split(end)
    return f"{head}{start}\n{block}\n{end}{tail}"


REPO = "https://github.com/DiegoTDDD/sec-filings-rag"
RUN_LINE = re.compile(r"From evaluation run \[(\d+)\]")


def run_line(run_id: str | None) -> str:
    if not run_id:
        return ""
    return f"From evaluation run [{run_id}]({REPO}/actions/runs/{run_id}).\n\n"


def main(root: Path = ROOT, run_id: str | None = None) -> None:
    readme = root / "README.md"
    text = readme.read_text(encoding="utf-8")
    retrieval = json.loads((root / "eval" / "retrieval_results.json").read_text(encoding="utf-8"))
    with (root / "eval" / "ragas_results.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    previous = RUN_LINE.search(text)
    run_id = run_id or os.environ.get("GITHUB_RUN_ID") or (previous.group(1) if previous else None)
    text = replace(text, "RETRIEVAL", run_line(run_id) + retrieval_table(retrieval))
    text = replace(text, "RAGAS", ragas_table(rows))
    readme.write_text(text, encoding="utf-8")
    print(f"README tables: retrieval on {retrieval['questions']} questions, RAGAS on {len(rows)}")


if __name__ == "__main__":
    main()
