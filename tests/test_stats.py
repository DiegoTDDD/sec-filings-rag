"""Bootstrap intervals for per-question scores."""

import pytest
from eval_stats import mean_interval, paired_difference


def test_interval_contains_the_mean_and_shrinks_with_more_questions():
    small = [1.0, 0.0] * 10
    large = [1.0, 0.0] * 200
    lo_s, hi_s = mean_interval(small)
    lo_l, hi_l = mean_interval(large)
    assert lo_s <= 0.5 <= hi_s and lo_l <= 0.5 <= hi_l
    assert hi_l - lo_l < hi_s - lo_s


def test_paired_difference_sees_a_consistent_gain():
    a = [1.0] * 50 + [0.0] * 10
    b = [1.0] * 40 + [0.0] * 20
    d = paired_difference(a, b)
    assert d["difference"] == pytest.approx(10 / 60) and d["low"] > 0


def test_inputs_are_checked():
    with pytest.raises(ValueError):
        mean_interval([])
    with pytest.raises(ValueError):
        paired_difference([1.0], [1.0, 0.0])


def test_retrieval_uncertainty_compares_the_pipeline_on_the_same_questions():
    import retrieval_eval

    ranks = {k: {"strict": [1, 2, None, 3] * 10} for k, _ in retrieval_eval.STRATEGIES}
    ranks["dense_rerank"] = {"strict": [1, None, None, None] * 10}
    unc = retrieval_eval.uncertainty(ranks)
    lo, hi = unc["hit@5_interval"]["hybrid_rerank"]
    assert lo <= 0.75 <= hi
    gain = unc["hybrid_rerank_minus"]["dense_rerank"]
    assert gain["difference"] == pytest.approx(0.5) and gain["low"] > 0
    assert unc["hybrid_rerank_minus"]["hybrid"]["difference"] == 0


def test_readme_tables_are_written_between_their_markers(tmp_path, monkeypatch):
    import csv
    import json
    import shutil
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "scripts"))
    import readme_eval

    (tmp_path / "eval").mkdir()
    for f in ("retrieval_results.json", "ragas_results.csv"):
        shutil.copy(root / "eval" / f, tmp_path / "eval" / f)
    (tmp_path / "README.md").write_text(
        "a\n<!-- RETRIEVAL:START -->\nold\n<!-- RETRIEVAL:END -->\n"
        "b\n<!-- RAGAS:START -->\nold\n<!-- RAGAS:END -->\nc\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("GITHUB_RUN_ID", raising=False)
    readme_eval.main(tmp_path, run_id="123")
    text = (tmp_path / "README.md").read_text(encoding="utf-8")
    assert "old" not in text and text.startswith("a\n") and text.endswith("c\n")
    assert "From evaluation run [123]" in text
    with (root / "eval" / "ragas_results.csv").open(newline="", encoding="utf-8") as f:
        faith = [float(r["faithfulness"]) for r in csv.DictReader(f)]
    assert f"| All | {len(faith)} | {sum(faith) / len(faith):.2f} (" in text
    readme_eval.main(tmp_path)  # a local rerun keeps the run already named
    assert "From evaluation run [123]" in (tmp_path / "README.md").read_text(encoding="utf-8")
    assert json.loads((tmp_path / "eval" / "retrieval_results.json").read_text())["questions"] == 60
