"""demo_data.json is what the public app shows: check its shape before a push reaches the host."""

import json
import re
from pathlib import Path

import pytest

DEMO_DATA = Path(__file__).resolve().parents[1] / "dashboard" / "demo_data.json"
DATA = json.loads(DEMO_DATA.read_text("utf-8"))
TICKERS = {"AAPL", "NVDA", "JPM"}
FORMS = {"10-K", "10-Q"}


def test_there_are_questions_for_every_company_and_across_them():
    scopes = {item["ticker"] for item in DATA}
    assert scopes == TICKERS | {None}


@pytest.mark.parametrize("item", DATA, ids=lambda item: item["question"][:40])
def test_each_answer_has_text_and_sources(item):
    assert item["question"].strip().endswith("?")
    assert len(item["answer"].strip()) > 100
    assert 1 <= len(item["sources"]) <= 10


@pytest.mark.parametrize("item", DATA, ids=lambda item: item["question"][:40])
def test_sources_are_filings_of_the_question_scope(item):
    for source in item["sources"]:
        assert source["ticker"] in TICKERS
        assert source["form"] in FORMS
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", source["filing_date"])
        assert re.fullmatch(r"[a-z_]+", source["section"])
        if item["ticker"]:
            assert source["ticker"] == item["ticker"]


@pytest.mark.parametrize("item", DATA, ids=lambda item: item["question"][:40])
def test_citation_markers_point_at_listed_sources(item):
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", item["answer"])}
    assert cited <= set(range(1, len(item["sources"]) + 1))


def test_questions_are_unique():
    labels = [(item["ticker"], item["question"]) for item in DATA]
    assert len(labels) == len(set(labels))
