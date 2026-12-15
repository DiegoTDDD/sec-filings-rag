"""Run the Streamlit app headless and check what a visitor sees for every question."""

import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1] / "dashboard"
DATA = json.loads((ROOT / "demo_data.json").read_text("utf-8"))


@pytest.fixture
def app():
    at = AppTest.from_file(str(ROOT / "demo_app.py"), default_timeout=30)
    at.run()
    assert not at.exception
    return at


def test_the_page_says_it_is_a_static_demo(app):
    assert app.title[0].value == "SEC Filings RAG — Demo"
    assert "static demo" in app.info[0].value


def test_every_question_can_be_picked(app):
    assert len(app.selectbox[0].options) == len(DATA)


@pytest.mark.parametrize("index", range(len(DATA)))
def test_picking_a_question_shows_its_answer_and_every_source(app, index):
    item = DATA[index]
    app.selectbox[0].select_index(index).run()
    assert not app.exception
    assert [h.value for h in app.subheader] == ["Answer", "Sources"]
    assert item["answer"] in [m.value for m in app.markdown]
    sources = [m.value for m in app.markdown if m.value.startswith("**[")]
    assert len(sources) == len(item["sources"])
    for line, source in zip(sources, item["sources"], strict=True):
        assert source["ticker"] in line and source["filing_date"] in line
