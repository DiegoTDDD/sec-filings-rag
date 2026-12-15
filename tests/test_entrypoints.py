"""The pipeline entry points (ingest, chunk, eval-set generation, retrieval eval, RAGAS merge)
with the network, models and vector store replaced: what each one reads and writes."""

import chunk
import csv
import json

import build_eval_set
import ingest
import merge_ragas
import pytest
import retrieval_eval

LONG = "Revenue grew because services expanded. " * 40  # over MIN_SECTION_CHARS


class TenK:
    business = LONG
    management_discussion = "too short"

    @property
    def risk_factors(self):
        raise ValueError("section not found")


class Filing:
    def __init__(self, obj, date="2025-10-31"):
        self.filing_date = date
        self._obj = obj

    def obj(self):
        return self._obj


def test_a_10k_keeps_the_sections_that_parse_and_are_long_enough(tmp_path, monkeypatch):
    monkeypatch.setattr(ingest, "PROCESSED_DIR", tmp_path)
    records = []
    ingest.ingest_10k(records, "AAPL", Filing(TenK()))
    assert [r["section"] for r in records] == ["business"]
    assert (tmp_path / "AAPL_10-K_2025-10-31_business.txt").exists()


def test_a_10q_reads_part_qualified_keys(tmp_path, monkeypatch):
    monkeypatch.setattr(ingest, "PROCESSED_DIR", tmp_path)
    records = []
    ingest.ingest_10q(records, "NVDA", Filing({"Part I, Item 2": LONG}))  # no Item 1A
    assert [(r["form"], r["section"]) for r in records] == [("10-Q", "mda")]


def test_ingest_main_writes_the_metadata_for_every_company(tmp_path, monkeypatch):
    class Filings(list):
        def head(self, n):
            return self[:n]

    class Company:
        def __init__(self, ticker):
            self.ticker = ticker

        def get_filings(self, form):
            if form == "10-K":
                return Filings([Filing(TenK(), "2025-10-31"), Filing(TenK(), "2024-11-01")])
            return Filings([Filing({"Part I, Item 2": LONG})])

    monkeypatch.setattr(ingest, "PROCESSED_DIR", tmp_path)
    monkeypatch.setattr(ingest, "Company", Company)
    monkeypatch.setattr(ingest, "COMPANIES", ["AAPL", "JPM"])
    ingest.main()
    records = json.loads((tmp_path / "metadata.json").read_text())
    assert len(records) == 2 * (2 + 1)  # two 10-K business sections and one 10-Q MD&A each


def test_chunk_main_writes_chunks_with_their_provenance(tmp_path, monkeypatch):
    (tmp_path / "a.txt").write_text("One sentence. Another sentence.")
    meta = [{"filename": "a.txt", "ticker": "AAPL", "form": "10-K", "filing_date": "2025-10-31",
             "section": "mda"}]
    (tmp_path / "metadata.json").write_text(json.dumps(meta))
    monkeypatch.setattr(chunk, "PROCESSED_DIR", tmp_path)
    monkeypatch.setattr(chunk, "CHUNKS_PATH", tmp_path / "chunks.json")
    monkeypatch.setattr(chunk, "ensure_punkt", lambda: None)
    monkeypatch.setattr(chunk.nltk, "sent_tokenize", lambda text: text.split(". "))
    chunk.main()
    chunks = json.loads((tmp_path / "chunks.json").read_text())
    assert chunks[0]["source_file"] == "a.txt" and chunks[0]["chunk_index"] == 0
    assert {c["ticker"] for c in chunks} == {"AAPL"}


def a_chunk(i, ticker="AAPL"):
    return {"text": LONG, "ticker": ticker, "form": "10-K", "filing_date": "2025-10-31",
            "section": "mda", "source_file": f"{ticker}.txt", "chunk_index": i}


class Response:
    def __init__(self, content):
        self.content = content

    def raise_for_status(self):
        pass

    def json(self):
        return {"message": {"content": json.dumps(self.content)}}


def test_ask_model_sends_a_seeded_json_request():
    sent = {}

    class Client:
        def post(self, url, json):
            sent.update(url=url, body=json)
            return Response({"question": "q?", "reference_answer": "a"})

    item = build_eval_set.ask_model(a_chunk(0), Client())
    assert item == {"question": "q?", "reference_answer": "a"}
    assert sent["url"].endswith("/api/chat")
    assert sent["body"]["format"] == "json" and sent["body"]["options"]["temperature"] == 0


def test_eval_set_main_keeps_valid_questions_and_counts_the_rest(tmp_path, monkeypatch):
    good = {"question": "What drove Apple's services revenue growth in fiscal 2025?",
            "reference_answer": "Higher subscriptions and advertising revenue."}
    answers = iter([good, {"question": "bad", "reference_answer": ""}, RuntimeError("timeout")])

    def ask(chunk_, client):
        item = next(answers)
        if isinstance(item, Exception):
            raise item
        return item

    class Client:
        def __init__(self, timeout):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(build_eval_set, "load_chunks", lambda: [a_chunk(i) for i in range(3)])
    monkeypatch.setattr(build_eval_set, "stratified_sample", lambda chunks, n: chunks)
    monkeypatch.setattr(build_eval_set, "ask_model", ask)
    monkeypatch.setattr(build_eval_set.httpx, "Client", Client)
    monkeypatch.setattr(build_eval_set, "OUT_PATH", tmp_path / "eval_set.json")
    build_eval_set.main()
    questions = json.loads((tmp_path / "eval_set.json").read_text())["questions"]
    assert [q["id"] for q in questions] == ["q001"]
    assert questions[0]["source_file"] == "AAPL.txt" and questions[0]["chunk_index"] == 0


def test_retrieval_eval_main_scores_every_strategy(tmp_path, monkeypatch):
    questions = [{"id": f"q{i}", "question": "x?", "source_file": "AAPL.txt", "chunk_index": i}
                 for i in range(4)]
    (tmp_path / "eval_set.json").write_text(json.dumps({"questions": questions}))

    def run(question, bm25):
        top = [a_chunk(0), a_chunk(1)]
        return {key: (top, top + [a_chunk(2)]) for key, _ in retrieval_eval.STRATEGIES}

    monkeypatch.setattr(retrieval_eval, "EVAL_PATH", tmp_path / "eval_set.json")
    monkeypatch.setattr(retrieval_eval, "OUT_JSON", tmp_path / "out.json")
    monkeypatch.setattr(retrieval_eval, "OUT_MD", tmp_path / "out.md")
    monkeypatch.setattr(retrieval_eval, "load_chunks", lambda: [])
    monkeypatch.setattr(retrieval_eval, "BM25Index", lambda chunks: None)
    monkeypatch.setattr(retrieval_eval, "run_strategies", run)
    monkeypatch.setattr(retrieval_eval, "source_line", lambda: "")
    retrieval_eval.main()
    out = json.loads((tmp_path / "out.json").read_text())
    assert out["questions"] == 4
    assert out["ranks"]["hybrid_rerank"] == [1, 2, None, None]
    assert "Hybrid + cross-encoder re-rank" in (tmp_path / "out.md").read_text()


def test_merge_ragas_joins_the_shards_in_question_order(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "eval" / "ragas").mkdir(parents=True)
    (tmp_path / "eval" / "answers.json").write_text(json.dumps({"generator": "llama3.1:8b"}))
    fields = ["id", "origin", "faithfulness", "answer_relevancy", "context_precision",
              "context_recall"]
    for shard, (qid, origin) in enumerate([("q002", "synthetic"), ("c01", "curated")]):
        with open(tmp_path / "eval" / "ragas" / f"shard_{shard}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerow(dict(zip(fields, [qid, origin, "1", "0.9", "1", "0.5"], strict=True)))
    monkeypatch.setattr(merge_ragas, "source_line", lambda: "")
    merge_ragas.main()
    with open(tmp_path / "eval" / "ragas_results.csv") as f:
        assert [r["id"] for r in csv.DictReader(f)] == ["c01", "q002"]
    assert "llama3.1:8b" in (tmp_path / "eval" / "ragas_results.md").read_text()


def test_merge_ragas_stops_without_shards(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="no shard results found"):
        merge_ragas.main()


