"""Tests that run WITHOUT an API key: they check the parts that are plain code
(search, quote checking, freshness warnings, gap log) using a fake LLM.

    python -m pytest -q
"""

import json
import sys
from datetime import date
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import memory  # noqa: E402
from memory import Assistant, Retriever, load_documents, months_between  # noqa: E402

DOCS = load_documents()
TODAY = date(2026, 12, 3)


@pytest.fixture(autouse=True)
def keep_real_results_clean(tmp_path, monkeypatch):
    """Tests write their gap log to a temporary folder, not to results/."""
    monkeypatch.setattr(memory, "RESULTS_DIR", tmp_path)


def fake_llm(reply):
    """Returns a function that behaves like call_llm but always gives `reply`."""
    return lambda system, user: json.dumps(reply)


def test_all_five_documents_load_with_tags():
    assert [d.doc_id for d in DOCS] == ["DOC-1", "DOC-2", "DOC-3", "DOC-4", "DOC-5"]
    assert DOCS[4].meta["client_industry"] == "pharma"


def test_search_finds_the_right_document_for_each_question():
    r = Retriever(DOCS)
    top = lambda q: [c.doc.doc_id for c in r.search(q, k=6)]
    q1 = [c.text for c in r.search("Which sound vendor did we use for the Jaipur event, and what did it cost?")]
    assert any("negotiated ₹55,000" in t for t in q1) and any("Vendor: SoundWave Pro" in t for t in q1)
    # 'photographer' must still find the 'Photography' row, so the model can see it is in Mumbai
    q4 = [c.text for c in r.search("Who is the best photographer we have worked with in Hyderabad?")]
    assert any("Category: Photography" in t for t in q4)
    assert top("What is our policy on advance payments to new vendors?")[0] == "DOC-1"
    assert top("300-person offsite in Goa in monsoon, what did we learn?")[0] == "DOC-4"
    assert top("Find our past work for a pharma client launch.")[0] == "DOC-5"
    # the catch in question 5 needs BOTH the 2024 rate sheet and the 2025 recap
    q5 = top("What is the current day rate for Stagecraft Lights?")
    assert "DOC-2" in q5 and "DOC-3" in q5


def test_real_quote_is_verified_and_invented_quote_is_not():
    reply = {"status": "answered", "answer": "...", "conflicts": [], "missing": "",
             "claims": [{"doc_id": "DOC-3", "quote": "we negotiated ₹55,000 per day for two days"},
                        {"doc_id": "DOC-3", "quote": "SoundWave Pro charged ₹40,000"}]}
    result = Assistant(today=TODAY).ask("Jaipur sound vendor cost?", llm=fake_llm(reply))
    assert [c["verified"] for c in result["claims"]] == [True, False]
    assert result["status"] == "answered"


def test_question_matching_no_document_never_reaches_the_llm():
    def llm_must_not_be_called(system, user):
        raise AssertionError("LLM was called")
    result = Assistant(today=TODAY).ask("What is the capital of France?", llm=llm_must_not_be_called)
    assert result["status"] == "not_found"


def test_answer_with_no_real_quotes_is_hidden():
    reply = {"status": "answered", "answer": "Spice Route Caterers did the food.", "conflicts": [],
             "missing": "", "claims": [{"doc_id": "DOC-3", "quote": "Catering was by Spice Route"}]}
    result = Assistant(today=TODAY).ask("Who did catering for the Jaipur event?", llm=fake_llm(reply))
    assert result["status"] == "unverified"
    assert "Spice Route" not in result["answer"]


def test_table_row_quote_is_verified():
    reply = {"status": "answered", "answer": "...", "conflicts": [], "missing": "",
             "claims": [{"doc_id": "DOC-2", "quote": "Vendor: Stagecraft Lights | City: Mumbai"}]}
    result = Assistant(today=TODAY).ask("Stagecraft rate?", llm=fake_llm(reply))
    assert result["claims"][0]["verified"]


def test_old_numbers_get_a_freshness_warning():
    assert months_between("2025-03", TODAY) == 21
    reply = {"status": "answered", "answer": "...", "conflicts": [], "missing": "",
             "claims": [{"doc_id": "DOC-3", "quote": "revised their rate to ₹52,000 per day from April 2025"}]}
    result = Assistant(today=TODAY).ask("Stagecraft rate?", llm=fake_llm(reply))
    assert result["freshness"] and "DOC-3" in result["freshness"][0]


def test_unanswered_questions_are_logged(tmp_path):
    reply = {"status": "not_found", "answer": "No Hyderabad photographer in our documents.",
             "claims": [], "conflicts": [], "missing": "Any vendor in Hyderabad"}
    Assistant(today=TODAY).ask("Best photographer in Hyderabad?", llm=fake_llm(reply))
    log = (tmp_path / "knowledge_gaps.csv").read_text(encoding="utf-8")
    assert "Hyderabad" in log and "not_found" in log
