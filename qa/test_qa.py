"""Offline integration smoke test for the wired pipeline (`pipeline/qa.py`).

Builds the REAL corpus index (normalize -> entities -> timeline -> retrieve run for real,
offline) and mocks only the three LLM seams: the entity tiebreak, the drafter, and the
verifier judge. Proves the stages are wired together and that records reach the verifier.
"""

import pytest

from pipeline import agent, entities, verify
from pipeline.qa import GroundedQA, make_pipeline
from pipeline.types import AnswerResult


@pytest.fixture
def no_tiebreak(monkeypatch):
    # Never spend a real LLM call on the one ambiguous entity pair during construction.
    monkeypatch.setattr(entities, "_llm_tiebreak", lambda *a, **k: False)


def test_answer_wires_stages_and_verifies(no_tiebreak, monkeypatch):
    qa = GroundedQA()                       # builds the real index, fully offline
    assert qa.records                        # normalized corpus loaded
    rec = qa.records[0]
    quote = rec.raw_text[:15]                # a span guaranteed present in this record

    def fake_draft_llm(messages, schema):
        return {"answerable": True, "notes": "",
                "claims": [{"text": "a grounded claim",
                            "citations": [{"record_id": rec.record_id, "quote": quote}]}]}

    monkeypatch.setattr(agent, "_default_llm", fake_draft_llm)
    monkeypatch.setattr(verify, "_default_judge",
                        lambda messages, schema: {"supported": True, "reason": "ok"})

    result = qa.answer("anything")
    assert isinstance(result, AnswerResult)
    assert result.answerable is True
    assert len(result.claims) == 1
    cit = result.claims[0].citations[0]
    # verify_answer resolved the quote to a real char span in the record it was handed
    assert cit.char_start >= 0
    assert rec.raw_text[cit.char_start:cit.char_end] == quote


def test_verifier_toggle_off_is_passthrough(no_tiebreak, monkeypatch):
    off = make_pipeline(verifier=False)
    rec = off.records[0]

    def fake_draft_llm(messages, schema):
        # A fabricated quote that is NOT in the record: the verifier would drop it,
        # but with the verifier OFF it must pass through untouched.
        return {"answerable": True, "notes": "",
                "claims": [{"text": "unchecked",
                            "citations": [{"record_id": rec.record_id,
                                           "quote": "ZZZ-not-in-any-record-ZZZ"}]}]}

    monkeypatch.setattr(agent, "_default_llm", fake_draft_llm)

    res = off.answer("anything")
    assert res.answerable is True
    assert len(res.claims) == 1              # not dropped — verifier is off
