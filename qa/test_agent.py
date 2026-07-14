"""Tests for Stage 6 (agent / draft answer). The LLM is fully mocked: a fake
callable(messages, schema) returns canned structured output, so these run offline
with no network and no API key."""

import types

from pipeline.agent import draft_answer


# --- tiny duck-typed stubs matching the evidence/conflict contracts ---

def _unit(text, unit_id="u1"):
    return types.SimpleNamespace(
        unit_id=unit_id, text=text, char_start=0, char_end=len(text)
    )


def _ev(record_id, text, source_type="whatsapp", tier="D", timestamp="2024-01-01"):
    return types.SimpleNamespace(
        record_id=record_id, unit=_unit(text), source_type=source_type,
        tier=tier, timestamp=timestamp, score=1.0,
    )


def _opt(value, record_id, tier, timestamp):
    return types.SimpleNamespace(
        value=value, record_id=record_id, tier=tier, timestamp=timestamp
    )


# --- 1. unanswerable: mock signals insufficient evidence -> honest refusal ---

def test_unanswerable_returns_no_claims():
    def fake_llm(messages, schema):
        return {"answerable": False, "claims": [],
                "notes": "The evidence does not mention Nimbus's burn rate."}

    ev = [_ev("r1", "Nimbus closed its Series A this spring.")]
    result = draft_answer("What is Nimbus's burn rate?", ev, llm=fake_llm)

    assert result.answerable is False
    assert result.claims == []


# --- 2. conflict: both figures surfaced, each cited, notes name likely-current ---

def test_conflict_surfaces_both_and_names_current():
    def fake_llm(messages, schema):
        return {
            "answerable": True, "notes": "",
            "claims": [
                {"text": "Nimbus was targeting a $12M round.",
                 "citations": [{"record_id": "wa1", "quote": "aiming for $12M"}]},
                {"text": "Nimbus closed a $9.5M round.",
                 "citations": [{"record_id": "fu1",
                                "quote": "closed our $9.5M Series A"}]},
            ],
        }

    conflicts = [types.SimpleNamespace(
        subject="Nimbus", attribute="round size",
        options=[_opt("$12M", "wa1", "D", "2024-04-02"),
                 _opt("$9.5M", "fu1", "B", "2024-06-01")],
        likely_current_record_id="fu1",
        why="later founder update reporting the closed round, corroborated by IC memo",
    )]
    ev = [_ev("wa1", "aiming for $12M"),
          _ev("fu1", "closed our $9.5M Series A", source_type="dealnote", tier="B")]

    result = draft_answer("How much did Nimbus raise?", ev,
                          conflicts=conflicts, llm=fake_llm)

    texts = " ".join(c.text for c in result.claims)
    assert "$12M" in texts and "$9.5M" in texts
    assert all(len(c.citations) >= 1 for c in result.claims)
    assert "$9.5M" in result.notes  # likely-current named


# --- 3. citation invariant: every surfaced claim carries a non-empty quote ---

def test_every_claim_has_a_cited_quote():
    def fake_llm(messages, schema):
        return {
            "answerable": True, "notes": "",
            "claims": [{
                "text": "Helio operates 160 clinics.",
                "citations": [
                    {"record_id": "r1", "quote": "120 clinics"},
                    {"record_id": "r2", "quote": "40 more via MedTrust"},
                ],
            }],
        }

    ev = [_ev("r1", "120 clinics"), _ev("r2", "40 more via MedTrust")]
    result = draft_answer("How many clinics does Helio have?", ev, llm=fake_llm)

    assert result.answerable is True
    assert result.claims
    for c in result.claims:
        assert len(c.citations) >= 1
        assert all(cit.quote for cit in c.citations)
