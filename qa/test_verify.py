"""Tests for Stage 7 (citation verifier). The entailment judge is fully mocked: a fake
callable(messages, schema) returns a canned {supported, reason}, so these run offline
with no network and no API key. Records are built by hand with real raw_text; span
resolution runs for real against it."""

from pipeline.types import AnswerResult, Citation, Claim, NormalizedRecord, Unit
from pipeline.verify import verify_answer


# --- tiny builders -------------------------------------------------------------

def _record(record_id, raw_text, units=()):
    return NormalizedRecord(
        record_id=record_id, source_type="whatsapp", path=f"{record_id}.txt",
        raw_text=raw_text, reliability_tier="D", units=list(units),
    )


def _answer(claim_text, record_id, quote, notes=""):
    return AnswerResult(
        question="q?", answerable=True, notes=notes,
        claims=[Claim(text=claim_text,
                      citations=[Citation(record_id=record_id, quote=quote)])],
    )


def _judge(supported):
    """A fake judge that always returns the given verdict, and records that it was called."""
    calls = []

    def judge(messages, schema):
        calls.append((messages, schema))
        return {"supported": supported, "reason": "mock"}

    judge.calls = calls
    return judge


# --- 1. fabricated citation: quote not in raw_text -> dropped before any judge call ---

def test_fabricated_citation_dropped_before_judge():
    rec = _record("r1", "Nimbus closed its Series A this spring.")
    ans = _answer("Nimbus raised $50M.", "r1", "raised $50M")  # quote absent from raw_text
    judge = _judge(supported=True)  # would approve — must never be consulted.

    out = verify_answer(ans, [rec], judge=judge)

    assert out.answerable is False and out.claims == []
    assert judge.calls == []  # span-resolution rejected it before the judge.


# --- 2. span present but judge says it does not entail -> claim dropped ---

def test_span_mismatch_rejected_by_judge():
    rec = _record("r1", "Nimbus is hiring three engineers this quarter.")
    ans = _answer("Nimbus raised $9.5M.", "r1", "Nimbus is hiring three engineers")
    judge = _judge(supported=False)

    out = verify_answer(ans, [rec], judge=judge)

    assert out.answerable is False and out.claims == []
    assert len(judge.calls) == 1  # quote resolved, so the judge WAS consulted.


# --- 3. well-supported claim survives with char spans filled ---

def test_well_supported_claim_survives_with_spans():
    raw = "Update: we closed our $9.5M Series A last week."
    unit = Unit(unit_id="u1", kind="body", text=raw, char_start=0, char_end=len(raw))
    rec = _record("r1", raw, units=[unit])
    ans = _answer("Nimbus closed a $9.5M Series A.", "r1", "closed our $9.5M Series A")
    judge = _judge(supported=True)

    out = verify_answer(ans, [rec], judge=judge)

    assert out.answerable is True and len(out.claims) == 1
    cit = out.claims[0].citations[0]
    assert cit.char_start == raw.index("closed our $9.5M Series A")
    assert cit.char_end == cit.char_start + len("closed our $9.5M Series A")
    assert raw[cit.char_start:cit.char_end] == cit.quote
    assert cit.unit_id == "u1"  # span mapped to the unit it sits inside.


# --- 4. all claims drop -> answerable downgraded to False, notes annotated ---

def test_all_drop_downgrades_to_unanswerable():
    rec = _record("r1", "Nimbus is hiring three engineers this quarter.")
    ans = _answer("Nimbus raised $9.5M.", "r1", "Nimbus is hiring three engineers",
                  notes="original note")
    judge = _judge(supported=False)

    out = verify_answer(ans, [rec], judge=judge)

    assert out.answerable is False
    assert out.claims == []
    assert "original note" in out.notes  # prior note preserved
    assert "verifier" in out.notes       # downgrade annotated


# --- 5. enabled=False -> passthrough, same object unchanged, judge never called ---

def test_disabled_is_passthrough():
    rec = _record("r1", "anything")
    ans = _answer("Some uncheckable claim.", "r1", "not present")
    judge = _judge(supported=True)

    out = verify_answer(ans, [rec], enabled=False, judge=judge)

    assert out is ans  # identical object returned untouched
    assert judge.calls == []
