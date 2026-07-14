"""Tests for Stage 2 normalization. Built against authored fixtures under
qa/fixtures/normalize/ (NOT the live corpus, which is being regenerated)."""

import json
import os

import pytest

from pipeline.normalize import (
    TIER_BY_SOURCE,
    normalize_corpus,
    normalize_record,
    tier_for,
)

FIX = os.path.join(os.path.dirname(__file__), "fixtures", "normalize")

# fixture filename -> source_type it should be normalized as
CASES = {
    "email_forward.md": "email",
    "whatsapp_inline.txt": "whatsapp",
    "whatsapp_split.txt": "whatsapp",
    "sms.txt": "sms",
    "slack.txt": "slack",
    "voicememo.txt": "voicememo",
    "calltranscript.txt": "calltranscript",
    "crmnote.txt": "crmnote",
    "dealnote.md": "dealnote",
    "calendarinvite.txt": "calendarinvite",   # no dedicated parser -> generic fallback
    "unknown_source.txt": "totally_new_format",  # unknown -> generic fallback
}


def _norm(fname, source_type=None):
    path = os.path.join(FIX, fname)
    return normalize_record(path, source_type or CASES[fname], os.path.splitext(fname)[0])


# --- core invariants across every fixture ---

@pytest.mark.parametrize("fname,source_type", CASES.items())
def test_raw_text_preserved_byte_for_byte(fname, source_type):
    with open(os.path.join(FIX, fname), "r", encoding="utf-8") as f:
        disk = f.read()
    rec = _norm(fname, source_type)
    assert rec.raw_text == disk


@pytest.mark.parametrize("fname,source_type", CASES.items())
def test_every_unit_is_an_exact_slice(fname, source_type):
    rec = _norm(fname, source_type)
    assert rec.units, f"{fname} produced no units"
    for u in rec.units:
        # THE invariant: text is a verbatim slice of raw_text.
        assert rec.raw_text[u.char_start:u.char_end] == u.text
        assert u.timestamp != "" or u.ts_confidence in ("", "low", "med", "high")


@pytest.mark.parametrize("fname,source_type", CASES.items())
def test_unit_ids_unique(fname, source_type):
    rec = _norm(fname, source_type)
    ids = [u.unit_id for u in rec.units]
    assert len(ids) == len(set(ids))


# --- email: header / body / quote / signature separation ---

def test_email_header_body_quote_signature():
    rec = _norm("email_forward.md")
    kinds = [u.kind for u in rec.units]
    assert "header" in kinds and "body" in kinds
    assert "signature" in kinds and "quote" in kinds

    # header parsing -> record-level metadata
    assert rec.author == "Marcus Reyes"
    assert rec.subject.startswith("Re: Nimbus Series A")
    assert rec.timestamp == "2024-05-15" and rec.ts_confidence == "high"
    assert "Dan" in rec.participants

    sig = next(u for u in rec.units if u.kind == "signature")
    assert sig.text.startswith("Best,")

    # both the forwarded block and the ">"-quoted reply land in quote units.
    quotes = "\n".join(u.text for u in rec.units if u.kind == "quote")
    assert "Forwarded message" in quotes
    assert "> Marcus," in quotes

    # the actual message body is NOT swallowed by the quote region.
    body = " ".join(u.text for u in rec.units if u.kind == "body")
    assert "everything is locked in" in body


# --- whatsapp: per-message units + parsed author/timestamp, both shapes ---

def test_whatsapp_inline_shape():
    rec = _norm("whatsapp_inline.txt")
    msgs = [u for u in rec.units if u.kind == "message"]
    assert len(msgs) == 3
    assert msgs[0].author == "Marcus Reyes"
    # dd/mm assumption: 02/04/2024 -> April 2 (not Feb 4).
    assert msgs[0].timestamp == "2024-04-02T14:23" and msgs[0].ts_confidence == "med"
    # unit text is message CONTENT, no bracket/sender prefix.
    assert msgs[0].text.startswith("Hey Dan!")


def test_whatsapp_split_shape():
    rec = _norm("whatsapp_split.txt")
    msgs = [u for u in rec.units if u.kind == "message"]
    assert len(msgs) == 3
    assert msgs[0].author == "Nadia Osei"
    assert msgs[0].timestamp == "2024-08-30T14:23" and msgs[0].ts_confidence == "med"
    # multi-line message body is kept together.
    assert "close the Series B in September" in msgs[0].text


# --- voicememo: utterances, no timestamps ---

def test_voicememo_has_no_timestamps():
    rec = _norm("voicememo.txt")
    utt = [u for u in rec.units if u.kind == "utterance"]
    assert len(utt) >= 2  # run-on split into sentence-ish pieces
    assert all(u.timestamp == "" for u in rec.units)
    assert all(u.ts_confidence == "low" for u in utt)


# --- calltranscript: turns keep [inaudible] verbatim ---

def test_calltranscript_turns_keep_inaudible():
    rec = _norm("calltranscript.txt")
    turns = [u for u in rec.units if u.kind == "turn"]
    assert len(turns) == 4
    assert turns[0].author == "Marcus Reyes"
    assert any("[inaudible]" in u.text for u in turns)
    assert rec.participants == ["Marcus Reyes", "Dan", "Alex"]
    assert rec.timestamp == "2024-05-28"


# --- slack: one message per post, author captured, no fabricated date ---

def test_slack_messages():
    rec = _norm("slack.txt")
    assert any(u.kind == "header" for u in rec.units)
    msgs = [u for u in rec.units if u.kind == "message"]
    assert len(msgs) == 3
    assert msgs[0].author == "Dan"
    assert all(u.timestamp == "" for u in msgs)  # time-of-day only; no date fabricated
    assert "ARR was $1.2M" in msgs[1].text


# --- crmnote: one field unit per FIELD: value line ---

def test_crmnote_fields():
    rec = _norm("crmnote.txt")
    fields = [u for u in rec.units if u.kind == "field"]
    assert len(fields) == 5
    assert fields[0].text.startswith("COMPANY:")


# --- generic fallback ---

def test_generic_fallback_on_unknown_source_type():
    rec = _norm("unknown_source.txt", "totally_new_format")
    assert rec.reliability_tier == "C"  # unknown -> C
    assert [u.kind for u in rec.units] == ["body", "body"]


def test_calendarinvite_uses_fallback():
    rec = _norm("calendarinvite.txt")
    assert all(u.kind == "body" for u in rec.units)
    assert rec.units  # still normalizes without a dedicated parser


# --- tier mapping ---

def test_tier_for_mapping():
    assert tier_for("email") == "A"
    assert tier_for("investmentmemo") == "A"
    assert tier_for("dealnote") == "B"
    assert tier_for("slack") == "C"
    assert tier_for("whatsapp") == "D"
    assert tier_for("voicememo") == "E"
    assert tier_for("something_unknown") == "C"
    assert set(TIER_BY_SOURCE.values()) <= set("ABCDE")


# --- normalize_corpus: manifest-driven + tolerant of missing files ---

def test_normalize_corpus_reads_manifest_and_tolerates_missing(tmp_path):
    manifest = tmp_path / "_manifest.jsonl"
    lines = [
        {"record_id": "whatsapp_inline", "source_type": "whatsapp",
         "path": os.path.join(FIX, "whatsapp_inline.txt")},
        {"record_id": "sms", "source_type": "sms",
         "path": os.path.join(FIX, "sms.txt")},
        {"record_id": "ghost", "source_type": "email",
         "path": os.path.join(FIX, "does_not_exist.md")},  # missing -> skipped
    ]
    manifest.write_text("\n".join(json.dumps(x) for x in lines), encoding="utf-8")
    recs = normalize_corpus(str(FIX), str(manifest))
    ids = [r.record_id for r in recs]
    assert ids == ["whatsapp_inline", "sms"]  # ghost skipped, not fatal
