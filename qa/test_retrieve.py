"""Tests for Stage 5 retrieval. Offline: BM25 + a hand-built stub entity graph, run
over the live normalized corpus. No network / no API key.

Two oracles from HANDOFF §8:
  * alias/former-name scoping — a "Nimbus" query surfaces a Cirrus-era record.
  * multi-hop — a "how many clinics" query surfaces BOTH the 120-baseline record and
    the +40-delta record.
"""

import os
import re

import pytest

from pipeline.normalize import normalize_corpus
from pipeline.retrieve import EvidenceChunk, retrieve

CORPUS = os.path.join(os.path.dirname(__file__), "..", "data", "corpus")
MANIFEST = os.path.join(CORPUS, "_manifest.jsonl")


def _norm_key(name):
    """Lowercased, punctuation-stripped, whitespace-collapsed match key."""
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", name.lower()).split())


class StubGraph:
    """Minimal graph exposing resolve/records_for/aliases_of over hardcoded entities.

    Mirrors the known corpus facts: Nimbus Robotics was formerly Cirrus Automation;
    Helio Health has short-form aliases. `aliases_of` includes former names.
    """

    def __init__(self, entities):
        self._ents = entities  # each: {canonical, aliases, former_names, records}

    def _match(self, name):
        key = _norm_key(name)
        for e in self._ents:
            names = [e["canonical"], *e["aliases"], *e["former_names"]]
            if key in {_norm_key(n) for n in names}:
                return e
        return None

    def resolve(self, name):
        e = self._match(name)
        return e["canonical"] if e else None

    def aliases_of(self, canonical):
        e = self._match(canonical)
        return set(e["aliases"]) | set(e["former_names"]) if e else set()

    def records_for(self, canonical):
        e = self._match(canonical)
        return set(e["records"]) if e else set()


@pytest.fixture(scope="module")
def records():
    return normalize_corpus(CORPUS, MANIFEST)


@pytest.fixture
def graph():
    return StubGraph([
        {
            "canonical": "Nimbus Robotics",
            "aliases": ["Nimbus", "Nimbus Robotics, Inc."],
            "former_names": ["Cirrus Automation", "Cirrus"],
            "records": ["01_email_okafor-cirrus-intro", "03_email_nimbus-rebrand"],
        },
        {
            "canonical": "Helio Health",
            "aliases": ["Helio", "HelioHealth"],
            "former_names": [],
            "records": ["09_dealnote_helio-diligence", "11_whatsapp_helio-medtrust"],
        },
    ])


def test_returns_evidence_chunks_with_provenance(records, graph):
    chunks = retrieve("what's the latest on Nimbus?", records, graph, None, k=8)
    assert chunks and len(chunks) <= 8
    for c in chunks:
        assert isinstance(c, EvidenceChunk)
        # every chunk carries full provenance
        assert c.record_id and c.source_type and c.tier
        assert c.unit is not None
        assert isinstance(c.score, float)


def test_nimbus_query_surfaces_cirrus_era_record(records, graph):
    """Alias/former-name scoping: a 'Nimbus' query must reach Cirrus-era records that
    share no keyword with 'Nimbus'."""
    chunks = retrieve("what's the latest on Nimbus?", records, graph, None, k=8)
    ids = {c.record_id for c in chunks}
    assert ids & {"01_email_okafor-cirrus-intro", "03_email_nimbus-rebrand"}


def test_helio_clinics_multi_hop(records, graph):
    """Multi-hop: the total needs the 120 baseline AND the +40 delta, in two records."""
    chunks = retrieve("how many clinics does Helio have?", records, graph, None, k=8)
    ids = {c.record_id for c in chunks}
    assert "09_dealnote_helio-diligence" in ids   # 120 baseline
    assert "11_whatsapp_helio-medtrust" in ids    # +40 via MedTrust


def test_tolerates_none_graph(records):
    """Retrieval still works (BM25 only) when no graph is supplied."""
    chunks = retrieve("Nimbus Series A", records, None, None, k=5)
    assert chunks and len(chunks) <= 5
