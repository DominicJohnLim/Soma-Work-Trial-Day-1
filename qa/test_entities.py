"""Tests for Stage 3 entity resolution, run over the REAL normalized corpus with the
LLM tiebreak MOCKED so everything stays offline (no network, no API key).

Oracles come from known surface strings in the corpus, never from the answer key:
  - Cirrus Automation & Nimbus Robotics  -> SAME entity (explicit rebrand, 03/20/30).
  - Helio Health & Helios Bio            -> DIFFERENT entities (10 says "NOT the same").
  - Priya Nair & Dr. Priya Nair          -> ONE person (Helio founder).
  - Priya Shah (Kestrel) & Priya Nair    -> DIFFERENT people (27 says "NOT the same").
"""

import os

import pytest

from pipeline.entities import resolve_entities
from pipeline.normalize import normalize_corpus

ROOT = os.path.dirname(os.path.dirname(__file__))
CORPUS = os.path.join(ROOT, "data", "corpus")
MANIFEST = os.path.join(CORPUS, "_manifest.jsonl")


def _no_merge(name_a, name_b, context):
    """Mock tiebreak: default to NO-merge on any ambiguity (the under-merge bias)."""
    return False


@pytest.fixture(scope="module")
def graph():
    records = normalize_corpus(CORPUS, MANIFEST)
    assert records, "corpus did not normalize — is data/corpus present?"
    return resolve_entities(records, tiebreak=_no_merge)


# --- oracle 1: string-dissimilar rebrand MERGES ---

def test_cirrus_and_nimbus_are_the_same_entity(graph):
    cirrus = graph.resolve("Cirrus Automation")
    nimbus = graph.resolve("Nimbus Robotics")
    assert cirrus is not None and nimbus is not None
    assert cirrus == nimbus
    # the old name is retained as a former_name, and Cirrus-era records are reachable.
    assert "Cirrus Automation" in graph.aliases_of("Nimbus Robotics")
    assert "01_email_okafor-cirrus-intro" in graph.records_for("Nimbus Robotics")


# --- oracle 2: string-similar decoy does NOT merge ---

def test_helio_health_and_helios_bio_are_different(graph):
    health = graph.resolve("Helio Health")
    bio = graph.resolve("Helios Bio")
    assert health is not None and bio is not None
    assert health != bio


# --- oracle 3: person aliases MERGE into one person ---

def test_priya_nair_aliases_are_one_person(graph):
    plain = graph.resolve("Priya Nair")
    titled = graph.resolve("Dr. Priya Nair")
    assert plain is not None
    assert plain == titled


# --- oracle 4: the two different Priyas do NOT merge ---

def test_priya_shah_and_priya_nair_are_different_people(graph):
    shah = graph.resolve("Priya Shah")
    nair = graph.resolve("Priya Nair")
    assert shah is not None and nair is not None
    assert shah != nair
    # a bare first name is genuinely ambiguous -> left unresolved (under-merge).
    assert graph.resolve("Priya") is None


# --- the default tiebreak is a mockable seam that never hits the network by default ---

def test_default_tiebreak_uses_llm_and_is_mockable(monkeypatch):
    import pipeline.llm as llm

    calls = {"n": 0}

    def fake_structured(messages, schema):
        calls["n"] += 1
        return {"same_entity": False, "reason": "mocked"}

    monkeypatch.setattr(llm, "structured", fake_structured)
    records = normalize_corpus(CORPUS, MANIFEST)
    graph = resolve_entities(records)  # default tiebreak -> our mocked llm.structured
    # deterministic oracles still hold when the tiebreak defaults to no-merge.
    assert graph.resolve("Cirrus Automation") == graph.resolve("Nimbus Robotics")
    assert graph.resolve("Helio Health") != graph.resolve("Helios Bio")
