"""Tests for Stage 4 timeline + conflict. Offline: facts are injected via
`extract_facts=`, so no LLM/network is ever touched. The two oracles come straight
from HANDOFF §8 (the Nimbus round-size conflict and the Quorum CEO transition)."""

from pipeline.timeline import (
    Fact,
    _pick_current,
    build_timeline,
)
from pipeline.types import NormalizedRecord


class StubGraph:
    """Minimal stand-in for the sibling-owned EntityGraph: only the three methods
    Stage 4 consumes. `canon` maps a surface name to its canonical form."""

    def __init__(self, canon=None):
        self._canon = canon or {}

    def resolve(self, name):
        return self._canon.get(name)

    def records_for(self, canonical):
        return set()

    def aliases_of(self, canonical):
        return set()


def _facts_from(facts):
    return lambda records, graph: facts


# --- Oracle 1: conflict — Nimbus round size $12M (earlier, tier D) vs $9.5M (later, tier B) ---

def test_nimbus_round_size_conflict_keeps_both_and_picks_closed_figure():
    facts = [
        Fact("Nimbus Robotics", "round_size", "$12M",
             "04_whatsapp_nimbus-seriesa-kickoff", "D", "2024-04-02T14:23"),
        Fact("Nimbus Robotics", "round_size", "$9.5M",
             "06_founderupdate_nimbus-close", "B", "2024-06-01"),
    ]
    graph = StubGraph({"Nimbus Robotics": "Nimbus Robotics"})
    idx = build_timeline([], graph, extract_facts=_facts_from(facts))

    assert len(idx.conflicts) == 1
    c = idx.conflicts[0]
    assert c.subject == "Nimbus Robotics" and c.attribute == "round_size"
    # BOTH options retained — the loser is never dropped.
    assert {o.value for o in c.options} == {"$12M", "$9.5M"}
    # recency-first: the later, closed founder update wins.
    assert c.likely_current_record_id == "06_founderupdate_nimbus-close"


# --- Oracle 2: temporal — Quorum CEO Sam Adeyemi -> Lena Fischer effective 2024-05-20 ---

def test_quorum_ceo_temporal_intervals():
    facts = [
        Fact("Quorum", "ceo", "Sam Adeyemi",
             "12_dealnote_quorum-firstnote", "B", "2024-01-15"),
        Fact("Quorum", "ceo", "Lena Fischer",
             "13_email_quorum-leadership", "A", "2024-05-20"),
    ]
    graph = StubGraph({"Quorum": "Quorum"})
    idx = build_timeline([], graph, extract_facts=_facts_from(facts))

    assert len(idx.temporal) == 1
    t = idx.temporal[0]
    assert t.subject == "Quorum" and t.attribute == "ceo"

    by_value = {iv[0]: iv for iv in t.intervals}
    sam, lena = by_value["Sam Adeyemi"], by_value["Lena Fischer"]
    # Sam's tenure ends where Lena's begins; Lena is current (end_iso is None).
    assert sam[2] == "2024-05-20"        # end_iso
    assert lena[1] == "2024-05-20"       # start_iso
    assert lena[2] is None               # current value


# --- selection logic in isolation: recency first, tier as tiebreak ---

def test_pick_current_recency_beats_a_better_tier():
    earlier_better = Fact("X", "a", "v1", "r_early", "A", "2024-01-01")
    later_worse = Fact("X", "a", "v2", "r_late", "D", "2024-06-01")
    assert _pick_current([earlier_better, later_worse]).record_id == "r_late"


def test_pick_current_tier_breaks_timestamp_tie():
    tier_b = Fact("X", "a", "v", "r_b", "B", "2024-06-01")
    tier_d = Fact("X", "a", "v", "r_d", "D", "2024-06-01")
    assert _pick_current([tier_d, tier_b]).record_id == "r_b"


# --- agreement is not a conflict ---

def test_agreeing_values_produce_no_conflict():
    facts = [
        Fact("Nimbus Robotics", "round_size", "$9.5M", "06_founderupdate_nimbus-close", "B", "2024-06-01"),
        Fact("Nimbus Robotics", "round_size", "9.5M", "20_investmentmemo_nimbus", "A", "2024-07-01"),
    ]
    graph = StubGraph({"Nimbus Robotics": "Nimbus Robotics"})
    idx = build_timeline([], graph, extract_facts=_facts_from(facts))
    assert idx.conflicts == []


# --- record ordering: undated / low-confidence records sort last, stably ---

def test_records_sorted_puts_undated_last():
    r1 = NormalizedRecord("r1", "email", "", "x", "A", timestamp="2024-06-01", ts_confidence="high")
    r2 = NormalizedRecord("r2", "email", "", "x", "A", timestamp="2024-01-01", ts_confidence="high")
    r3 = NormalizedRecord("r3", "voicememo", "", "x", "E", timestamp="", ts_confidence="")
    idx = build_timeline([r1, r2, r3], StubGraph(), extract_facts=_facts_from([]))
    assert [r.record_id for r in idx.records_sorted] == ["r2", "r1", "r3"]


# --- default extractor is offline-safe (no pipeline.llm / no key -> no facts, no raise) ---

def test_default_extract_facts_is_offline_safe():
    idx = build_timeline([], StubGraph())  # default extractor, no injection
    assert idx.conflicts == [] and idx.temporal == []
