"""Stage 4 — Timeline + Conflict: order records in time, then reconcile the facts
they assert about the same entity.

Two jobs, both honest by construction:
  * CONFLICT — the same (subject, attribute) carries different values across records
    (e.g. Nimbus round size: $12M target vs $9.5M closed). We surface EVERY option and
    label a `likely_current` one (recency first, reliability tier as tiebreak). The
    label is a heuristic, never a deletion — the loser is always retained.
  * TEMPORAL — an attribute that legitimately CHANGES over time (a company's CEO/role).
    We chain the values into ordered intervals; the current value has `end_iso = None`.

Fact extraction is the light, injectable input; the reconciliation LOGIC below is the
deterministic, unit-tested part. Pass `extract_facts=` to feed known facts (tests do
this); the default extractor lazily uses the shared LLM client and degrades to no facts
if it is unavailable, so import and offline tests never touch the network.
"""

import os
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

from .types import ConflictFinding, ConflictOption, TemporalState, TimelineIndex

# Fact extraction is one LLM call per record; run them concurrently (I/O-bound). Tune /
# disable (=1) with EXTRACT_CONCURRENCY if the provider rate-limits.
_EXTRACT_WORKERS = max(1, int(os.environ.get("EXTRACT_CONCURRENCY", "8")))


class Fact(NamedTuple):
    """One comparable claim pulled from a record: (subject, attribute, value,
    record_id, tier, timestamp). A tuple so callers may pass plain tuples too."""
    subject: str
    attribute: str
    value: str
    record_id: str
    tier: str
    timestamp: str


# Attributes that CHANGE over time (a role transition) rather than conflict. These
# become TemporalState intervals; every other attribute with divergent values becomes
# a ConflictFinding. Deliberately narrow — the brief's temporal case is CEO/role.
_TEMPORAL_ATTRIBUTES = {"ceo", "cto", "role", "title"}


def _tier_rank(tier: str) -> int:
    """Reliability rank for tie-breaking: A(best)=4 .. E(worst)=0; unknown = -1."""
    return "EDCBA".find((tier or "").upper())


def _pick_current(facts) -> Fact:
    """Choose the likely-current fact: recency FIRST (latest DATE wins), reliability tier
    only breaks ties among equal dates. Comparison is on the normalized date part (first
    10 chars) so a same-day datetime like '...T09:00' does not spuriously beat a date-only
    value of the same day and defeat the tier tiebreak. Undated ('') sorts earliest, so it
    never wins on recency alone."""
    return max(facts, key=lambda f: ((f.timestamp or "")[:10], _tier_rank(f.tier)))


def _norm_value(v: str) -> str:
    """Loose value key so "$9.5M" and "9.5M" count as agreement, not a conflict."""
    return "".join(v.split()).lower().replace("$", "").replace(",", "")


def _sort_key(rec):
    """Time order; records with empty or low-confidence timestamps sort last, and
    (via a stable sort) keep their original relative order."""
    good = bool(rec.timestamp) and rec.ts_confidence != "low"
    return (0, rec.timestamp) if good else (1, "")


def _build_conflict(subject, attribute, facts) -> ConflictFinding:
    options = [ConflictOption(f.value, f.record_id, f.tier, f.timestamp) for f in facts]
    winner = _pick_current(facts)
    why = (f"sources disagree on {attribute}; likely-current is {winner.value!r} "
           f"({winner.record_id}, {winner.timestamp or 'undated'}, tier {winner.tier}) "
           f"— recency first, reliability tier as tiebreak.")
    return ConflictFinding(subject, attribute, options, winner.record_id, why)


def _build_temporal(subject, attribute, facts) -> TemporalState:
    ordered = sorted(facts, key=lambda f: (f.timestamp == "", f.timestamp))
    intervals = []
    for i, f in enumerate(ordered):
        start = f.timestamp or None
        end = ordered[i + 1].timestamp or None if i + 1 < len(ordered) else None
        intervals.append((f.value, start, end, f.record_id))
    return TemporalState(subject, attribute, intervals)


def _default_extract_facts(records, graph):
    """Default, 'competent-but-light' fact extractor.

    Lazily imports the shared LLM client so a missing module/key/network can never
    break import or offline tests — any failure yields no facts (a MISS, never a false
    claim). The reconciliation logic in `build_timeline` is the tested part; swap this
    out via `extract_facts=` to feed known facts deterministically.
    """
    try:
        from . import llm  # lazy: pipeline.llm may not exist yet, or need a key
    except Exception:
        return []

    instructions = (
        "Extract only comparable, factual attributes about a named company or person: "
        "round_size, valuation, headcount, counts, ceo/role/title, and dated events. "
        "Return JSON {\"facts\": [{subject, attribute, value, timestamp}]}. Use a short "
        "snake_case attribute name; timestamp is the ISO effective date if stated, else "
        "\"\". Do not infer facts that are not literally supported."
    )
    schema = {"type": "object", "properties": {"facts": {"type": "array"}}}

    def one(rec):
        try:
            data = llm.structured(
                messages=[
                    {"role": "system", "content": instructions},
                    {"role": "user", "content": rec.raw_text},
                ],
                schema=schema,
            )
        except Exception:
            return []  # a per-record failure is an honest miss, never a false fact.
        out = []
        for item in data.get("facts", []) if isinstance(data, dict) else []:
            subject = (item.get("subject") or "").strip()
            attribute = (item.get("attribute") or "").strip().lower()
            value = (item.get("value") or "").strip()
            if not (subject and attribute and value):
                continue
            out.append(Fact(subject, attribute, value, rec.record_id,
                            rec.reliability_tier, item.get("timestamp") or rec.timestamp))
        return out

    if not records:
        return []
    if _EXTRACT_WORKERS > 1 and len(records) > 1:
        with ThreadPoolExecutor(max_workers=_EXTRACT_WORKERS) as ex:
            groups = list(ex.map(one, records))
    else:
        groups = [one(rec) for rec in records]
    return [f for group in groups for f in group]


def build_timeline(records, graph, *, extract_facts=None) -> TimelineIndex:
    """Order `records` in time and reconcile the facts they assert.

    `graph` is the entity graph (consumed only via resolve/records_for/aliases_of);
    untyped here pending the sibling-owned EntityGraph. `extract_facts(records, graph)
    -> list[Fact]` is injectable for deterministic testing.
    """
    extract = extract_facts or _default_extract_facts
    records_sorted = sorted(records, key=_sort_key)

    facts = [f if isinstance(f, Fact) else Fact(*f) for f in extract(records, graph)]

    groups = {}  # (canonical_subject, attribute) -> list[Fact]
    for f in facts:
        canon = graph.resolve(f.subject) or f.subject
        groups.setdefault((canon, f.attribute), []).append(f)

    conflicts, temporal = [], []
    for (subject, attribute), gfacts in groups.items():
        if attribute in _TEMPORAL_ATTRIBUTES:
            temporal.append(_build_temporal(subject, attribute, gfacts))
        elif len({_norm_value(f.value) for f in gfacts}) > 1:
            conflicts.append(_build_conflict(subject, attribute, gfacts))

    return TimelineIndex(records_sorted, conflicts, temporal)
