"""Stage 5 — Retrieve: hybrid, offline, closed-world evidence retrieval.

Given a question, surface the corpus UNITS most likely to ground an answer. Three
mechanisms combine:

  1. BM25 keyword search (`rank-bm25`) over every unit's verbatim text — deterministic,
     no network.
  2. Entity-alias scoping — entity names in the question are expanded through the entity
     graph so that ALIASES and FORMER NAMES also match. A "Nimbus" query therefore also
     surfaces Cirrus-era records (the rebrand), which share no keywords with "Nimbus".
  3. Multi-hop — a "how many / total X" question needs a baseline AND a delta that live in
     different records. After the first pass we detect that shape and issue ONE follow-up
     retrieval, biased toward change/expansion language, to pull the second piece.

Every returned chunk carries full provenance (record_id, unit, source_type, tier,
timestamp, score). Closed-world: only the corpus, never web/tools.
"""

import re

from rank_bm25 import BM25Okapi

from .types import EvidenceChunk


_TOKEN_RE = re.compile(r"[a-z0-9]+")
# Question shapes whose answer is an aggregate (needs baseline + delta across records).
_AGG_RE = re.compile(
    r"\b(how many|how much|total|combined|altogether|number of|count of)\b", re.I)
# Generic change/expansion cues for the multi-hop follow-up query (not corpus-specific).
_DELTA_TERMS = ["more", "additional", "added", "new", "extra", "another",
                "expansion", "partnership", "signed", "now", "total", "past"]
# Word-ish spans used to build entity-name candidates from the question.
_WORD_RE = re.compile(r"[A-Za-z0-9'&.-]+")


def _tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens; shared by corpus and query for BM25 consistency."""
    return _TOKEN_RE.findall(text.lower())


def _expand_entities(question: str, graph) -> set[str]:
    """Entity names mentioned in the question, expanded to their aliases + former names.

    Tries 1/2/3-word candidates from the question; anything the graph resolves is an
    entity, and we pull its canonical plus `aliases_of` (which includes former names).
    """
    if graph is None:
        return set()
    words = _WORD_RE.findall(question)
    out: set[str] = set()
    for size in (1, 2, 3):
        for i in range(len(words) - size + 1):
            cand = " ".join(words[i:i + size]).strip(" .,'")
            if not cand:
                continue
            canon = graph.resolve(cand)
            if canon:
                out.add(canon)
                out |= graph.aliases_of(canon)
    return out


def _build_query(question: str, graph) -> list[str]:
    """Question tokens plus tokens from every alias/former-name expansion."""
    tokens = _tokenize(question)
    for name in _expand_entities(question, graph):
        tokens.extend(_tokenize(name))
    return tokens


def _needs_followup(question: str, llm) -> bool:
    """Whether to run the multi-hop follow-up pass. Heuristic by default (offline).

    An LLM query analyzer may be injected (mocked in tests); it is never required, so
    tests need no network. The heuristic below is the default path.
    """
    if llm is not None:
        return bool(llm.needs_followup(question))
    return bool(_AGG_RE.search(question))


def _add_second_hop(top, bm25, query, index, k):
    """Force-include the strongest 'delta' unit from a record NOT already in `top`.

    The first pass anchors on the baseline record; an aggregate answer also needs the
    piece stated elsewhere (e.g. '+40 more clinics' in a different record). We re-score
    with change/expansion cues and pull the best such unit from a record we don't yet have.
    """
    if not top:
        return top
    top_records = {index[i][0].record_id for i in top}
    delta_scores = bm25.get_scores(query + _DELTA_TERMS)
    others = [i for i in range(len(index)) if index[i][0].record_id not in top_records]
    if not others:
        return top
    best = min(others, key=lambda i: (-delta_scores[i], index[i][0].record_id,
                                       index[i][1].unit_id))
    if delta_scores[best] <= 0:
        return top
    return top[:k - 1] + [best]


def retrieve(question, records, graph, timeline, k=8, *, llm=None):
    """Return up to `k` EvidenceChunks most likely to ground an answer to `question`.

    Hybrid BM25 + entity-alias scoping + a heuristic multi-hop follow-up. `timeline` is
    accepted for signature compatibility but unused here; `graph`/`timeline` may be None.
    """
    index = [(rec, u) for rec in records for u in rec.units]
    if not index:
        return []

    bm25 = BM25Okapi([_tokenize(u.text) for (_, u) in index])
    query = _build_query(question, graph)
    scores = bm25.get_scores(query)

    order = sorted(range(len(index)),
                   key=lambda i: (-scores[i], index[i][0].record_id, index[i][1].unit_id))

    # Keep the best-scoring unit PER RECORD so the top-k are k DISTINCT records (diverse
    # evidence) rather than several units of one record crowding others out.
    top, seen = [], set()
    for i in order:
        rid = index[i][0].record_id
        if rid in seen:
            continue
        seen.add(rid)
        top.append(i)
        if len(top) >= k:
            break

    if _needs_followup(question, llm):
        top = _add_second_hop(top, bm25, query, index, k)

    out = []
    for i in top:
        rec, unit = index[i]
        out.append(EvidenceChunk(
            record_id=rec.record_id, unit=unit, source_type=rec.source_type,
            tier=rec.reliability_tier, timestamp=(unit.timestamp or rec.timestamp),
            score=float(scores[i])))
    return out
