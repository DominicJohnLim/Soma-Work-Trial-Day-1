"""Integration — `GroundedQA` wires the stages into one `answer()` call.

Build-once, cached: normalize -> resolve_entities -> build_timeline. Then per question:
retrieve -> draft_answer -> verify_answer. Implements the `Pipeline` protocol the eval
harness and the app call. `make_pipeline(verifier=...)` is the factory the ablation flips.
"""

import os

from .agent import draft_answer
from .entities import resolve_entities
from .normalize import normalize_corpus
from .retrieve import retrieve
from .timeline import build_timeline
from .types import EvidenceChunk
from .verify import verify_answer

# Absolute, so the pipeline and the eval judge always anchor on the SAME corpus regardless
# of the working directory the process is launched from.
_DEFAULT_CORPUS = os.path.join(os.path.dirname(__file__), "..", "data", "corpus")

# The corpus index (records, entity graph, timeline) is verifier-INDEPENDENT and expensive
# to build (timeline fact-extraction is one LLM call per record). Cache it per corpus so the
# ablation's verifier-ON and verifier-OFF pipelines share ONE build instead of rebuilding.
_INDEX_CACHE = {}


def _build_index(corpus_dir):
    key = os.path.abspath(corpus_dir)
    if key not in _INDEX_CACHE:
        manifest = os.path.join(corpus_dir, "_manifest.jsonl")
        records = normalize_corpus(corpus_dir, manifest)
        graph = resolve_entities(records)
        timeline = build_timeline(records, graph)
        _INDEX_CACHE[key] = (records, graph, timeline)
    return _INDEX_CACHE[key]


class GroundedQA:
    """The pipeline. The corpus index is built once (cached) and reused across questions;
    `verifier` toggles Stage 7 (for the ablation)."""

    def __init__(self, corpus_dir=_DEFAULT_CORPUS, *, verifier=True):
        self.records, self.graph, self.timeline = _build_index(corpus_dir)
        self.verifier = verifier

    def _relevant_conflicts(self, evidence):
        """Pass the agent only conflicts whose OWN option records are in the retrieved
        evidence — so a question about one attribute isn't injected with an unrelated
        conflict about a different attribute of the same entity."""
        ev_records = {e.record_id for e in evidence}
        return [c for c in self.timeline.conflicts
                if {o.record_id for o in c.options} & ev_records]

    def _augment_with_conflict_records(self, evidence, conflicts):
        """Ensure BOTH sides of a relevant conflict reach the drafter. Retrieval may surface
        only the record that best matches the question (e.g. the 'closed' figure), leaving the
        drafter unable to cite the other option's value. Add the missing option records' units
        so the drafter can surface — and cite — every side of the disagreement."""
        by_id = {r.record_id: r for r in self.records}
        have = {e.record_id for e in evidence}
        extra = []
        for c in conflicts:
            for o in c.options:
                if o.record_id in have:
                    continue
                have.add(o.record_id)
                rec = by_id.get(o.record_id)
                if rec:
                    extra += [EvidenceChunk(rec.record_id, u, rec.source_type,
                                            rec.reliability_tier, u.timestamp or rec.timestamp,
                                            0.0) for u in rec.units]
        return evidence + extra

    def answer(self, question, history=None):
        # Fold the prior turn into the RETRIEVAL query so a pronoun-only follow-up
        # ("who do we know about it?") still surfaces the referent's records — retrieval
        # otherwise only sees the bare follow-up string. The drafter still gets `history`.
        retrieval_query = question
        if history:
            prior = " ".join(
                (t.get("question", "") + " " + t.get("answer", "")) if isinstance(t, dict)
                else str(t)
                for t in history
            )
            retrieval_query = f"{question} {prior}"
        evidence = retrieve(retrieval_query, self.records, self.graph, self.timeline)
        conflicts = self._relevant_conflicts(evidence)
        evidence = self._augment_with_conflict_records(evidence, conflicts)
        draft = draft_answer(question, evidence, history=history, conflicts=conflicts)
        return verify_answer(draft, self.records, enabled=self.verifier)


def make_pipeline(verifier=True, corpus_dir=_DEFAULT_CORPUS):
    """Factory for the eval ablation: same (cached) corpus index, verifier ON vs OFF."""
    return GroundedQA(corpus_dir, verifier=verifier)
