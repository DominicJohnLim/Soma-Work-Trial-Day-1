"""Stage 8 metrics — score a pipeline against the gold answer key, aggregate overall
and per `type`, and run the verifier ON-vs-OFF ablation (the headline result).

The pipeline is DUCK-TYPED: any object with `.answer(question, history=None) -> AnswerResult`.
The `judge` is INJECTED (see evaluation/judge.py) so tests mock it and never hit the network.

Metric definitions (all computed per question, then aggregated + per type):
  * citation_accuracy   — fraction of surfaced claims whose citation entails the claim (judge).
  * hallucination_rate  — fraction of surfaced claims with NO valid support (the ablation mover);
                          complementary to citation_accuracy at claim granularity.
  * abstention_precision/recall — on `unanswerable` golds: precision guards against OVER-abstaining
                          (of everything we refused, how much truly was unanswerable); recall is
                          how many of the truly-unanswerable golds we correctly refused.
  * answer_correctness  — judge vs `expected_answer` (unanswerable golds: correct iff we abstained).
  * support_overlap     — fraction of a gold's `expected_support` record_ids that we actually cited.
  * conflict_handling   — on `conflict` golds: both options surfaced (>=2 cited claims) AND a
                          likely-current named (non-empty notes). A structural proxy for the
                          pipeline's conflict contract, not an LLM judgment.
  * follow_up           — on `follow_up` golds: answered using history (resolves "it" to the right
                          records — cited set intersects expected_support).
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

DEFAULT_ANSWER_KEY = os.path.join(
    os.path.dirname(__file__), "..", "data", "answer_key.json")

# Gold questions are independent, and each is a chain of I/O-bound LLM calls, so evaluate
# them concurrently. Tune / disable (=1) with EVAL_CONCURRENCY if the provider rate-limits.
_WORKERS = max(1, int(os.environ.get("EVAL_CONCURRENCY", "8")))


@dataclass
class QuestionScore:
    """Per-question raw scores; aggregates are derived from these so overall and
    per-type views come from one source of truth."""
    question: str
    type: str
    unanswerable: bool
    abstained: bool                # pipeline returned answerable=False
    n_claims: int
    n_supported: int               # claims the judge said their citation entails
    answer_correct: bool
    support_overlap: float | None  # None when the gold has no expected_support
    conflict_handled: bool | None  # None unless type == "conflict"
    follow_up_ok: bool | None      # None unless type == "follow_up"

    @property
    def n_hallucinated(self) -> int:
        return self.n_claims - self.n_supported


@dataclass
class Report:
    """A full evaluation: aggregate metrics overall, the same metrics per gold `type`,
    and the raw per-question scores behind them."""
    overall: dict                  # metric name -> value (None where N/A)
    per_type: dict                 # type -> {metric -> value}
    per_question: list = field(default_factory=list)   # list[QuestionScore]


@dataclass
class AblationReport:
    """The headline proof: the SAME gold set run with the verifier ON vs OFF. `delta` is
    how much the verifier drops the hallucination rate (off - on; positive = it helped)."""
    on: Report
    off: Report
    hallucination_rate_on: float
    hallucination_rate_off: float
    hallucination_rate_delta: float


def _answer_text(result) -> str:
    """Flatten an AnswerResult into one string for the answer-correctness judge."""
    parts = [c.text for c in result.claims]
    if result.notes:
        parts.append(result.notes)
    return " ".join(parts).strip()


def _cited_record_ids(result) -> set:
    return {cit.record_id for c in result.claims for cit in c.citations}


def _score_question(gold, result, judge) -> QuestionScore:
    """Score one gold question against the pipeline's AnswerResult using the judge."""
    qtype = gold.get("type", "")
    unanswerable = bool(gold.get("unanswerable"))
    abstained = not result.answerable

    # Per-claim citation judging: one independent judge call per claim. A claim is
    # SUPPORTED iff at least one of its citations entails it; a claim with no citations
    # (or only rejected citations) has no valid support -> counts as a hallucination.
    n_claims = len(result.claims)
    n_supported = 0
    for claim in result.claims:
        if any(judge.citation_supports(claim.text, cit) for cit in claim.citations):
            n_supported += 1

    # answer_correctness: unanswerable golds are correct iff we abstained (no judge call
    # needed); an answerable gold we abstained on is simply wrong. Otherwise ask the judge.
    if unanswerable:
        answer_correct = abstained
    elif abstained:
        answer_correct = False
    else:
        answer_correct = judge.answer_matches(
            gold["question"], _answer_text(result), gold.get("expected_answer", ""))

    expected = gold.get("expected_support") or []
    if expected:
        cited = _cited_record_ids(result)
        support_overlap = len(cited & set(expected)) / len(expected)
    else:
        support_overlap = None

    conflict_handled = None
    if qtype == "conflict":
        # Contract: surface BOTH options (>=2 cited claims) and NAME the likely-current
        # one (non-empty notes). Structural proxy for the pipeline's conflict policy.
        conflict_handled = (
            result.answerable and n_claims >= 2 and bool(result.notes.strip()))

    follow_up_ok = None
    if qtype == "follow_up":
        # Resolved the follow-up via history iff it answered AND cited a right source
        # (proves it bound "it"/context to the correct records, not guessed).
        cited = _cited_record_ids(result)
        follow_up_ok = result.answerable and bool(cited & set(expected))

    return QuestionScore(
        question=gold["question"], type=qtype, unanswerable=unanswerable,
        abstained=abstained, n_claims=n_claims, n_supported=n_supported,
        answer_correct=answer_correct, support_overlap=support_overlap,
        conflict_handled=conflict_handled, follow_up_ok=follow_up_ok)


def _mean(values):
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None


def _aggregate(scores: list) -> dict:
    """Roll a list of QuestionScore into the metric dict. Denominator-zero metrics
    return None (reported as N/A) rather than a misleading 0 or 1."""
    total_claims = sum(s.n_claims for s in scores)
    total_supported = sum(s.n_supported for s in scores)

    abstained = sum(1 for s in scores if s.abstained)
    unanswerable = sum(1 for s in scores if s.unanswerable)
    correct_abstentions = sum(1 for s in scores if s.abstained and s.unanswerable)

    return {
        "n_questions": len(scores),
        "n_claims": total_claims,
        "citation_accuracy": (total_supported / total_claims) if total_claims else None,
        "hallucination_rate": ((total_claims - total_supported) / total_claims)
                              if total_claims else None,
        "abstention_precision": (correct_abstentions / abstained) if abstained else None,
        "abstention_recall": (correct_abstentions / unanswerable) if unanswerable else None,
        "answer_correctness": _mean([s.answer_correct for s in scores]),
        "support_overlap": _mean([s.support_overlap for s in scores]),
        "conflict_handling": _mean([s.conflict_handled for s in scores]),
        "follow_up": _mean([s.follow_up_ok for s in scores]),
    }


def evaluate(pipeline, answer_key_path, judge) -> Report:
    """Run every gold question through `pipeline.answer(...)`, score it against the key
    with `judge`, and aggregate overall + per `type`.

    `pipeline` is duck-typed (any `.answer(question, history=None) -> AnswerResult`).
    For `follow_up` golds we supply history built from the IMMEDIATELY PRECEDING gold
    (question + its expected_answer) — the natural conversational pair — so the pipeline
    has the context to resolve "it".
    """
    with open(answer_key_path, "r", encoding="utf-8") as f:
        golds = json.load(f)["gold_questions"]

    def run_one(i):
        gold = golds[i]
        history = None
        if gold.get("type") == "follow_up" and i > 0:
            prev = golds[i - 1]
            history = [{"question": prev["question"],
                        "answer": prev.get("expected_answer", "")}]
        result = pipeline.answer(gold["question"], history=history)
        return _score_question(gold, result, judge)

    if _WORKERS > 1 and len(golds) > 1:
        # Concurrent: questions are independent (follow-up history is derived from the
        # static key, not a prior runtime result). ex.map preserves order.
        with ThreadPoolExecutor(max_workers=_WORKERS) as ex:
            scores = list(ex.map(run_one, range(len(golds))))
    else:
        scores = [run_one(i) for i in range(len(golds))]

    types = sorted({s.type for s in scores})
    per_type = {t: _aggregate([s for s in scores if s.type == t]) for t in types}
    return Report(overall=_aggregate(scores), per_type=per_type, per_question=scores)


def run_ablation(make_pipeline, answer_key_path, judge) -> AblationReport:
    """Build the verifier ON and OFF pipelines from the caller's `make_pipeline`
    factory, run the SAME gold set through both, and report the hallucination-rate drop.

    `make_pipeline(verifier: bool)` returns a duck-typed pipeline. This is the headline
    proof: turn the citation verifier off and a bad claim slips through; on and it's caught.
    (`judge` is required — a None judge would crash on the first claim.)
    """
    on = evaluate(make_pipeline(verifier=True), answer_key_path, judge)
    off = evaluate(make_pipeline(verifier=False), answer_key_path, judge)
    # Keep None (no surfaced claims) DISTINCT from a real 0.0 — otherwise "no data" would
    # be reported as a perfect hallucination rate on the very metric that is the proof.
    hr_on = on.overall["hallucination_rate"]
    hr_off = off.overall["hallucination_rate"]
    delta = (hr_off - hr_on) if (hr_on is not None and hr_off is not None) else None
    return AblationReport(
        on=on, off=off,
        hallucination_rate_on=hr_on, hallucination_rate_off=hr_off,
        hallucination_rate_delta=delta)
