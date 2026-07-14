"""Statistical treatment for the eval.

The corpus is curated for *statistical verification*, and n is small (36 gold questions;
some per-type slices are 1-6). Point estimates alone would over-claim, so every proportion
metric is reported with a 95% Wilson score confidence interval, and the verifier ablation
is reported as two rates with CIs plus their delta. This keeps the effectiveness claim
honest about its uncertainty rather than quoting a bare number off a handful of cases.
"""

from __future__ import annotations

import math

Z95 = 1.959963984540054  # standard normal quantile for a 95% two-sided interval


def wilson_ci(k: int, n: int, z: float = Z95):
    """Wilson score interval for a binomial proportion k/n. Preferred over the normal
    approximation for small n / extreme p: it stays within [0, 1] and is well-behaved at
    p=0 or p=1. Returns (p, lo, hi); (None, None, None) when n == 0."""
    if n <= 0:
        return (None, None, None)
    p = k / n
    z2 = z * z
    denom = 1 + z2 / n
    center = (p + z2 / (2 * n)) / denom
    half = (z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))) / denom
    return (p, max(0.0, center - half), min(1.0, center + half))


def proportion(k: int, n: int) -> dict:
    """A proportion as an estimate + 95% CI + the raw counts behind it."""
    p, lo, hi = wilson_ci(k, n)
    return {"k": k, "n": n, "p": p, "ci95": None if p is None else [lo, hi]}


def _counts(scores) -> dict:
    """Numerator/denominator counts pulled from a list of QuestionScore."""
    total_claims = sum(s.n_claims for s in scores)
    return {
        "total_claims": total_claims,
        "total_supported": sum(s.n_supported for s in scores),
        "abstained": sum(1 for s in scores if s.abstained),
        "unanswerable": sum(1 for s in scores if s.unanswerable),
        "correct_abstentions": sum(1 for s in scores if s.abstained and s.unanswerable),
        "answer_correct": sum(1 for s in scores if s.answer_correct),
        "n_questions": len(scores),
    }


def summarize(report) -> dict:
    """The report's headline proportions, each with a 95% CI, from the per-question scores."""
    c = _counts(report.per_question)
    return {
        "citation_accuracy": proportion(c["total_supported"], c["total_claims"]),
        "hallucination_rate": proportion(
            c["total_claims"] - c["total_supported"], c["total_claims"]),
        "abstention_precision": proportion(c["correct_abstentions"], c["abstained"]),
        "abstention_recall": proportion(c["correct_abstentions"], c["unanswerable"]),
        "answer_correctness": proportion(c["answer_correct"], c["n_questions"]),
    }


def ablation_summary(on_report, off_report) -> dict:
    """Verifier ON vs OFF: each hallucination rate with a CI, plus the delta (off - on).

    The design is paired (same claims judged with the guard on vs off), so the delta is the
    causal effect of the verifier; the two CIs convey how tight that estimate is given n.
    """
    on = summarize(on_report)["hallucination_rate"]
    off = summarize(off_report)["hallucination_rate"]
    delta = None
    if on["p"] is not None and off["p"] is not None:
        delta = off["p"] - on["p"]
    return {"on": on, "off": off, "delta": delta}
