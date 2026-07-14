"""Tests for the eval's statistical layer (Wilson CIs + ablation summary). Pure math,
fully offline."""

import math

from evaluation.metrics import Report, QuestionScore
from evaluation.stats import ablation_summary, proportion, summarize, wilson_ci


def _score(**kw):
    base = dict(question="q", type="simple", unanswerable=False, abstained=False,
                n_claims=0, n_supported=0, answer_correct=True, support_overlap=None,
                conflict_handled=None, follow_up_ok=None)
    base.update(kw)
    return QuestionScore(**base)


def test_wilson_ci_basic_properties():
    # n=0 -> undefined
    assert wilson_ci(0, 0) == (None, None, None)
    # p=0.5 brackets the point estimate and stays in [0,1]
    p, lo, hi = wilson_ci(5, 10)
    assert p == 0.5 and 0.0 <= lo < 0.5 < hi <= 1.0
    # extreme p=1.0 stays <= 1 (normal approx would exceed it)
    p, lo, hi = wilson_ci(10, 10)
    assert p == 1.0 and hi <= 1.0 and lo < 1.0
    # a wider n tightens the interval
    _, lo_small, hi_small = wilson_ci(5, 10)
    _, lo_big, hi_big = wilson_ci(50, 100)
    assert (hi_big - lo_big) < (hi_small - lo_small)


def test_proportion_shape():
    d = proportion(3, 4)
    assert d["k"] == 3 and d["n"] == 4 and math.isclose(d["p"], 0.75)
    assert d["ci95"][0] <= 0.75 <= d["ci95"][1]
    assert proportion(0, 0)["ci95"] is None


def test_summarize_counts_and_cis():
    # 2 questions: one answerable with 1 supported + 1 hallucinated claim; one correct
    # abstention on an unanswerable gold.
    scores = [
        _score(n_claims=2, n_supported=1, answer_correct=True),
        _score(type="unanswerable", unanswerable=True, abstained=True, answer_correct=True),
    ]
    report = Report(overall={}, per_type={}, per_question=scores)
    s = summarize(report)
    assert s["citation_accuracy"]["p"] == 0.5 and s["citation_accuracy"]["n"] == 2
    assert s["hallucination_rate"]["p"] == 0.5
    # the sole abstention is the truly-unanswerable one -> precision & recall = 1.0
    assert s["abstention_precision"]["p"] == 1.0
    assert s["abstention_recall"]["p"] == 1.0
    assert s["answer_correctness"]["p"] == 1.0


def test_ablation_summary_delta():
    off = Report(overall={}, per_type={},
                 per_question=[_score(n_claims=2, n_supported=1)])   # hallucination 0.5
    on = Report(overall={}, per_type={},
                per_question=[_score(n_claims=1, n_supported=1)])    # hallucination 0.0
    a = ablation_summary(on, off)
    assert a["off"]["p"] == 0.5 and a["on"]["p"] == 0.0
    assert math.isclose(a["delta"], 0.5)
