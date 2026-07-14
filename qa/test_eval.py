"""Tests for Stage 8 (eval harness). Fully offline: a MOCK pipeline returns canned
AnswerResults and a MOCK judge decides support/correctness — no network, no real model.

Oracles asserted:
  1. A deliberately HALLUCINATED claim (cited to a quote the mock judge rejects) ->
     hallucination_rate > 0.
  2. A correct abstention on an `unanswerable` gold scores right (perfect abstention
     precision + recall, answer_correctness credited).
  3. run_ablation: the verifier=False variant emits the bad claim, verifier=True drops
     it -> hallucination_rate(ON) < hallucination_rate(OFF).
"""

import json

from evaluation.metrics import evaluate, run_ablation
from pipeline.types import AnswerResult, Citation, Claim

# --- tiny inline answer key (no dependence on the real data/answer_key.json) ---
GOLDS = {
    "gold_questions": [
        {"question": "What does Quorum do?",
         "expected_answer": "Quorum builds treasury / cash-management SaaS for SMBs.",
         "expected_support": ["12_dealnote_quorum-firstnote"],
         "unanswerable": False, "type": "simple"},
        {"question": "What is Nimbus Robotics' burn rate?",
         "expected_answer": "The data doesn't say.",
         "expected_support": [], "unanswerable": True, "type": "unanswerable"},
    ]
}


def _write_key(tmp_path):
    p = tmp_path / "key.json"
    p.write_text(json.dumps(GOLDS), encoding="utf-8")
    return str(p)


class MockJudge:
    """Canned judge: a citation is supported iff its quote says GOOD; an answerable
    answer is 'correct' iff it carries any supported claim. No network."""

    def citation_supports(self, claim_text, citation):
        return "GOOD" in citation.quote

    def answer_matches(self, question, answer_text, expected_answer):
        return "GOOD" in answer_text


def _good_claim():
    return Claim("Quorum builds treasury SaaS for SMBs. GOOD",
                 [Citation(record_id="12_dealnote_quorum-firstnote", quote="GOOD treasury SaaS")])


def _bad_claim():
    # Cited to a record, but the quote is one the judge rejects -> a hallucination.
    return Claim("Quorum raised a $500M round.",
                 [Citation(record_id="12_dealnote_quorum-firstnote", quote="BAD fabricated")])


class MockPipeline:
    """Answers the two gold questions from a canned map; abstains on the burn-rate one."""

    def __init__(self, quorum_claims):
        self._quorum_claims = quorum_claims

    def answer(self, question, history=None):
        if "Quorum" in question:
            return AnswerResult(question, answerable=True, claims=self._quorum_claims, notes="")
        return AnswerResult(question, answerable=False, claims=[], notes="Not in the data.")


def test_hallucinated_claim_raises_hallucination_rate(tmp_path):
    key = _write_key(tmp_path)
    pipeline = MockPipeline([_good_claim(), _bad_claim()])
    report = evaluate(pipeline, key, MockJudge())

    # 2 claims surfaced, 1 unsupported -> hallucination_rate = 0.5 > 0.
    assert report.overall["hallucination_rate"] > 0
    assert report.overall["n_claims"] == 2
    assert report.overall["citation_accuracy"] == 0.5
    # per-type view isolates it to the 'simple' question.
    assert report.per_type["simple"]["hallucination_rate"] == 0.5


def test_correct_abstention_scores_right(tmp_path):
    key = _write_key(tmp_path)
    # Answer Quorum cleanly (no hallucination); abstain on the unanswerable burn-rate gold.
    pipeline = MockPipeline([_good_claim()])
    report = evaluate(pipeline, key, MockJudge())

    # The only abstention is the truly-unanswerable one -> perfect precision + recall.
    assert report.overall["abstention_precision"] == 1.0
    assert report.overall["abstention_recall"] == 1.0
    # answer_correctness credits both: Quorum matched, abstention on unanswerable is correct.
    assert report.overall["answer_correctness"] == 1.0
    assert report.per_type["unanswerable"]["answer_correctness"] == 1.0


def test_ablation_verifier_reduces_hallucination(tmp_path):
    key = _write_key(tmp_path)

    def make_pipeline(verifier):
        # verifier ON drops the unsupported claim; OFF lets it slip through.
        claims = [_good_claim()] if verifier else [_good_claim(), _bad_claim()]
        return MockPipeline(claims)

    ablation = run_ablation(make_pipeline, key, MockJudge())

    assert ablation.hallucination_rate_off > ablation.hallucination_rate_on
    assert ablation.hallucination_rate_on == 0.0
    assert ablation.hallucination_rate_delta > 0
