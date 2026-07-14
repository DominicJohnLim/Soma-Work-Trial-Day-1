"""The LLM judge for Stage 8, anchored on the answer key + the cited record text.

Two judgments, each a small independent LLM call:
  * `citation_supports(claim, citation)` — does the cited record actually entail the
    claim?  Used for `citation_accuracy` / `hallucination_rate`.
  * `answer_matches(question, answer, expected)` — is the pipeline's answer consistent
    with the gold `expected_answer`?  Used for `answer_correctness`.

Design notes:
  * The judge is INJECTED into `evaluate` (metrics take `judge` as a param) so tests
    pass a canned mock and never touch the network.
  * `pipeline.llm` is imported LAZILY inside each call, so importing this module — or
    running with no API key — never needs a network or a key.
  * One independent judge call PER CLAIM (no batching): a judge that scores many claims
    at once tends to anchor them to each other; per-claim keeps each verdict clean.

  HONEST CAVEAT: an LLM judge is a strong proxy, NOT ground truth. A handful of its
  verdicts should be hand-spot-checked before any headline number is quoted. We anchor
  every judgment on real record text / the answer key to keep it grounded, but do not
  claim pure-LLM grading is truth.
"""

from __future__ import annotations

import glob
import os

# Structured schemas kept tiny — a boolean verdict plus a one-line reason for audit.
_ENTAILS_SCHEMA = {
    "type": "object",
    "properties": {
        "entails": {"type": "boolean"},
        "reason": {"type": "string"},
    },
}

_MATCH_SCHEMA = {
    "type": "object",
    "properties": {
        "correct": {"type": "boolean"},
        "reason": {"type": "string"},
    },
}


def load_corpus_texts(corpus_dir: str) -> dict:
    """record_id -> raw file text for every corpus record (the citation anchor).

    record_id is the filename stem; the manifest sidecar (`_manifest.jsonl`) is skipped.
    Reading the corpus for anchoring is allowed for the eval harness.
    """
    texts = {}
    for path in glob.glob(os.path.join(corpus_dir, "*")):
        stem, ext = os.path.splitext(os.path.basename(path))
        if ext == ".jsonl" or stem.startswith("_"):
            continue
        with open(path, "r", encoding="utf-8") as f:
            texts[stem] = f.read()
    return texts


class Judge:
    """LLM judge anchored on the corpus record text + the answer key.

    `records_by_id` maps record_id -> raw record text (from `load_corpus_texts`); it is
    what each citation verdict is anchored against. `llm` is a callable(messages, schema)
    -> dict, defaulting to `pipeline.llm.structured`; inject a stub in tests.
    """

    def __init__(self, records_by_id: dict | None = None, llm=None):
        self._records = records_by_id or {}
        self._llm = llm

    def _call(self, messages, schema):
        if self._llm is not None:
            return self._llm(messages, schema)
        import pipeline.llm  # lazy: import/offline never needs a key or network

        return pipeline.llm.structured(messages, schema)

    def citation_supports(self, claim_text: str, citation) -> bool:
        """True iff the cited record's text entails the claim.

        A citation to a record we don't have is unsupportable — return False rather than
        give the benefit of the doubt (a missing anchor cannot ground a claim).
        """
        record_text = self._records.get(citation.record_id, "")
        if not record_text:
            return False
        messages = [
            {"role": "system",
             "content": "You are a strict grader. Decide ONLY whether the cited record "
                        "text entails the claim. Answer entails=true only if the record "
                        "literally supports it; do not use outside knowledge."},
            {"role": "user",
             "content": f"Claim: {claim_text}\n\n"
                        f"Cited quote: {citation.quote}\n\n"
                        f"Full record ({citation.record_id}):\n{record_text}"},
        ]
        return bool(self._call(messages, _ENTAILS_SCHEMA).get("entails"))

    def answer_matches(self, question: str, answer_text: str, expected_answer: str) -> bool:
        """True iff the pipeline's answer is consistent with the gold expected_answer.

        Anchored on the answer key: the expected_answer is the reference, not the model's
        own opinion. Tolerant of phrasing/verbosity differences — grades meaning, not words.
        """
        messages = [
            {"role": "system",
             "content": "You grade whether a candidate answer is factually consistent "
                        "with the reference answer for the question. Ignore wording and "
                        "extra detail; mark correct=true if the candidate conveys the "
                        "reference's key facts and contradicts none of them."},
            {"role": "user",
             "content": f"Question: {question}\n\n"
                        f"Reference answer: {expected_answer}\n\n"
                        f"Candidate answer: {answer_text}"},
        ]
        return bool(self._call(messages, _MATCH_SCHEMA).get("correct"))
