"""Stage 7 — Citation Verifier ★ DEEP: independently re-check every drafted claim.

This is the hallucination guard. The Stage-6 drafter is confident; a model does not
catch its own confident mistakes (invariant #7), so verification is TWO checks that are
both independent of the drafter, applied to EACH claim on its own:

  1. Exact-span resolution (no LLM). Every citation's `quote` must appear LITERALLY in
     the cited record's verbatim `raw_text`. A quote that isn't present is a fabricated
     or mis-located citation and is rejected. When found we fill char_start/char_end
     (and unit_id when the span sits inside a single unit).
  2. Independent entailment judge (a SEPARATE LLM call — never the drafter). For a claim
     whose citation(s) resolved, we ask: do these exact cited spans ENTAIL the claim?
     One judge call PER CLAIM (faithfulness over cost — see docs/decisions/stage7-verify.md).

Drop policy: a claim with zero literally-present citations, OR one the judge says is not
supported, is silently DROPPED. If an `answerable` answer loses ALL its claims we downgrade
to an honest refusal (answerable=False, empty claims) — invariant #8, "I don't know" beats
a false claim. `enabled=False` is a passthrough that powers the eval's verifier ablation.

Verification is anchored ONLY on record `raw_text` — never the spec or answer key.
"""

from pipeline.types import AnswerResult, Citation, Claim

# What we ask the independent judge to return: a boolean support verdict + a reason.
JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "supported": {"type": "boolean"},
        "reason": {"type": "string"},
    },
}

_JUDGE_SYSTEM = (
    "You are an independent citation verifier. You are given a CLAIM and the exact "
    "quoted span(s) cited to support it, copied verbatim from a source record. Decide "
    "ONLY whether the cited span(s) ENTAIL the claim — i.e. a careful reader could "
    "conclude the claim from the quoted text alone. Use no outside knowledge and make "
    "no assumptions beyond the quotes. If the quotes are insufficient, off-topic, or "
    "contradict the claim, it is NOT supported. Return {supported, reason}."
)


def _default_judge(messages, schema):
    """Module-level default judge. Imports pipeline.llm LAZILY so a missing key or
    network never breaks import or offline tests. This is a DIFFERENT call from the
    Stage-6 drafter (invariant #7 — a model does not catch its own confident mistakes)."""
    import pipeline.llm

    return pipeline.llm.structured(messages, schema)


def _resolve_citation(cit, record):
    """Locate cit.quote literally inside record.raw_text. Returns a NEW Citation with
    char_start/char_end (and unit_id when the span sits inside one unit) filled in, or
    None if the quote is not verbatim-present.

    Exact byte-for-byte match only (str.find) — deliberately strict. A whitespace- or
    punctuation-differing quote is treated as absent, so the worst case is a MISS
    (honest downgrade), never a false claim (invariant #2). See the decision doc.
    """
    quote = cit.quote or ""
    if not quote:
        return None
    start = record.raw_text.find(quote)
    if start == -1:
        return None  # not literally present -> fabricated/mis-located citation.
    end = start + len(quote)
    # Map the span to a unit when it fits wholly inside one, for span-level provenance.
    unit_id = ""
    for u in getattr(record, "units", []) or []:
        if u.char_start <= start and end <= u.char_end:
            unit_id = u.unit_id
            break
    return Citation(record_id=cit.record_id, unit_id=unit_id,
                    char_start=start, char_end=end, quote=quote)


def _verify_claim(claim, records_by_id, judge):
    """Verify ONE claim independently. Returns a NEW Claim (with resolved citations) if
    it survives, else None. A claim survives iff (a) >=1 of its citations resolves to a
    literal span in the cited record AND (b) the independent judge says those spans
    entail the claim. All resolved spans go to the judge together so multi-hop claims
    (e.g. 120 + 40 = 160) are judged on their full evidence."""
    resolved = []
    for cit in claim.citations:
        record = records_by_id.get(cit.record_id)
        if record is None:
            continue  # citation points at a record we don't have -> cannot verify.
        rc = _resolve_citation(cit, record)
        if rc is not None:
            resolved.append(rc)
    if not resolved:
        return None  # no literally-present citation -> unsupported, drop.

    spans = "\n".join(f'- "{c.quote}" [record_id={c.record_id}]' for c in resolved)
    messages = [
        {"role": "system", "content": _JUDGE_SYSTEM},
        {"role": "user",
         "content": f"Claim: {claim.text}\n\nCited span(s):\n{spans}\n\n"
                    "Do the cited span(s) entail the claim?"},
    ]
    verdict = judge(messages, JUDGE_SCHEMA)
    if verdict.get("supported") is not True:
        # Strict: only a real boolean True keeps the claim. A missing key, or type drift
        # like the JSON string "false"/"no" (which is TRUTHY), must DROP — fail closed so
        # an unsupported claim can never slip through on a malformed judge reply.
        return None
    return Claim(text=claim.text, citations=resolved)


def verify_answer(answer, records, *, enabled=True, judge=None):
    """Re-verify every claim of `answer` against the records' verbatim raw_text.

    `records` is any iterable of NormalizedRecord (mapped by record_id). `judge` is a
    callable(messages, schema) -> {"supported": bool, "reason": str}; it defaults to an
    independent pipeline.llm call and is injected as a fake in tests. `enabled=False`
    returns the answer unchanged (the ablation passthrough).

    Returns a NEW AnswerResult carrying only the surviving claims (citations now have
    char spans filled), or an honest refusal if none survive. The input is never mutated.
    """
    if not enabled:
        return answer  # passthrough — powers the eval verifier ablation.
    if not answer.answerable:
        return answer  # an honest refusal has no claims to verify.

    judge = judge or _default_judge
    records_by_id = {r.record_id: r for r in records}

    kept = []
    for claim in answer.claims:
        v = _verify_claim(claim, records_by_id, judge)
        if v is not None:
            kept.append(v)

    if not kept:
        # Every drafted claim failed verification -> honest downgrade (invariant #8),
        # preserving/annotating the original notes so the reason survives.
        marker = ("verifier: all drafted claims failed verification; none is supported "
                  "by a literal, entailed citation.")
        note = f"{answer.notes} [{marker}]" if answer.notes else f"[{marker}]"
        return AnswerResult(question=answer.question, answerable=False,
                            claims=[], notes=note)

    return AnswerResult(question=answer.question, answerable=True,
                        claims=kept, notes=answer.notes)
