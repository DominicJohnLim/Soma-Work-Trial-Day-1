"""Stage 6 — Agent: draft a cited answer from retrieved evidence.

ONE LLM call turns the evidence into STRUCTURED claims, each required to carry at
least one citation (record_id + an exact quote copied verbatim from a provided unit).
Insufficient/irrelevant evidence → an honest refusal (answerable=False, no claims);
we never fabricate a claim or a citation. On a known conflict we surface every option
as its own cited claim and name the likely-current one in `notes`.

The unit_id/char spans on each Citation are left for the verifier stage (Stage 7) to
resolve against raw_text; here we set the quote at minimum.
"""

from pipeline.types import AnswerResult, Citation, Claim

# JSON shape we ask the model to return: answerable flag, free-text notes, and a list
# of claims, each with >=1 citation (record_id + the exact supporting quote).
SCHEMA = {
    "type": "object",
    "properties": {
        "answerable": {"type": "boolean"},
        "notes": {"type": "string"},
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "citations": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "record_id": {"type": "string"},
                                "quote": {"type": "string"},
                            },
                        },
                    },
                },
            },
        },
    },
}

_SYSTEM = (
    "You answer questions about companies, people, and deals STRICTLY from the provided "
    "deal-record evidence — a closed world. Never use outside knowledge.\n"
    "Be helpful and decisive: if the evidence supports an answer, GIVE it. This includes "
    "MULTI-HOP answers that require combining facts from several records — e.g. a total "
    "that is a baseline plus a later delta (120 clinics + 40 more = 160): do the combination "
    "and cite EACH supporting record. Do NOT abstain merely because the answer is spread "
    "across records or needs simple reasoning.\n"
    "Output structured claims. EVERY claim MUST carry at least one citation whose record_id "
    "is one of the provided records and whose quote is copied VERBATIM (character-for-"
    "character) from that record's evidence text. Never invent a fact, number, name, or quote.\n"
    "If the evidence gives DIFFERENT values for the same thing (a conflict), surface EVERY "
    "value as its own cited claim, and in notes say which is most likely current (prefer the "
    "more recent / more authoritative source). Never drop an option.\n"
    "Set answerable=false ONLY when the evidence genuinely does not contain the answer — an "
    "honest 'I don't know' beats a guess, but do not abstain out of caution when the evidence "
    "is actually there."
)


def _default_llm(messages, schema):
    """Module-level default LLM caller. Imports pipeline.llm LAZILY so a missing key
    or network never breaks import or offline tests."""
    import pipeline.llm

    return pipeline.llm.structured(messages, schema)


def _format_evidence(evidence):
    blocks = []
    for e in evidence:
        ts = e.timestamp or "unknown date"
        blocks.append(
            f"[record_id={e.record_id} | {e.source_type} | tier {e.tier} | {ts}]\n"
            f"{e.unit.text}"
        )
    return "\n\n".join(blocks) if blocks else "(no evidence)"


def _format_history(history):
    turns = []
    for turn in history or []:
        if isinstance(turn, dict):
            turns.append(f"Q: {turn.get('question', '')}\nA: {turn.get('answer', '')}")
        else:
            turns.append(str(turn))
    return "\n\n".join(turns)


def _format_conflicts(conflicts):
    lines = []
    for cf in conflicts:
        opts = "; ".join(
            f"{o.value} (record_id={o.record_id}, tier {o.tier}, {o.timestamp or 'unknown date'})"
            for o in cf.options
        )
        lines.append(
            f"- {cf.subject} {cf.attribute}: sources disagree — {opts}. "
            f"Surface all options as separate cited claims."
        )
    return "\n".join(lines)


def _conflict_note(conflicts):
    """Deterministically name the likely-current option (+why) for each known conflict,
    so the loser is never silently dropped and the note is always grounded."""
    parts = []
    for cf in conflicts:
        current = next(
            (o for o in cf.options if o.record_id == cf.likely_current_record_id), None
        )
        opts = "; ".join(f"{o.value} ({o.record_id})" for o in cf.options)
        current_desc = (
            f"{current.value} ({current.record_id})"
            if current
            else cf.likely_current_record_id
        )
        parts.append(
            f"Sources disagree on {cf.subject} {cf.attribute}: {opts}. "
            f"Likely current: {current_desc} — {cf.why}"
        )
    return " ".join(parts)


def draft_answer(question, evidence, history=None, conflicts=(), *, llm=None):
    """Draft a cited AnswerResult for `question` from duck-typed `evidence` chunks.

    `evidence` items expose .record_id, .unit (.text/…), .source_type, .tier,
    .timestamp, .score. `conflicts` items expose .subject/.attribute/.options
    (.value/.record_id/.tier/.timestamp)/.likely_current_record_id/.why. `llm` is a
    callable(messages, schema) -> dict; defaults to pipeline.llm.structured.
    """
    llm = llm or _default_llm

    user_parts = [f"Question: {question}"]
    hist = _format_history(history)
    if hist:
        user_parts.append(f"Prior conversation (resolve follow-ups against it):\n{hist}")
    if conflicts:
        user_parts.append(f"Known conflicts:\n{_format_conflicts(conflicts)}")
    user_parts.append(f"Evidence:\n{_format_evidence(evidence)}")

    messages = [
        {"role": "system", "content": _SYSTEM},
        {"role": "user", "content": "\n\n".join(user_parts)},
    ]

    out = llm(messages, SCHEMA)

    if not isinstance(out, dict):
        return AnswerResult(question, answerable=False, claims=[], notes="")

    notes = out.get("notes") or ""
    if not out.get("answerable", False):
        return AnswerResult(question, answerable=False, claims=[], notes=notes)

    # Keep only claims that carry a citation with BOTH a real record_id and a non-empty
    # quote — never let an uncited or un-anchored claim reach the user. Tolerant of odd
    # LLM shapes (null lists, bare-string citations) so a malformed reply degrades to an
    # honest refusal instead of raising.
    claims = []
    for c in out.get("claims") or []:
        if not isinstance(c, dict):
            continue
        cits = [
            Citation(record_id=cit.get("record_id", ""), quote=cit.get("quote", ""))
            for cit in (c.get("citations") or [])
            if isinstance(cit, dict) and cit.get("quote") and cit.get("record_id")
        ]
        if cits:
            claims.append(Claim(text=c.get("text", ""), citations=cits))

    if not claims:
        return AnswerResult(question, answerable=False, claims=[], notes=notes)

    notes = _conflict_note(conflicts) if conflicts else notes
    return AnswerResult(question, answerable=True, claims=claims, notes=notes)
