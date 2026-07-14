"""Render each RecordSpec into a source document via the LLM, with a provenance manifest.

Run: python -m corpusgen.generate

The model controls only wording, tone, and format-appropriate messiness. Every fact it
states must come from the spec's `facts` list -- it invents nothing factual.
"""

import hashlib
import json
from datetime import date, datetime, timezone
from pathlib import Path

from . import llm
from .spec import EMAILS, EXT_BY_SOURCE, RECORDS, RecordSpec

CORPUS_DIR = Path(__file__).resolve().parent.parent / "data" / "corpus"
MANIFEST = CORPUS_DIR / "_manifest.jsonl"

SYSTEM = (
    "You generate ONE synthetic source document for a VC's internal deal-data corpus. "
    "Our firm is Meridian (a VC); its team members here are Dan and Alex. "
    "You write ONLY the natural-language surface of the record in its native format. "
    "You must state EVERY fact in the provided list, and you must NOT add, infer, or invent "
    "any fact beyond that list (no made-up numbers, dates, names, metrics, or quotes). "
    "Wording, tone, ordering, and format-appropriate messiness are yours to choose. "
    "Output only the raw document text -- no preamble, no code fences, no commentary."
)


def _addr(name: str) -> str:
    return f"{name} <{EMAILS[name]}>"


def email_header_block(rec: RecordSpec) -> str:
    """Deterministic From/To/Date/Subject headers, templated from the spec (not the LLM)."""
    d = date.fromisoformat(rec.date)
    date_str = d.strftime("%B ") + str(d.day) + d.strftime(", %Y")
    return (
        f"From: {_addr(rec.email_from)}\n"
        f"To: {', '.join(_addr(n) for n in rec.email_to)}\n"
        f"Date: {date_str}\n"
        f"Subject: {rec.subject}\n"
    )


def build_user_prompt(rec: RecordSpec) -> str:
    facts = "\n".join(f"- {f}" for f in rec.facts)
    prompt = (
        f"Source type: {rec.source_type}\n"
        f"Date: {rec.date}\n"
        f"Participants / sender: {rec.who}\n\n"
        f"FACTS you must include (and nothing factual beyond these):\n{facts}\n\n"
        f"Format & style: {rec.style}\n\n"
    )
    if rec.source_type == "email":
        pinned = "\n".join(f"- {n}: {EMAILS[n]}" for n in (rec.email_from, *rec.email_to))
        prompt += (
            "The From/To/Date/Subject headers are already set for this email; do NOT write "
            "them. Write only the body (greeting, content, sign-off). If you write any email "
            "address anywhere -- including inside a forwarded or quoted reply chain -- use "
            "ONLY these exact addresses; invent no other address or domain:\n"
            f"{pinned}\n\n"
        )
    return prompt + "Write the document now."


def main() -> None:
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    lines = []
    for rec in RECORDS:  # RECORDS is authored in deterministic order
        user = build_user_prompt(rec)
        text = llm.render(SYSTEM, user)
        if rec.source_type == "email":
            text = email_header_block(rec) + "\n" + text

        ext = EXT_BY_SOURCE[rec.source_type]
        (CORPUS_DIR / f"{rec.record_id}.{ext}").write_text(text + "\n")

        lines.append(json.dumps({
            "record_id": rec.record_id,
            "source_type": rec.source_type,
            "spec_id": rec.spec_id,
            "model": llm.MODEL,
            "prompt_sha256": hashlib.sha256(user.encode()).hexdigest(),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }))
        print(f"  wrote {rec.record_id}.{ext}  ({rec.source_type})")

    MANIFEST.write_text("\n".join(lines) + "\n")
    print(f"Done: {len(RECORDS)} records -> {CORPUS_DIR}")


if __name__ == "__main__":
    main()
