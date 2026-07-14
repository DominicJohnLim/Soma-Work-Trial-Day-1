"""Automated consistency checker for the corpus generation layer.

Run: python -m corpusgen.check   (exit 0 if every invariant holds, non-zero otherwise)

Loads spec.py + the generated corpus + answer_key.json and FAILS with clear messages if any
generation invariant is violated. Also invoked by qa/test_corpus_integrity.py so CI can gate on it.
"""

import json
import re
import sys
from pathlib import Path

from .build_key import OUT as ANSWER_KEY_PATH, build_key_dict
from .spec import CONFLICTS, EMAILS, EXT_BY_SOURCE, FACTS, GOLD_QUESTIONS, RECORDS

CORPUS_DIR = Path(__file__).resolve().parent.parent / "data" / "corpus"
MANIFEST = CORPUS_DIR / "_manifest.jsonl"
TIERS = set("ABCDE")

# Per-topic forbidden patterns for the enumerated unanswerables (check 3). A violation is a
# `keyword` occurring within WINDOW chars of a `near` token, in a record that (if `scope` is set)
# also mentions the scoped company. This catches a leaked metric even if worded loosely.
WINDOW = 30
FORBIDDEN = [
    ("Nimbus burn rate / runway", [r"burn[\s\-]*rate", r"runway"], r"(\d|month)", None),
    # A stated CAC is a currency/metric value ($X, N%, $Nk/m) -- NOT a bare digit, so a chat
    # timestamp near the word "CAC" (the record deliberately *asks* about CAC) is not a leak.
    ("Helio CAC", [r"\bcac\b", r"customer acquisition cost"], r"(\$\s?\d|\d+\s*%|\d+\s?[km]\b)", None),
    ("Quorum valuation", [r"post-?money", r"pre-?money", r"valuation", r"valued at"], r"\$\s?\d", ["quorum"]),
    ("Tessera valuation", [r"post-?money", r"pre-?money", r"valuation", r"valued at"], r"\$\s?\d", ["tessera"]),
    ("Kestrel ARR / revenue", [r"\barr\b", r"annual recurring revenue", r"\brevenue\b"], r"\$\s?\d", ["kestrel"]),
    ("Helio churn", [r"\bchurn\b"], r"(\d|%)", ["helio"]),
]

# Derived multi-hop totals: the summed value must NOT appear verbatim in any single supporting
# record (otherwise the hop is fake). Maps fact_id -> regex that would indicate the stated total.
DERIVED_TOTALS = {
    "F26": r"160\s*(total\s*)?clinics",
    "F65": r"16\s*(total\s*)?customers",
}

ADDR_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")


def _path(rec) -> Path:
    return CORPUS_DIR / f"{rec.record_id}.{EXT_BY_SOURCE[rec.source_type]}"


def main() -> int:
    errors: list[str] = []
    rec_by_id = {r.record_id: r for r in RECORDS}
    spec_ids = [r.record_id for r in RECORDS]
    valid_ids = set(spec_ids)

    # Cache lowercased record text once; report missing files here so later checks can rely on it.
    text: dict[str, str] = {}
    for rec in RECORDS:
        p = _path(rec)
        if not p.exists():
            errors.append(f"[1/2] missing generated file for record {rec.record_id} ({p.name})")
        else:
            text[rec.record_id] = p.read_text().lower()

    # 1. Every cited id (facts + gold questions) is a real record with a file on disk.
    def _check_ids(where: str, ids: list[str]) -> None:
        for rid in ids:
            if rid not in valid_ids:
                errors.append(f"[1] {where} cites unknown record id '{rid}'")
            elif rid not in text and rec_by_id.get(rid):
                errors.append(f"[1] {where} cites '{rid}' but its file is missing")

    for f in FACTS:
        _check_ids(f"fact {f.id}", f.supporting_record_ids)
    for i, q in enumerate(GOLD_QUESTIONS):
        _check_ids(f"gold_question[{i}]", q.expected_support)

    # 2. Manifest coverage, unique ids, valid reliability tiers.
    if len(set(spec_ids)) != len(spec_ids):
        errors.append("[2] duplicate record_id(s) in RECORDS")
    for rec in RECORDS:
        if rec.reliability_tier not in TIERS:
            errors.append(f"[2] record {rec.record_id} has invalid tier '{rec.reliability_tier}'")
    for f in FACTS:
        if f.reliability_tier not in TIERS:
            errors.append(f"[2] fact {f.id} has invalid tier '{f.reliability_tier}'")

    if not MANIFEST.exists():
        errors.append("[2] manifest _manifest.jsonl is missing")
    else:
        manifest_ids = [json.loads(ln)["record_id"] for ln in MANIFEST.read_text().splitlines() if ln.strip()]
        if len(set(manifest_ids)) != len(manifest_ids):
            errors.append("[2] duplicate record_id(s) in manifest")
        for rid in spec_ids:
            if rid not in manifest_ids:
                errors.append(f"[2] record {rid} has no manifest line")
        for rid in manifest_ids:
            if rid not in valid_ids:
                errors.append(f"[2] manifest references unknown record '{rid}'")
    # Every corpus file (besides the manifest) maps to a spec record.
    for p in CORPUS_DIR.iterdir():
        if p.is_file() and p.name != MANIFEST.name and p.stem not in valid_ids:
            errors.append(f"[2] orphan corpus file with no spec record: {p.name}")

    # 3. Unanswerables: empty support + forbidden metric must not leak into any record.
    for i, q in enumerate(GOLD_QUESTIONS):
        if q.unanswerable and q.expected_support:
            errors.append(f"[3] unanswerable gold_question[{i}] has non-empty expected_support")
    for rid, body in text.items():
        for label, keywords, near, scope in FORBIDDEN:
            if scope and not any(s in body for s in scope):
                continue
            for kw in keywords:
                for m in re.finditer(kw, body):
                    window = body[max(0, m.start() - WINDOW): m.end() + WINDOW]
                    if re.search(near, window):
                        errors.append(
                            f"[3] forbidden '{label}' leak in {rid}: "
                            f"...{window.strip()}...")

    # 4. Derived multi-hop totals are not stated verbatim in any single supporting record.
    facts_by_id = {f.id: f for f in FACTS}
    for fid, pat in DERIVED_TOTALS.items():
        f = facts_by_id.get(fid)
        if f is None:
            errors.append(f"[4] derived-total fact {fid} not found in spec")
            continue
        for rid in f.supporting_record_ids:
            if rid in text and re.search(pat, text[rid]):
                errors.append(
                    f"[4] derived total for {fid} is stated verbatim in single record {rid} "
                    f"(the multi-hop would be trivial)")

    # 5. Each conflict references >=2 real facts, same subject+attribute, different values.
    for c in CONFLICTS:
        cfacts = [facts_by_id.get(i) for i in c.fact_ids]
        if any(cf is None for cf in cfacts):
            errors.append(f"[5] conflict '{c.attribute}' references an unknown fact id")
            continue
        if len(cfacts) < 2:
            errors.append(f"[5] conflict '{c.attribute}' references fewer than 2 facts")
        if len({cf.subject for cf in cfacts}) != 1:
            errors.append(f"[5] conflict '{c.attribute}' facts do not share one subject")
        if len({cf.attribute for cf in cfacts}) != 1:
            errors.append(f"[5] conflict '{c.attribute}' facts do not share one attribute")
        if len({cf.value for cf in cfacts}) < 2:
            errors.append(f"[5] conflict '{c.attribute}' facts do not actually disagree")
        if c.likely_current not in c.fact_ids:
            errors.append(f"[5] conflict '{c.attribute}' likely_current is not one of its facts")

    # 6. Email headers use only canonical addresses; no stray address anywhere (no contamination).
    allowed = {a.lower() for a in EMAILS.values()}
    for rec in RECORDS:
        body = text.get(rec.record_id, "")
        if rec.source_type == "email":
            for line in body.splitlines():
                if line.startswith("from:") or line.startswith("to:"):
                    for addr in ADDR_RE.findall(line):
                        if addr.lower() not in allowed:
                            errors.append(f"[6] email {rec.record_id} header has non-canonical address '{addr}'")
        for addr in ADDR_RE.findall(body):
            if addr.lower() not in allowed:
                errors.append(f"[6] record {rec.record_id} contains non-canonical address '{addr}'")

    # 7. answer_key.json is exactly what build_key derives from spec.py.
    if not ANSWER_KEY_PATH.exists():
        errors.append("[7] answer_key.json is missing (run: python -m corpusgen.build_key)")
    elif json.loads(ANSWER_KEY_PATH.read_text()) != build_key_dict():
        errors.append("[7] answer_key.json is stale vs spec.py (run: python -m corpusgen.build_key)")

    # --- report ---
    if errors:
        print(f"FAIL: {len(errors)} problem(s) found:")
        for e in errors:
            print(f"  - {e}")
        return 1
    print(
        f"PASS: {len(RECORDS)} records, {len(FACTS)} facts, {len(CONFLICTS)} conflicts, "
        f"{len(GOLD_QUESTIONS)} gold questions -- all 7 invariants hold.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
