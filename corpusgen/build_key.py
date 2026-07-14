"""Derive data/answer_key.json deterministically from spec.py. No LLM.

Run: python -m corpusgen.build_key
"""

import json
from dataclasses import asdict
from pathlib import Path

from .spec import CONFLICTS, ENTITIES, FACTS, GOLD_QUESTIONS

OUT = Path(__file__).resolve().parent.parent / "data" / "answer_key.json"


def build_key_dict() -> dict:
    """The answer key, derived from spec.py alone. Shared by main() and the checker."""
    return {
        "entities": [
            {
                "canonical": e.canonical,
                "type": e.type,
                "aliases": e.aliases,
                "former_names": e.former_names,
            }
            for e in ENTITIES
        ],
        "facts": [asdict(f) for f in FACTS],
        "conflicts": [asdict(c) for c in CONFLICTS],
        "gold_questions": [asdict(q) for q in GOLD_QUESTIONS],
    }


def main() -> None:
    key = build_key_dict()
    OUT.write_text(json.dumps(key, indent=2) + "\n")
    print(
        f"Wrote {OUT} "
        f"({len(key['entities'])} entities, {len(key['facts'])} facts, "
        f"{len(key['conflicts'])} conflicts, {len(key['gold_questions'])} gold questions)"
    )


if __name__ == "__main__":
    main()
