"""Stage 3 — Entities: discover the people and companies in the corpus and resolve
their many surface forms into canonical entities.

Discovered from the corpus text ONLY (never the answer key). The guiding bias is to
UNDER-merge: a missed link degrades to an honest "I don't know" downstream, whereas a
false merge invents a fact. So merges happen only on strong evidence:

  (a) same name, different spelling/format -> fuzzy similarity (rapidfuzz), high bar;
  (b) an explicit rebrand statement in the text ("X is now Y", "formerly", "renamed");
and never for pairs the text explicitly says are DIFFERENT ("NOT the same", "different
company"). Genuinely ambiguous pairs go to a single LLM tiebreak that DEFAULTS to
no-merge — and none of the deterministic paths above need the network.
"""

import re
from collections import Counter

from rapidfuzz import fuzz

from . import llm
from .types import Entity, EntityGraph, EntityMention, _norm_name

# Tokens that mark a capitalized phrase as an organization (not a person).
ORG_SUFFIXES = {
    "Inc", "Inc.", "Ltd", "Ltd.", "LLC", "Corp", "Co", "Company",
    "Ventures", "Capital", "Partners", "Robotics", "Automation", "Bio",
    "Biosciences", "Bioscience", "Health", "Therapeutics", "AI", "Labs",
    "Technologies", "Technology", "Systems", "Networks", "Software",
    "Solutions", "Sciences", "Analytics", "Dynamics",
}

# Common leading words that would otherwise be mis-read as a person's first name.
_STOP_FIRST = {
    "Hi", "Hey", "Dear", "Best", "Kind", "Warm", "Regards", "Thanks", "Thank",
    "The", "We", "I", "On", "Re", "Subject", "From", "To", "Date", "Cc", "Bcc",
    "Hope", "Looking", "Let", "Just", "One", "Series", "Quick", "Early", "Our",
    "Reply", "Warmly", "Sincerely", "Cheers",
}

# A run of capitalized words on ONE line (companies + multi-word proper phrases).
_CAP_PHRASE_RE = re.compile(r"[A-Z][A-Za-z0-9&]*(?:[ \t]+[A-Z][A-Za-z0-9&]*)*")
# A titled person: "Dr. Priya Nair", "Ms. Jane Okafor".
_TITLED_RE = re.compile(r"\b(?:Dr|Mr|Mrs|Ms|Prof)\.?[ \t]+[A-Z][a-z]+(?:[ \t]+[A-Z][a-z]+)*")
# First + Last (each Capitalized-then-lowercase), for untitled people.
_FIRST_LAST_RE = re.compile(r"\b[A-Z][a-z]+[ \t]+[A-Z][a-z]+\b")

# Rebrand statements -> (old_name, new_name).
_REBRAND_RE = [
    re.compile(r"([A-Z][\w&.\-]*(?:\s+[A-Z][\w&.\-]*)*)\s+is\s+now\s+"
               r"\*{0,2}([A-Z][\w&.\-]*(?:\s+[A-Z][\w&.\-]*)*)"),
    re.compile(r"([A-Z][\w&.\-]*(?:\s+[A-Z][\w&.\-]*)*)\s+(?:has\s+)?"
               r"(?:been\s+)?rebranded\s+(?:to|as)\s+"
               r"\*{0,2}([A-Z][\w&.\-]*(?:\s+[A-Z][\w&.\-]*)*)"),
    re.compile(r"([A-Z][\w&.\-]*(?:\s+[A-Z][\w&.\-]*)*)\s+renamed\s+(?:to|as)\s+"
               r"\*{0,2}([A-Z][\w&.\-]*(?:\s+[A-Z][\w&.\-]*)*)"),
]
# "New (formerly Old)" / "New, formerly known as Old" -> (new, old); flipped below.
_FORMERLY_RE = re.compile(
    r"([A-Z][\w&.\-]*(?:\s+[A-Z][\w&.\-]*)*)\s*[,(]?\s*formerly\s+"
    r"(?:known\s+as\s+)?([A-Z][\w&.\-]*(?:\s+[A-Z][\w&.\-]*)*)")

# Text that says two co-mentioned names are NOT the same entity.
_DISAMBIG_RE = re.compile(
    r"not the same|different compan|name collision|two different|different founder",
    re.I)

# Fuzzy bands (token_set_ratio). >=HIGH auto-merges spelling variants; the [AMB,HIGH)
# band is genuinely ambiguous -> LLM tiebreak; below AMB is left unmerged.
_FUZZY_HIGH = 90
_FUZZY_AMB = 82


def _is_org(phrase: str) -> bool:
    return any(t.strip(".,") in ORG_SUFFIXES for t in phrase.split())


def _extract_mentions(rec) -> list:
    """Heuristic candidate mentions in one record: org phrases, titled people, and
    First+Last names. Over-generation is fine — canonicalization + the under-merge
    bias keep it honest."""
    text, out, spans = rec.raw_text, [], []

    def add(surface, start, end, kind):
        out.append(EntityMention(rec.record_id, surface, start, end, kind))
        spans.append((start, end))

    for m in _CAP_PHRASE_RE.finditer(text):
        if _is_org(m.group(0)):
            add(m.group(0), m.start(), m.end(), "company")
    for m in _TITLED_RE.finditer(text):
        add(m.group(0), m.start(), m.end(), "person")
    for m in _FIRST_LAST_RE.finditer(text):
        phrase = m.group(0)
        if phrase.split()[0] in _STOP_FIRST or _is_org(phrase):
            continue
        # skip if already inside a titled/org span at the same place
        if any(s <= m.start() < e for s, e in spans):
            continue
        add(phrase, m.start(), m.end(), "person")
    return out


def _rebrand_pairs(text: str):
    """Yield (old_surface, new_surface) rebrand links stated in the text."""
    for rx in _REBRAND_RE:
        for m in rx.finditer(text):
            yield m.group(1).strip(), m.group(2).strip()
    for m in _FORMERLY_RE.finditer(text):
        yield m.group(2).strip(), m.group(1).strip()   # (old, new)


def _llm_tiebreak(a: str, b: str, context: str) -> bool:
    """DEFAULT tiebreak for a genuinely ambiguous pair. Returns True only if the model
    is confident the two names are the same entity; defaults to no-merge otherwise.
    A separate, mockable seam — the deterministic paths never call it."""
    schema = {"same_entity": "boolean", "reason": "string"}
    reply = llm.structured(
        [{"role": "system",
          "content": "You decide if two names refer to the SAME real-world entity. "
                     "Only answer true if the evidence clearly supports it; when "
                     "uncertain, answer false."},
         {"role": "user",
          "content": f"Name A: {a}\nName B: {b}\nContext:\n{context}"}],
        schema)
    return bool(reply.get("same_entity"))


def resolve_entities(records: list, *, tiebreak=None) -> EntityGraph:
    """Resolve every NormalizedRecord's mentions into an EntityGraph.

    `tiebreak(name_a, name_b, context) -> bool` decides the small set of genuinely
    ambiguous fuzzy pairs; it defaults to a single LLM call and is injectable so tests
    stay offline. All other paths (grouping, rebrand links, disambiguation blocks) are
    deterministic and need no network.
    """
    if tiebreak is None:
        tiebreak = _llm_tiebreak

    mentions = [m for rec in records for m in _extract_mentions(rec)]

    # Group mentions by normalized key -> one candidate entity per key.
    groups: dict[str, dict] = {}
    for m in mentions:
        key = _norm_name(m.surface_form)
        if not key:
            continue
        g = groups.setdefault(key, {"mentions": [], "kinds": Counter(),
                                    "surfaces": Counter()})
        g["mentions"].append(m)
        g["kinds"][m.kind] += 1
        g["surfaces"][m.surface_form] += 1

    parent = {k: k for k in groups}

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    # Pairs the text says are DIFFERENT: never merge these (bias to under-merge).
    forbidden, notes = set(), {}
    for rec in records:
        if not _DISAMBIG_RE.search(rec.raw_text):
            continue
        present = sorted({_norm_name(m.surface_form) for m in mentions
                          if m.record_id == rec.record_id} & set(groups))
        for i, a in enumerate(present):
            for b in present[i + 1:]:
                forbidden.add(frozenset((a, b)))

    def union(a, b, why):
        ra, rb = find(a), find(b)
        if ra == rb or frozenset((a, b)) in forbidden:
            return
        parent[ra] = rb
        notes.setdefault(rb, []).append(why)

    former_keys = set()

    # (b) Rebrand links: explicit, string-dissimilar merges.
    for rec in records:
        for old, new in _rebrand_pairs(rec.raw_text):
            ok, nk = _norm_name(old), _norm_name(new)
            if ok in groups and nk in groups and ok != nk:
                former_keys.add(ok)
                union(ok, nk, f"rebrand '{old} -> {new}' ({rec.record_id})")

    # (a) Fuzzy: spelling/format variants of the same name; ambiguous -> tiebreak.
    keys = list(groups)
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            if frozenset((a, b)) in forbidden or find(a) == find(b):
                continue
            if groups[a]["kinds"].most_common(1)[0][0] != \
               groups[b]["kinds"].most_common(1)[0][0]:
                continue
            # token_sort_ratio (not token_set) so a subset like "nimbus robotics"
            # vs "company overview nimbus robotics" scores LOW -> no accidental merge.
            score = fuzz.token_sort_ratio(a, b)
            if score >= _FUZZY_HIGH:
                union(a, b, f"fuzzy match {int(score)} ('{a}' ~ '{b}')")
            elif score >= _FUZZY_AMB:
                ctx = "\n".join(m.surface_form for k in (a, b)
                                for m in groups[k]["mentions"][:3])
                if tiebreak(a, b, ctx):
                    union(a, b, f"llm tiebreak merged '{a}' ~ '{b}'")

    # Build entities from the union-find components.
    comps: dict[str, list] = {}
    for k in groups:
        comps.setdefault(find(k), []).append(k)

    entities = []
    for root, ks in comps.items():
        all_mentions = [m for k in ks for m in groups[k]["mentions"]]
        kinds = sum((groups[k]["kinds"] for k in ks), Counter())
        kind = kinds.most_common(1)[0][0]
        current = [k for k in ks if k not in former_keys] or ks
        formers = [k for k in ks if k in former_keys]
        canonical = _best_display(current, groups)
        aliases = sorted({s for k in current for s in groups[k]["surfaces"]})
        former_names = sorted({s for k in formers for s in groups[k]["surfaces"]})
        why = notes.get(root)
        evidence = "; ".join(why) if why else (
            f"{len(all_mentions)} mention(s) across "
            f"{len({m.record_id for m in all_mentions})} record(s)")
        entities.append(Entity(canonical, kind, aliases, former_names,
                               all_mentions, evidence))
    return EntityGraph(entities)


def _best_display(keys, groups) -> str:
    """Pick the clearest surface form to show: most frequent, then longest."""
    surfaces = sum((groups[k]["surfaces"] for k in keys), Counter())
    return max(surfaces, key=lambda s: (surfaces[s], len(s)))
