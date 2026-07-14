"""Shared data contracts for the grounded-QA pipeline.

Deliberately small: only the structures that multiple stages (and the eval harness)
must agree on. The golden rule lives here in spirit -- every Citation resolves to a
raw character span in a record's verbatim text, never to a parsed interpretation.
"""

from dataclasses import dataclass, field


@dataclass
class Unit:
    """One atomic, addressable piece of a record: a chat message, a spoken
    utterance, a header line, a quoted-reply block, a CRM field, etc.

    `text` is a VERBATIM slice of the record's raw_text: raw_text[char_start:char_end]
    must equal text. That invariant is what makes span-level citation exact.
    """
    unit_id: str                  # unique within a record, e.g. "u3"
    kind: str                     # header|body|message|utterance|turn|quote|signature|field
    text: str
    char_start: int
    char_end: int
    author: str = ""
    timestamp: str = ""           # ISO-8601, or "" if none/unparseable (never fabricated)
    ts_confidence: str = ""       # high|med|low|""


@dataclass
class NormalizedRecord:
    """A raw record reshaped into one common, addressable form.

    raw_text is kept byte-for-byte verbatim (citations resolve into it); everything
    else is annotation layered on top. A bad parse can only make us MISS a fact, never
    change what a record says.
    """
    record_id: str                # legible id, e.g. "04_whatsapp_nimbus-seriesa-kickoff"
    source_type: str              # email|whatsapp|voicememo|...
    path: str
    raw_text: str
    reliability_tier: str         # A(best)..E(worst); DERIVED from source_type, never from the answer key
    author: str = ""
    participants: list = field(default_factory=list)
    timestamp: str = ""           # record-level ISO-8601 timestamp, or ""
    ts_confidence: str = ""       # high|med|low|""
    subject: str = ""
    units: list = field(default_factory=list)    # list[Unit]


@dataclass
class Citation:
    """A pointer to exactly where a claim is grounded in the corpus."""
    record_id: str
    unit_id: str = ""
    char_start: int = -1
    char_end: int = -1
    quote: str = ""               # the exact supporting text, for display + verification


@dataclass
class Claim:
    """One atomic statement in an answer, with the source(s) that support it.

    An answer is a list of these. A claim that reaches the user MUST carry at least
    one Citation whose text actually supports it -- the verifier stage enforces that.
    """
    text: str
    citations: list = field(default_factory=list)    # list[Citation]


@dataclass
class AnswerResult:
    """What the pipeline returns for a question.

    answerable=False is the honest "I don't know" path: no fabricated claims. `notes`
    carries things like a conflict explanation ("sources disagree; the likely-current
    figure is ...").
    """
    question: str
    answerable: bool = True
    claims: list = field(default_factory=list)       # list[Claim]
    notes: str = ""


# --- Stage 3 (entities) contract -------------------------------------------------

# Titles + org suffixes stripped when normalizing a name for comparison, so that
# "Dr. Priya Nair" and "Priya Nair", or "Nimbus Robotics, Inc." and "Nimbus Robotics",
# collapse to the same key. Single source of truth: entities.py imports this too.
_NAME_STRIP = {
    "dr", "mr", "mrs", "ms", "prof",
    "inc", "llc", "ltd", "corp", "co", "incorporated", "limited",
}


def _norm_name(name: str) -> str:
    """Lowercased comparison key for an entity name: drop titles/legal suffixes,
    commas and stray periods, collapse whitespace. Never fabricates — a purely
    lexical normalization used only for matching, never for display."""
    toks = [t for t in name.replace(",", " ").split()
            if t.strip(".").lower() not in _NAME_STRIP]
    return " ".join(toks).lower().strip(" .")


@dataclass
class EntityMention:
    """One place an entity's name literally appears in a record's raw_text."""
    record_id: str
    surface_form: str
    char_start: int
    char_end: int
    kind: str                     # company|person|firm


@dataclass
class Entity:
    """A resolved entity: one canonical name plus every surface form we merged into
    it, with `evidence` explaining WHY the merge was made (provenance)."""
    canonical: str
    type: str                     # company|person|firm
    aliases: list = field(default_factory=list)
    former_names: list = field(default_factory=list)      # e.g. a pre-rebrand name
    mentions: list = field(default_factory=list)          # list[EntityMention]
    evidence: str = ""


@dataclass
class EntityGraph:
    """The set of resolved entities, with name-resolution helpers used downstream
    (retrieval alias-scoping, etc.)."""
    entities: list = field(default_factory=list)          # list[Entity]

    def _match(self, name: str):
        key = _norm_name(name)
        if not key:
            return None
        for e in self.entities:
            if key in {_norm_name(n) for n in (e.canonical, *e.aliases, *e.former_names)}:
                return e
        # Fallback: a distinctive token that identifies ONE entity (e.g. "Nimbus" for
        # "Nimbus Robotics", or the former name "Cirrus") resolves to it. The heuristic
        # extractor over-generates noise groups that share a token (e.g. a stray "Nimbus
        # Robotics Announces"), so we resolve to a hit only when it is either the sole
        # match or CLEARLY DOMINANT by mention count (>= 3x the next). That picks the real
        # "Nimbus Robotics" (18 mentions) over 1-2 mention noise, while a genuinely
        # ambiguous token like "Priya" (12 vs 9 across two real people) stays unresolved —
        # preserving the under-merge bias.
        qtoks = set(key.split())
        hits = []
        for e in self.entities:
            toks = set()
            for n in (e.canonical, *e.aliases, *e.former_names):
                toks |= set(_norm_name(n).split())
            if qtoks and qtoks <= toks:
                hits.append(e)
        if not hits:
            return None
        if len(hits) == 1:
            return hits[0]
        hits.sort(key=lambda e: len(e.mentions), reverse=True)
        if len(hits[0].mentions) >= 3 * max(1, len(hits[1].mentions)):
            return hits[0]
        return None

    def resolve(self, name: str):
        """Map any surface form, alias or former name to its canonical; else None."""
        e = self._match(name)
        return e.canonical if e else None

    def records_for(self, canonical: str) -> set:
        """record_ids that mention the entity resolved from `canonical`."""
        e = self._match(canonical)
        return {m.record_id for m in e.mentions} if e else set()

    def aliases_of(self, canonical: str) -> set:
        """All known aliases (including former names) for the resolved entity."""
        e = self._match(canonical)
        return (set(e.aliases) | set(e.former_names)) if e else set()


# --- Stage 4 (timeline + conflict) contract --------------------------------------

@dataclass
class ConflictOption:
    """One source's value for a contested (subject, attribute) — always retained."""
    value: str
    record_id: str
    tier: str
    timestamp: str


@dataclass
class ConflictFinding:
    """The same (subject, attribute) asserted with different values across records.
    EVERY option is kept; `likely_current` is a heuristic label (recency first, tier
    as tiebreak), never a deletion of the losing sources."""
    subject: str
    attribute: str
    options: list                 # list[ConflictOption] — ALL sources, never pruned
    likely_current_record_id: str
    why: str


@dataclass
class TemporalState:
    """An attribute that legitimately changes over time (e.g. a company's CEO),
    chained into ordered intervals; the current value has end_iso = None."""
    subject: str
    attribute: str
    intervals: list               # [(value, start_iso, end_iso|None, record_id)]


@dataclass
class TimelineIndex:
    """Stage 4 output: records in time order, plus reconciled conflicts + temporal state."""
    records_sorted: list          # list[NormalizedRecord], time-ordered
    conflicts: list               # list[ConflictFinding]
    temporal: list                # list[TemporalState]


# --- Stage 5 (retrieve) contract -------------------------------------------------

@dataclass
class EvidenceChunk:
    """One retrieved unit plus the provenance a downstream stage needs to cite it."""
    record_id: str
    unit: Unit
    source_type: str
    tier: str
    timestamp: str
    score: float
