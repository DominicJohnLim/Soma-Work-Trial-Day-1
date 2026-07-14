"""Stage 2 — Normalize: reshape each messy raw record into one common, addressable
form WITHOUT editing its text.

`raw_text` is kept byte-for-byte verbatim; everything else (units, timestamps,
authors, tier) is annotation layered on top. Every `Unit.text` is an exact slice of
`raw_text` — the invariant `raw_text[u.char_start:u.char_end] == u.text` holds by
construction, because every unit is built by slicing `raw_text` (never re-typed).

Intake is TEXT-IN (adapter option A). `_decode_container` is the single, deliberate
seam where a real `.eml` MIME / HTML-strip / `.json`-export decoder would plug in. We
do NOT build those decoders here — every source already arrives as text, so for now we
just read the file. That is a documented cut, not an oversight.

A parser registry keyed by `source_type` slices each format into units. Any unknown or
new source_type falls back to the generic paragraph parser, so normalization never
crashes on a format we didn't anticipate.
"""

import glob
import json
import os
import re
from typing import NamedTuple

from .types import NormalizedRecord, Unit

# --- reliability tier: DERIVED from source_type only, never from any answer key ---
# A(best) .. E(worst). Unknown source_types default to "C" (see tier_for).
TIER_BY_SOURCE: dict[str, str] = {
    "email": "A", "investmentmemo": "A", "termsheet": "A",
    "dealnote": "B", "founderupdate": "B", "crmnote": "B",
    "boardupdate": "B", "pressrelease": "B",
    "calltranscript": "C", "slack": "C", "partnermeeting": "C", "referencecall": "C",
    "whatsapp": "D", "sms": "D",
    # the live corpus tags LinkedIn DMs as "linkedindm"; keep both to be safe.
    "linkedin": "D", "linkedindm": "D", "calendarinvite": "D",
    "voicememo": "E",
}


def tier_for(source_type: str) -> str:
    """Reliability tier for a source_type; unknown -> 'C' (a middling default)."""
    return TIER_BY_SOURCE.get(source_type, "C")


# --- text offset helpers (all spans are [start, end) into raw_text) ---

class _Span(NamedTuple):
    """A unit-to-be: a char range plus its annotations. Text is sliced later."""
    kind: str
    start: int
    end: int
    author: str = ""
    timestamp: str = ""
    ts_confidence: str = ""


def _line_spans(text, start=0, end=None):
    """Yield (lstart, lend) per line in [start,end), excluding the trailing newline.
    A blank line is an empty span (lstart == lend)."""
    end = len(text) if end is None else end
    out, i = [], start
    while i < end:
        j = text.find("\n", i, end)
        if j == -1:
            out.append((i, end))
            break
        out.append((i, j))
        i = j + 1
    return out


def _block_spans(text, start=0, end=None):
    """Blank-line-separated blocks (maximal runs of non-blank lines) in [start,end).
    Block end is the end of its last non-blank line (no trailing newline/blank)."""
    blocks, cur = [], None
    for ls, le in _line_spans(text, start, end):
        if text[ls:le].strip() == "":
            if cur:
                blocks.append(tuple(cur))
                cur = None
        elif cur is None:
            cur = [ls, le]
        else:
            cur[1] = le
    if cur:
        blocks.append(tuple(cur))
    return blocks


def _rstrip_span(text, start, end):
    """Trim trailing whitespace off a span so we never cite trailing newlines."""
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


# --- timestamp helpers (ISO-8601; return "" rather than fabricate) ---

_MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun",
     "jul", "aug", "sep", "oct", "nov", "dec"], start=1)}


def _iso_dt(y, mo, d, H, M):
    return f"{int(y):04d}-{int(mo):02d}-{int(d):02d}T{int(H):02d}:{int(M):02d}"


def _iso_email_date(val):
    """'January 15, 2024' / 'May 15, 2024' -> '2024-01-15'; '' if unparseable."""
    m = re.match(r"\s*([A-Za-z]+)\s+(\d{1,2}),\s*(\d{4})", val)
    if m and m.group(1)[:3].lower() in _MONTHS:
        mo = _MONTHS[m.group(1)[:3].lower()]
        return f"{int(m.group(3)):04d}-{mo:02d}-{int(m.group(2)):02d}"
    return ""


# --- email helpers ---

def _email_display(val):
    """'Jane Okafor <jane@x.com>' -> 'Jane Okafor'; falls back to the whole value."""
    return (val.split("<", 1)[0].strip() or val.strip())


_SIGNOFF_RE = re.compile(
    r"^(Best regards|Kind regards|Warm regards|Best|Regards|Thanks|Thank you|"
    r"Cheers|Sincerely|Warmly)[,.!]?\s*$", re.I)
_HEADER_RE = re.compile(r"^(From|To|Cc|Bcc|Date|Reply-To|Subject):", re.I)


def _is_quote_line(s):
    """A line that starts a quoted reply / forwarded block."""
    return (s.lstrip().startswith(">")
            or bool(re.match(r"On .+wrote:\s*$", s.strip()))
            or "Forwarded message" in s)


def _parse_email(raw):
    spans, meta = [], {}
    lines = _line_spans(raw)

    # Leading contiguous header lines. (Forwarded blocks have their own From:/Date:
    # lines later — those fall into the quote region below, not here.)
    i = 0
    while i < len(lines):
        ls, le = lines[i]
        s = raw[ls:le]
        if not _HEADER_RE.match(s):
            break
        spans.append(_Span("header", ls, le))
        key, _, val = s.partition(":")
        key, val = key.strip().lower(), val.strip()
        if key == "from":
            meta["author"] = _email_display(val)
        elif key in ("to", "cc"):
            meta.setdefault("participants", []).append(_email_display(val))
        elif key == "subject":
            meta["subject"] = val
        elif key == "date":
            iso = _iso_email_date(val)
            if iso:
                meta["timestamp"], meta["ts_confidence"] = iso, "high"
        i += 1

    body_start = lines[i][0] if i < len(lines) else len(raw)

    # First quote trigger splits actual message from the quoted/forwarded tail.
    quote_start = len(raw)
    for ls, le in lines[i:]:
        if _is_quote_line(raw[ls:le]):
            quote_start = ls
            break

    # Message region: body paragraphs, with a trailing signature block if present
    # (the first block whose first line is a sign-off, e.g. "Best," / "Thanks,").
    msg_blocks = _block_spans(raw, body_start, quote_start)

    def _first_line(bs, be):
        nl = raw.find("\n", bs, be)
        return raw[bs:(nl if nl != -1 else be)]

    sig_idx = next((k for k, (bs, be) in enumerate(msg_blocks)
                    if _SIGNOFF_RE.match(_first_line(bs, be))), None)
    for k, (bs, be) in enumerate(msg_blocks):
        if sig_idx is not None and k >= sig_idx:
            break
        spans.append(_Span("body", bs, be))
    if sig_idx is not None:
        spans.append(_Span("signature", msg_blocks[sig_idx][0], msg_blocks[-1][1]))

    # Quote region: keep every quoted/forwarded block as an addressable quote unit
    # (downstream may down-weight, but we never delete).
    for bs, be in _block_spans(raw, quote_start, len(raw)):
        spans.append(_Span("quote", bs, be))
    return spans, meta


# --- whatsapp (both timestamp shapes) ---

_WA_INLINE = re.compile(
    r"^\[(\d{1,2})/(\d{1,2})/(\d{4}),\s*(\d{1,2}):(\d{2})\]\s*([^:]+):\s*(.*)$")
_WA_SPLIT_TS = re.compile(r"^(\d{1,2})\s+([A-Za-z]{3})\s+(\d{4}),\s*(\d{1,2}):(\d{2})$")


def _parse_whatsapp(raw):
    # dd/mm assumption for the numeric inline shape — noted here and in the report.
    spans, lines = [], _line_spans(raw)
    i = 0
    while i < len(lines):
        ls, le = lines[i]
        s = raw[ls:le]
        m = _WA_INLINE.match(s)
        if m:  # inline: message content is group 7 (offset into the line)
            ts = _iso_dt(m.group(3), m.group(2), m.group(1), m.group(4), m.group(5))
            spans.append(_Span("message", ls + m.start(7), le,
                               author=m.group(6).strip(), timestamp=ts,
                               ts_confidence="med"))
            i += 1
            continue
        if s.strip() == "":
            i += 1
            continue
        # split shape: <Sender> / <dd Mon yyyy, hh:mm> / <message lines...>
        if i + 1 < len(lines):
            s2 = raw[lines[i + 1][0]:lines[i + 1][1]].strip()
            mt = _WA_SPLIT_TS.match(s2)
            if mt and s2.startswith(mt.group(0)):
                mo = _MONTHS.get(mt.group(2)[:3].lower(), 0)
                ts = _iso_dt(mt.group(3), mo, mt.group(1), mt.group(4), mt.group(5)) if mo else ""
                j, mstart, mend = i + 2, None, None
                while j < len(lines) and raw[lines[j][0]:lines[j][1]].strip() != "":
                    if mstart is None:
                        mstart = lines[j][0]
                    mend = lines[j][1]
                    j += 1
                if mstart is not None:
                    spans.append(_Span("message", mstart, mend, author=s.strip(),
                                       timestamp=ts, ts_confidence="med"))
                i = j
                continue
        # anything else: keep the line as a bare message (no metadata) rather than drop it
        spans.append(_Span("message", ls, le))
        i += 1
    return spans, {}


# --- sms ---

def _parse_sms(raw):
    # Short, context-poor; usually no timestamp -> leave ts empty (never fabricate).
    return [_Span("message", bs, be) for bs, be in _block_spans(raw)], {}


# --- slack ---

_SLACK_CHAN = re.compile(r"^\*\*(#.+?)\*\*\s*$")
_SLACK_MSG = re.compile(r"^\*\*(.+?)\*\*\s+(\d{1,2}:\d{2}\s*[AP]M)\s*$")


def _parse_slack(raw):
    spans, meta, lines = [], {}, _line_spans(raw)
    i = 0
    while i < len(lines):
        ls, le = lines[i]
        s = raw[ls:le]
        if _SLACK_CHAN.match(s):
            spans.append(_Span("header", ls, le))
            i += 1
            continue
        m = _SLACK_MSG.match(s)
        if m:
            # Slack stamps time-of-day only (no date) — we do NOT fabricate a date,
            # so timestamp stays "" while author is captured.
            author = m.group(1).strip()
            meta.setdefault("participants", [])
            if author not in meta["participants"]:
                meta["participants"].append(author)
            j, cstart, cend = i + 1, None, None
            while (j < len(lines) and raw[lines[j][0]:lines[j][1]].strip() != ""
                   and not _SLACK_MSG.match(raw[lines[j][0]:lines[j][1]])
                   and not _SLACK_CHAN.match(raw[lines[j][0]:lines[j][1]])):
                if cstart is None:
                    cstart = lines[j][0]
                cend = lines[j][1]
                j += 1
            if cstart is not None:
                spans.append(_Span("message", cstart, cend, author=author))
            i = j
            continue
        i += 1
    return spans, meta


# --- voicememo ---

def _sentence_spans(text, start, end):
    """Split run-on text into sentence-ish spans on . ! ? boundaries. Text with no
    such punctuation (typical of raw ASR) yields ONE span — a conservative miss, not
    a corruption."""
    out, seg = [], None
    for k in range(start, end):
        c = text[k]
        if not c.isspace() and seg is None:
            seg = k
        if c in ".!?" and seg is not None:
            out.append((seg, k + 1))
            seg = None
    if seg is not None:
        out.append(_rstrip_span(text, seg, end))
    return out


def _parse_voicememo(raw):
    # Audio-derived: no timestamps (ts_confidence low across the board).
    return ([_Span("utterance", bs, be, ts_confidence="low")
             for bs, be in _sentence_spans(raw, 0, len(raw))], {})


# --- call / meeting transcript ---

_CT_TURN = re.compile(r"^\[(\d{2}:\d{2}:\d{2})\]\s*([^:]+):\s*(.*)$")


def _parse_calltranscript(raw):
    spans, meta, lines = [], {}, _line_spans(raw)
    first_turn = next((k for k, (ls, le) in enumerate(lines)
                       if _CT_TURN.match(raw[ls:le])), len(lines))
    # Pre-turn header block: Date / Participants / title lines (skip blanks and '---').
    for ls, le in lines[:first_turn]:
        s = raw[ls:le]
        if s.strip() == "" or set(s.strip()) <= {"-"}:
            continue
        spans.append(_Span("header", ls, le))
        md = re.match(r"^Date:\s*(.+)$", s, re.I)
        mp = re.match(r"^Participants:\s*(.+)$", s, re.I)
        if md:
            iso = _iso_email_date(md.group(1))
            if iso:
                meta["timestamp"], meta["ts_confidence"] = iso, "high"
        elif mp:
            meta["participants"] = [p.strip() for p in mp.group(1).split(",")]
    # One turn unit per timestamped line; keep [inaudible] verbatim in the slice.
    # The [hh:mm:ss] is elapsed offset (not wall-clock), so per-turn timestamp stays "".
    for ls, le in lines[first_turn:]:
        m = _CT_TURN.match(raw[ls:le])
        if m:
            spans.append(_Span("turn", ls + m.start(3), le, author=m.group(2).strip()))
    return spans, meta


# --- crmnote ---

_CRM_FIELD = re.compile(r"^[A-Z][A-Z ]*[A-Z]:\s*\S")


def _parse_crmnote(raw):
    return ([_Span("field", ls, le) for ls, le in _line_spans(raw)
             if _CRM_FIELD.match(raw[ls:le])], {})


# --- generic prose / fallback (also handles unknown source_types) ---

def _parse_prose(raw):
    """Split markdown/prose into paragraph (blank-line) blocks as body units.
    This is the generic fallback: any unknown source_type routes here."""
    return [_Span("body", bs, be) for bs, be in _block_spans(raw)], {}


# Parser registry keyed by source_type. Prose formats share _parse_prose; anything
# absent here falls back to _parse_prose too (see normalize_record).
PARSERS = {
    "email": _parse_email,
    "whatsapp": _parse_whatsapp,
    "sms": _parse_sms,
    "slack": _parse_slack,
    "voicememo": _parse_voicememo,
    "calltranscript": _parse_calltranscript,
    "crmnote": _parse_crmnote,
    "dealnote": _parse_prose,
    "founderupdate": _parse_prose,
    "investmentmemo": _parse_prose,
    "boardupdate": _parse_prose,
    "pressrelease": _parse_prose,
    "termsheet": _parse_prose,
    "partnermeeting": _parse_prose,
    "referencecall": _parse_prose,
}


def _decode_container(path: str) -> str:
    """Adapter seam (intake option A: text-in).

    A real intake would branch on extension/MIME HERE — decode `.eml` MIME parts,
    strip HTML to text, parse `.json` chat exports — and return plain text. We
    deliberately do NOT build those decoders yet (documented cut in the module
    docstring); every source already arrives as text, so we just read the file. This
    is the single place a real decoder plugs in.
    """
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def normalize_record(path: str, source_type: str, record_id: str) -> NormalizedRecord:
    """Normalize one raw record into a NormalizedRecord. Never edits the text: every
    Unit.text is a verbatim slice of raw_text."""
    raw = _decode_container(path)
    parser = PARSERS.get(source_type, _parse_prose)  # unknown -> generic fallback
    spans, meta = parser(raw)
    units = [
        Unit(unit_id=f"u{k}", kind=sp.kind, text=raw[sp.start:sp.end],
             char_start=sp.start, char_end=sp.end, author=sp.author,
             timestamp=sp.timestamp, ts_confidence=sp.ts_confidence)
        for k, sp in enumerate(spans, start=1)
    ]
    return NormalizedRecord(
        record_id=record_id, source_type=source_type, path=path, raw_text=raw,
        reliability_tier=tier_for(source_type),
        author=meta.get("author", ""), participants=meta.get("participants", []),
        timestamp=meta.get("timestamp", ""), ts_confidence=meta.get("ts_confidence", ""),
        subject=meta.get("subject", ""), units=units)


def _resolve_path(corpus_dir, entry):
    """Locate a record's file: prefer an explicit manifest 'path', else glob
    <corpus_dir>/<record_id>.* (the manifest doesn't record the extension)."""
    p = entry.get("path")
    if p:
        return p if os.path.isabs(p) else os.path.join(corpus_dir, p)
    hits = sorted(glob.glob(os.path.join(corpus_dir, glob.escape(entry["record_id"]) + ".*")))
    return hits[0] if hits else os.path.join(corpus_dir, entry["record_id"])


def normalize_corpus(corpus_dir: str, manifest_path: str) -> list[NormalizedRecord]:
    """Normalize every record listed in _manifest.jsonl. Tolerant of missing files
    (a record whose file can't be found is skipped, not fatal)."""
    out = []
    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            path = _resolve_path(corpus_dir, entry)
            if not os.path.exists(path):
                continue
            out.append(normalize_record(path, entry["source_type"], entry["record_id"]))
    return out
