# Corpus — dataset card

Documents **where the corpus came from and why** (a submission requirement), and how it
is constructed so every record is auditable and defensible **in code**.

## Provenance: LLM-rendered around a deterministic spec

The corpus is **synthetic** and produced by a generator (`corpusgen/`), not scraped from
real deal flow, not hand-typed, and not free-form "ask a model for some records."

The core design separates **facts from prose**:

- **Facts live in code.** `corpusgen/spec.py` defines the universe deterministically —
  entities, their aliases, the timeline, every planted fact, every deliberate conflict,
  and each hard case. This is the single source of truth.
- **The LLM renders only the surface.** For each record, the generator asks the model to
  write natural-language text *in the target format* (email, WhatsApp, transcript, …)
  around the exact facts the spec requires, with format-appropriate messiness. The model
  chooses wording; it does **not** choose facts.
- **`answer_key.json` is derived from the spec**, not from the model — so it is correct by
  construction, and the evaluation harness scores against ground truth we authored, not
  ground truth we hope the model produced.

Why this beats the alternatives:

| Approach | Fact control | Ground-truth certainty | Realistic messiness | Reproducible/auditable |
|---|---|---|---|---|
| **Spec-driven LLM rendering (this corpus)** | Total (facts in code) | Perfect (key from spec) | High (LLM prose) | Yes (manifest) |
| Free-form LLM generation | Weak | Weak | High | Poor |
| Templated (Faker + rules) | Total | Perfect | Low (robotic) | Yes |

## Traceback: every record is provenance-logged

`data/corpus/_manifest.jsonl` records one line per generated file:

```
{ "record_id", "source_type", "spec_id", "model", "prompt_sha256", "created_at" }
```

So any record traces back to (a) the spec entry that defines its facts and (b) the exact
generation call that rendered it. Nothing rests on "the model wrote it."

## Reproducibility

```
python -m corpusgen.generate      # renders data/corpus/*  + _manifest.jsonl
python -m corpusgen.build_key     # derives data/answer_key.json from spec.py (no LLM)
python -m corpusgen.check         # fails loudly if any generation invariant is violated
```

The spec and the answer key are fully deterministic and need no model at all. The prose is
generated at **temperature 0**, which makes it stable but not byte-for-byte guaranteed across
API/model versions — so the **committed corpus in `data/corpus/` is the artifact of record**.
Every record is auditable via the manifest, which logs exactly `record_id, source_type,
spec_id, model, prompt_sha256, created_at`.

## Naming scheme — legible, citable filenames

Each record's id **is** its citation id and **is** its filename stem:

```
record_id = "{seq:02d}_{source_type}_{slug}"      filename = "{record_id}.{ext}"
```

so the filename says what the record IS. Examples:

- `01_email_okafor-cirrus-intro.md`
- `04_whatsapp_nimbus-seriesa-kickoff.txt`
- `17_slack_helio-cac-question.txt`
- `29_termsheet_nimbus-seriesa.md`

The zero-padded `seq` makes the corpus sortable; dates are intentionally **not** in id order.
The same `record_id` is what every `Fact`, `GoldQuestion`, `Conflict`, `_manifest.jsonl` line,
and `answer_key.json` citation resolves to — so a citation in the final product reads legibly.

## Format taxonomy

Real deal flow is broader than email + chat. **36 records across 17 formats** (email is only
~19%). Doc-like formats render as `.md`; raw text streams as `.txt`.

- **Email** — incl. a **forwarded thread** with nested quoting (`>`), to test reply-chain stripping.
- **WhatsApp / chat log** — terse, emoji, `[dd/mm/yyyy, hh:mm]` lines.
- **SMS** — short, context-poor.
- **Slack thread** — internal, threaded, informal.
- **Voice-memo transcript** — solo, ASR-noisy, disfluent.
- **Call / meeting transcript** — multi-speaker (Gong/Zoom-style), speaker labels, `[inaudible]`.
- **Founder investor update** — markdown newsletter, first-party, mildly promotional.
- **Quarterly board update** — structured CEO update (Highlights / Financials / Team / Asks).
- **Internal deal note** — our own call notes.
- **Partner-meeting notes** — internal Meridian partner-review bullets.
- **Reference-call notes** — internal write-up of a customer reference call.
- **Internal IC / investment memo** — formal internal synthesis.
- **Term-sheet excerpt** — formal labeled deal terms.
- **Press-release snippet** — promotional external announcement.
- **CRM / Affinity note** — semi-structured fields (Stage, Owner, Next step).
- **LinkedIn / X DM** — short inbound direct message.
- **Calendar invite** — Title / When / Attendees / agenda.

## Intake boundary: text-in

Everything is assumed to arrive **as text**. Audio (voice memos, call recordings) is
assumed already transcribed by an upstream ASR step we do **not** build — orthogonal
plumbing, not where grounding value lives. We instead **model ASR's downstream effects**:
audio-derived records are rendered with disfluencies, weak/absent timestamps, and speaker
ambiguity, and are assigned a **lower reliability tier**.

## The hard cases → encoded in the spec

| Hard case | How it's encoded |
|---|---|
| **Same entity, different names** | Cirrus Automation *rebrands to* Nimbus Robotics; early records use the old name |
| **Facts spread across records** | Nimbus Series A: amount, lead, valuation, close each in a different record/format |
| **Sources disagree (conflict #1)** | Nimbus round size: **$12M targeted** (early WhatsApp) vs **$9.5M closed** (later update) |
| **Sources disagree (conflict #2)** | Tessera Series B close: **September expected** (WhatsApp) vs **October closed** (board update) |
| **Multi-hop, 2 records** | Helio clinics: **120** (diligence) **+ 40** (MedTrust) = **160**, never stated in one record |
| **Multi-hop, 3 records** | Tessera customers: **8** enterprise **+ 5** mid-market **+ 3** SMB = **16**, spread across 3 records |
| **False-merge trap (companies)** | *Helios Bio* (different company) planted alongside *Helio Health* — must not merge |
| **False-merge trap (people)** | *Priya Shah* (Kestrel, ex-Plaid) vs *Dr. Priya Nair* (Helio, ex-Epic) — same first name, must not merge |
| **Temporal fact (role)** | Quorum CEO is Sam Adeyemi early, then Lena Fischer — "who's CEO?" depends on *when* |
| **Temporal fact (metric)** | Kestrel customers grow ~20 (Q2) → ~45 (Q4) — "how many?" depends on *when* |
| **Unanswerable (6)** | Nimbus burn rate, Helio CAC, Quorum valuation, Tessera valuation, Kestrel ARR, Helio churn — enumerated in `answer_key.json` |

Two new companies host the added cases: **Tessera** (vector-search / retrieval infra for
enterprise AI; founder Nadia Osei) and **Kestrel** (working-capital / supply-chain financing SaaS;
founder Priya Shah), each with their own people on their own email domains.

## Consistency checker — proving no critical generation errors

`python -m corpusgen.check` (and `qa/test_corpus_integrity.py`) fails, non-zero, if any invariant
breaks:

1. Every `Fact` / `GoldQuestion` citation resolves to a real generated record file.
2. Every record has a manifest line; ids are unique; every reliability tier is A–E.
3. Every `unanswerable` question has empty support **and** its forbidden metric does not leak into
   any record (per-topic pattern scans, e.g. no "burn rate"/"runway" next to a number).
4. Every derived multi-hop total (160 clinics, 16 customers) is **not** stated verbatim in any
   single supporting record — so the hop is real.
5. Every `Conflict` references ≥2 real facts with the same subject+attribute but different values.
6. Email `From:`/`To:` (and every address in any record) is a canonical address — no cross-entity
   domain contamination.
7. `answer_key.json` is exactly what `build_key.py` re-derives from `spec.py`.

## Limitations (stated honestly)

- Small scale and a single spec author's design — deliberate, for control; not
  representative of real-world volume or the full diversity of real messiness.
- Fictional entities; any resemblance to real companies is coincidental.
