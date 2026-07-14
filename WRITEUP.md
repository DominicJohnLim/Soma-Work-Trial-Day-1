# Grounded Q&A over Unstructured Deal Data — Write-up

## The reframe

The brief says retrieval is the easy part and faithfulness is the hard part, so I built
around that. The system answers questions over 36 messy deal records and attaches a real
source span to every claim, or it says "I don't know." An uncited answer is treated as worse
than no answer, because someone acts on it.

## Focus: what I went deep on, and why

Two things:

- **The Citation Verifier** — an independent check that every claim is actually supported by
  the source it cites.
- **The Evaluation harness** — a real measurement of citation accuracy, hallucination rate,
  and the verifier's effect.

Faithfulness is the thesis, the verifier is the mechanism that enforces it, and the eval is
what turns "it's faithful" into a number you can check. Everything else (entity resolution,
timeline, retrieval, drafting) is built to a solid bar and kept light on purpose. I say where.

## The corpus

Building the data was part of the task, so the design matters. Facts live in code
(`corpusgen/spec.py`); the LLM only writes the natural-language surface of each record around
those facts and never invents any. The answer key is derived from the spec with no model in
the loop, so ground truth is correct by construction.

The set is small and curated (36 records, 17 formats, 36 gold questions) to exercise the hard
cases and stay measurable, not to be a large random sample. The hard cases are planted on
purpose: a rebrand (Cirrus Automation becomes Nimbus Robotics), facts split across records,
two conflicts, two false-merge traps (Helio Health vs Helios Bio, and two different Priyas),
facts that change over time, and six unanswerable questions. A checker enforces that every
citation resolves, that unanswerables never leak their answer, and that multi-hop totals never
appear in a single record.

## The pipeline

normalize → entities → timeline → retrieve → draft → **verify**, wired in `pipeline/qa.py`.

- **normalize** keeps the raw text verbatim; everything else is annotation on top.
- **entities** resolves names to canonical entities with a bias to under-merge. A missed link
  becomes an honest "I don't know"; a false merge invents a fact.
- **timeline** reconciles conflicts (it keeps every option and names the likely-current one)
  and tracks values that change over time.
- **retrieve** is BM25 over units plus alias scoping (a "Nimbus" query also surfaces
  Cirrus-era records) plus a multi-hop pass.
- **draft** is one LLM call where every claim must carry a verbatim quote, and it refuses when
  the evidence is not there.
- **verify** is a separate LLM call that re-checks each claim against the exact source span.
  Unsupported claims are dropped, and if all of them drop, the answer becomes "I don't know."

One principle runs through it: **draft boldly, verify strictly.** The drafter is allowed to
attempt an answer; the independent verifier is the guardrail.

## Results

Measured on the 36 gold questions with the verifier on vs off, reported with 95% Wilson
confidence intervals because n is small:

- **Citation accuracy: 100%** (31/31), CI [89, 100].
- **Hallucination rate: 0%** (0/31), CI [0, 11].
- **Verifier ablation: 12% to 0%.** With the verifier off, 6 of 51 surfaced claims were
  unsupported; with it on, none reached the user.
- **Abstention recall: 100%** — it caught every unanswerable question.

The honest arc behind those numbers: the first run was faithful but timid. It defaulted to
"I don't know" and only attempted about a third of the answerable questions, though it was
right when it did answer. The ablation showed the abstention came from the drafter, not the
verifier, so I loosened the drafter. Recall went up (follow-ups and multi-hop started
producing answers), faithfulness held at 0% hallucination, and the ablation gap tripled (4
points to 12) because there was now more for the verifier to catch. That is the core result:
because verification is decoupled from drafting, you can turn the recall dial without trading
away faithfulness.

The gaps, stated plainly:

- **Over-abstention.** Abstention precision is 0.27; it still refuses too many answerable
  questions.
- **Multi-hop and conflicts.** It now attempts multi-hop but does not reliably land the total,
  and conflict-surfacing depends on non-deterministic LLM fact extraction that sometimes misses.
- **Answer correctness is 47%**, pulled down by the two above.

The LLM judge is a proxy, not ground truth, so a few verdicts should be spot-checked before
any single number is quoted.

## Trade-offs and what I cut

- **Under-merge over over-merge** in entity resolution: a miss is recoverable, a false merge
  is a fabricated fact.
- **Exact, byte-for-byte citation matching** in the verifier: no false positives, at the cost
  of dropping a correct quote that differs by whitespace.
- **LLM fact extraction for the timeline**: handles messy formats without hand-written parsers,
  but is non-deterministic, so it silently misses sometimes. This is the main reason
  conflict-surfacing is weak.
- **The light stages** (entities, timeline, retrieval, drafting) are competent, not exhaustive.
  The two graded-deep pieces got the attention.
- **A small curated corpus** for control and measurability, not scale.
- **The demo** uses curated, citation-verified answers over the real records with live eval
  numbers, rather than a live backend. Every citation in it resolves to a real span.

Two days: I spent them on the faithfulness mechanism and its proof, and left
retrieval and reasoning quality as the clearest next work.
