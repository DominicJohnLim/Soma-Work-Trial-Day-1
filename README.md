# Grounded Q&A over Unstructured Deal Data

A conversational agent that answers questions over 36 messy deal records (emails, WhatsApp
threads, call transcripts, memos) and attaches a real source span to every claim, or says
"I don't know." The hard part here is faithfulness, not retrieval.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # then paste your OPENROUTER_API_KEY
```

Runs with no API key (the LLM is mocked in tests):

```bash
python -m corpusgen.check     # corpus integrity checker -> PASS
pytest qa/ -q                 # 78 tests, fully offline
```

Needs the key (real model calls):

```bash
python -m evaluation.run      # eval + verifier ablation -> data/eval_report.{json,txt}
```

Demo app (static; real records, live eval numbers):

```bash
cd web && python -m http.server 8899    # open http://localhost:8899
```

## What's here

- `corpusgen/` — spec-driven synthetic corpus: facts live in code, the LLM only renders the
  prose, the answer key is derived from the spec. Includes an integrity checker.
- `pipeline/` — normalize → entities → timeline → retrieve → draft → **verify**, wired in `qa.py`.
- `evaluation/` — metrics, an answer-key-anchored LLM judge, the verifier ablation, and a
  Wilson-CI statistical layer.
- `data/` — the 36-record corpus, the derived answer key, and the eval report.
- `web/` — the Deal Intelligence demo UI (curated, citation-verified answers over the real records).
- `qa/` — tests. Every LLM call is mocked, so they run offline.

## Focus

Two areas went deep: the **Citation Verifier** (`pipeline/verify.py`) and the **Evaluation
harness** (`evaluation/`). Everything else is built to a solid bar and kept deliberately light.
See `WRITEUP.md` for the approach, focus, and trade-offs.

## Results

On 36 gold questions (verifier on vs off): citation accuracy **100%**, hallucination rate
**0%**, and the verifier ablation drops hallucination from **12% to 0%**. Full numbers in
`data/eval_report.txt`.
