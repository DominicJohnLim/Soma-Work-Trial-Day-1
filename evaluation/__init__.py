"""Stage 8 — Evaluation harness: the PROOF that the pipeline is faithful.

This is the ONE component that is allowed (and required) to read
`data/answer_key.json`; it scores the product's answers against that ground truth.
Product stages (2–7) must never read the key — the harness does, so the eval stays
honest. Metrics are computed per gold question, then aggregated overall and per
`type`; the headline result is the verifier ON-vs-OFF ablation on `hallucination_rate`.
"""
