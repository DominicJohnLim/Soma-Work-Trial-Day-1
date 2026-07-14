"""`python -m evaluation.run` — run the eval harness + the verifier ablation on the
REAL pipeline, then write a JSON report and a readable text summary.

The real pipeline is wired via a `make_pipeline` factory from `pipeline.qa`. That module
is built after this one; until it lands, we degrade gracefully (print a clear message and
exit 0) rather than crash, so the reviewer can wire it in once qa.py exists.
"""

import dataclasses
import json
import os

from evaluation.judge import Judge, load_corpus_texts
from evaluation.metrics import DEFAULT_ANSWER_KEY, run_ablation
from evaluation.stats import ablation_summary, summarize

CORPUS_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "corpus")
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
JSON_OUT = os.path.join(OUT_DIR, "eval_report.json")
TEXT_OUT = os.path.join(OUT_DIR, "eval_report.txt")

# Metric keys rendered in the summary, in a stable, readable order.
_METRIC_ORDER = [
    "n_questions", "n_claims", "citation_accuracy", "hallucination_rate",
    "abstention_precision", "abstention_recall", "answer_correctness",
    "support_overlap", "conflict_handling", "follow_up",
]


def _fmt(v):
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)


def _fmt_metrics(metrics: dict) -> str:
    return "\n".join(f"  {k:22s} {_fmt(metrics.get(k))}" for k in _METRIC_ORDER)


def _fmt_prop(d: dict) -> str:
    """A proportion with its 95% CI and the raw counts behind it."""
    if not d or d.get("p") is None:
        return f"n/a (n={0 if not d else d.get('n', 0)})"
    lo, hi = d["ci95"]
    return f"{d['p']:.3f}  95% CI [{lo:.3f}, {hi:.3f}]  (k={d['k']}/n={d['n']})"


_PROP_ORDER = [
    "citation_accuracy", "hallucination_rate", "abstention_precision",
    "abstention_recall", "answer_correctness",
]


def _text_summary(report, ablation) -> str:
    lines = ["=== Stage 8 evaluation ===", "", "OVERALL", _fmt_metrics(report.overall), ""]
    lines.append("PER TYPE")
    for t, metrics in report.per_type.items():
        lines.append(f"[{t}]")
        lines.append(_fmt_metrics(metrics))
        lines.append("")
    lines += [
        "ABLATION (verifier ON vs OFF) — the headline result",
        f"  hallucination_rate OFF  {_fmt(ablation.hallucination_rate_off)}",
        f"  hallucination_rate ON   {_fmt(ablation.hallucination_rate_on)}",
        f"  drop (off - on)         {_fmt(ablation.hallucination_rate_delta)}",
        "",
        "STATISTICAL ANALYSIS (95% Wilson CIs — n is small, treat as directional)",
    ]
    s = summarize(report)
    lines += [f"  {name:22s} {_fmt_prop(s[name])}" for name in _PROP_ORDER]
    ab = ablation_summary(ablation.on, ablation.off)
    lines += [
        "  verifier ablation — hallucination_rate:",
        f"    OFF   {_fmt_prop(ab['off'])}",
        f"    ON    {_fmt_prop(ab['on'])}",
        f"    delta (off - on)  {_fmt(ab['delta'])}",
    ]
    return "\n".join(lines)


def _report_to_dict(report) -> dict:
    return {
        "overall": report.overall,
        "per_type": report.per_type,
        "per_question": [dataclasses.asdict(s) for s in report.per_question],
    }


def main():
    try:
        from pipeline.qa import make_pipeline
    except ImportError:
        print("integration pending: pipeline.qa not built yet — "
              "wire make_pipeline(verifier=bool) and re-run `python -m evaluation.run`.")
        return 0

    judge = Judge(load_corpus_texts(CORPUS_DIR))
    # run_ablation already evaluates the verifier-ON pipeline; reuse it as `report`
    # instead of evaluating the ON pipeline (and its judge calls) a second time.
    ablation = run_ablation(make_pipeline, DEFAULT_ANSWER_KEY, judge)
    report = ablation.on

    payload = {
        "report": _report_to_dict(report),
        "ablation": {
            "hallucination_rate_on": ablation.hallucination_rate_on,
            "hallucination_rate_off": ablation.hallucination_rate_off,
            "hallucination_rate_delta": ablation.hallucination_rate_delta,
        },
        "statistics": {
            "overall": summarize(report),
            "ablation": ablation_summary(ablation.on, ablation.off),
        },
    }
    with open(JSON_OUT, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    summary = _text_summary(report, ablation)
    with open(TEXT_OUT, "w", encoding="utf-8") as f:
        f.write(summary + "\n")

    print(summary)
    print(f"\nWrote {JSON_OUT} and {TEXT_OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
