"""The grounded-QA pipeline: normalize -> entities -> timeline -> retrieve -> agent -> verify.

Each stage is a small module. Shared data structures live in `types.py` so stages
(and the evaluation harness) agree on one contract.
"""
