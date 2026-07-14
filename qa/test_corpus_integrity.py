"""CI gate: the corpus must satisfy every generation invariant in corpusgen.check."""

from corpusgen import check


def test_corpus_invariants_hold():
    assert check.main() == 0, "corpusgen.check reported invariant violations (see its output)"
