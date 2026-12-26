import pytest

from src import words_per_step as w


def test_words_skip_math():
    assert w.words(r"She has \(3 \text{ bags} = 3\) of x and\n\[ a = b \] beads.") == 5


def test_equations_and_description():
    good, bad = "She has 3 * 4 = 12 beads.", "Total is 5 + 5 = 11 beads."
    assert [ok for ok, _ in w.equations(good)] == [True] and [ok for ok, _ in w.equations(bad)] == [False]
    r = w.describe([good, bad], [10, 20])
    assert r["false_equation_share"] == .5 and r["median_tokens"] == 15
    assert r["words_per_equals_sign"] == pytest.approx(3)
