import random

import pytest

from src import surprise_lenses as s


def test_sentences_keep_decimals_and_drop_the_boxed_line():
    pieces = ["It", " costs", " 3", ".", "5", " dollars", ".", " Then", " 7", ".\n", "Answer", " \\boxed{7}", "."]
    assert s.sentences(pieces) == [[0, 1, 2, 3, 4, 5, 6], [7, 8, 9]]


def test_jump_numbers_are_unknown_and_not_shown_being_calculated():
    question = "Ann has three bags of 1,200 beads."
    texts = ["She has 3 * 1200 = $3600.", "Then 3600 / 90 = 40.", "So 40 remain.", "That leaves 15."]
    assert s.jumps(question, texts) == [False, True, False, True]


def test_worst_token_and_pairing():
    pieces = ["a", " b", ".", " c", " d", "."]
    row = s.statistics(pieces, [0, 4, 0, 0, 2, 0])
    assert row["sentence_max"] == 3 and row["window_max"] == 4 and row["share"] == pytest.approx(1 / 6)
    low = s.statistics(pieces, [0.] * 6)
    result = s.separation({"x": row}, {"x": low})
    assert result["left_larger_at_similar_length"]["sentence_max"] == 1
    assert result["left_larger"]["sentence_tokens"] == 0


def test_skipped_shares():
    rows = [("No numbers.", ["So", " 5", ".", " Good", " end", "."], [3., 3., 0., 3., 0., 0.])]
    r = s.skipped(rows)
    assert r["ratio"] == pytest.approx(2) and r["surprising_tokens_in_jump_sentences"] == pytest.approx(2 / 3)
    assert r["surprising_tokens_in_first_two"] == 1


def test_building_up_tells_drift_from_a_constant_shift():
    from math import exp
    rng = random.Random(1)
    steps = [rng.randint(1, 8) for _ in range(6000)]
    draw = lambda f: [int(rng.random() < 1 / (1 + exp(-f(k)))) for k in steps]
    base = draw(lambda k: 3 - .3 * k)
    shifted, drifting = draw(lambda k: 2 - .3 * k), draw(lambda k: 3 - .6 * k)
    assert s.log_odds_slope(steps, base) == pytest.approx(-.3, abs=.06)
    inter = lambda after: s.log_odds_slope(steps, after) - s.log_odds_slope(steps, base)
    assert abs(inter(shifted)) < .08 and inter(drifting) < -.2
