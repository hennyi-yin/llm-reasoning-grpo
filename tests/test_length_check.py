import random

import pytest

from src import length_check as c


def rows(correct, lengths):
    return [{"id": str(i), "clear": bool(a), "strict": bool(a), "n_tokens": n}
            for i, (a, n) in enumerate(zip(correct, lengths, strict=True))]


def world(cause, seed=0, n=2000):
    """R is right 60% of the time. M is longer, and better either everywhere or only where it is longer."""
    rng = random.Random(seed)
    ratio = [rng.choice((1, 1, 2, 4)) for _ in range(n)]
    low = [rng.random() < .6 for _ in range(n)]
    lift = [.5 if cause == "words" else .3 * (x > 1) + .4 * (x > 2) for x in ratio]
    high = [a or rng.random() < p for a, p in zip(low, lift)]
    return rows(low, [100] * n), rows(high, [100 * x for x in ratio])


def test_match_tells_words_from_length(monkeypatch):
    monkeypatch.setattr(c, "DRAWS", 300)
    words = c.match([world("words"), world("words", 1)])
    assert words["reading"] == "length does not carry it" and words["seeds"] == 2
    assert c.match([world("length")])["reading"] == "length may carry it"


def test_match_needs_pairs():
    low, high = world("words")
    with pytest.raises(ValueError):
        c.match([(low, high[::-1])])


def run(monkeypatch, change):
    monkeypatch.setattr(c, "DRAWS", 300)
    setup = {f"{m}_{p}": (.85, 250) for m in c.MODELS for p in c.INSTRUCTIONS}
    setup |= {"R_usual": (.7, 100), "R_brief": (.7, 90), "M_brief": (.84, 110)} | change
    return c.judge_prompts({n: rows([i < 500 * a for i in range(500)], [t] * 500) for n, (a, t) in setup.items()})


@pytest.mark.parametrize("change,short,detailed", [
    ({}, "length does not carry it", "length or the new prompt helps"),
    ({"M_brief": (.7, 110), "R_detailed": (.71, 250)}, "length may carry it", "writing more is not enough"),
    ({"M_brief": (.84, 200), "R_detailed": (.85, 120)}, "M did not become short enough", "R did not become long enough"),
    ({"M_usual": (.7, 250)}, "no gap to explain", "no gap to explain")])
def test_prompt_readings(monkeypatch, change, short, detailed):
    result = run(monkeypatch, change)
    assert (result["short_M"], result["detailed_R"]) == (short, detailed)
    assert result["counts"]["R_usual"]["median_tokens"] == 100


def test_instructions_differ_only_in_what_is_asked():
    assert len(set(c.INSTRUCTIONS.values())) == 3
    assert all(x.endswith("then give the final answer as \\boxed{answer}.") for x in c.INSTRUCTIONS.values())
