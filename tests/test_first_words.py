import pytest

from src import first_words as f


def rows(clear, clean=True):
    return [{"id": str(i), "clear": c, "strict": c, "clean": clean, "n_tokens": 9, "text": ""}
            for i, c in enumerate(clear)]


def runs(a_from_base, clean=True):
    result = {}
    for name, (model, source, _) in f.conditions().items():
        score = 40 if model == "A" else 80
        if (model, source) == ("A", "base"):
            score = a_from_base
        result[name] = rows([1] * score + [0] * (100 - score), clean)
    return result


def test_clean_starts():
    q = "Ann has three bags of 20 beads."
    assert f.clean(q, "To find the total, take 3 bags of 20")
    assert not f.clean(q, "3 * 20 =") and not f.clean(q, "She has 60 beads")


def test_conditions_cover_both_directions_and_controls():
    c = f.conditions()
    assert len(c) == 11 and c["A_from_A_16"] == ("A", "A", 16) and c["base_from_A_4"] == ("base", "A", 4)


def test_verdicts():
    good = f.report(runs(70))
    assert good["verdict"] == "supported" and not good["terse_start_is_enough"]
    assert good["A_started_by_base"]["A_from_base_16"]["all"]["recovery"] == pytest.approx(.75)
    assert f.report(runs(45))["verdict"] == "rejected"
    assert f.report(runs(55))["verdict"] == "partial or unclear"
    assert f.report(runs(70, clean=False))["verdict"] == "partial or unclear"
