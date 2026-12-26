import pytest

from src import first_words as f


def rows(clear, clean=True):
    return [{"id": str(i), "clear": c, "strict": c, "clean": clean, "n_tokens": 9, "start_tokens": 4, "text": ""}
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
    assert len(c) == 13 and c["A_from_A_16"] == ("A", "A", 16) and c["base_from_A_4"] == ("base", "A", 4)


def test_cut_stops_before_calculations_and_inside_no_number():
    decode = "".join
    q = "Ann has 3 bags."
    assert f.cut(["Ann", " has", " 3", " so", " ", "9"], q, decode) == ["Ann", " has", " 3", " so", " "]
    assert f.cut(["Take", " ", "3", "0", " now"], q, decode) == ["Take", " "]
    assert f.cut(["=", "1"], q, decode) == []


def test_openings_come_from_another_question():
    ids = [str(i) for i in range(50)]
    other = f.shifted(ids)
    assert sorted(other.values()) == sorted(ids) and all(a != b for a, b in other.items())


def test_reading():
    x = lambda r, low: {"recovery": r, "gain": {"ci95": [low, 1]}}
    case = lambda own, fixed, other: f.reading({"own_question": own, "fixed": fixed, "other_question": other})
    assert case(x(.8, .1), x(.5, .1), x(.4, .1)) == "style"
    assert case(x(.8, .1), x(.1, -.1), x(.1, -.1)) == "plan"
    assert case(x(.8, .1), x(.5, .1), x(.1, -.1)) == "mixed"
    assert "does not help" in case(x(.1, -.1), x(.5, .1), x(.5, .1))


def test_verdicts():
    good = f.report(runs(70))
    assert good["verdict"] == "supported" and not good["terse_start_is_enough"]
    assert good["A_started_by_base"]["A_from_base_16"]["all"]["recovery"] == pytest.approx(.75)
    assert f.report(runs(45))["verdict"] == "rejected"
    assert f.report(runs(55))["verdict"] == "partial or unclear"
    assert f.report(runs(70, clean=False))["verdict"] == "partial or unclear"
