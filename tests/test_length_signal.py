import pytest

from src import length_signal as r


def question(name, lengths, right, cut=()):
    return {"id": name, "gold": "1", "samples": [
        {"n_tokens": n, "right": i in right, "finish_reason": "length" if i in cut else "stop"}
        for i, n in enumerate(lengths)]}


def rows(lengths, right, cut=()):
    return [question(str(i), lengths, right, cut) for i in range(20)]


BASE = rows([300] * 32, range(16))


def test_no_long_answers():
    found = r.judge({"base": BASE, "A": rows([100] * 32, range(16))})
    assert found["A"]["groups_with_a_long_answer"] == 0 and found["base"]["long_answers"] == 1
    assert found["reading"] == {"long_answers_tried": False, "longer_is_rewarded": False}


@pytest.mark.parametrize("right,rewarded", [(range(8), True), (range(8, 32), False)])
def test_reward_for_length(right, rewarded):
    found = r.judge({"base": BASE, "A": rows([250] * 8 + [100] * 24, right)})
    assert found["reading"] == {"long_answers_tried": True, "longer_is_rewarded": rewarded}
    assert found["A"]["long_answers"] == .25 and .9 < found["A"]["groups_with_a_long_answer"] < 1


def test_cut_answers_cannot_decide():
    # The wrong answers that finished are longest; only the cut ones make the right ones look short or long.
    a = rows([200] * 8 + [210] * 8 + [50] * 16, range(8), cut=range(16, 32))
    found = r.judge({"base": BASE, "A": a})
    assert found["A"]["push"]["mean"] > 0 > found["A"]["push_finished_only"]["mean"]
    assert not found["reading"]["longer_is_rewarded"]


def test_unpaired_questions_fail():
    with pytest.raises(ValueError):
        r.judge({"base": BASE, "A": BASE[1:]})
