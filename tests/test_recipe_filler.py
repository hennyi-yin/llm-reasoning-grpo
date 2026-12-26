import pytest

from src import recipe_filler as r
from src.common import load_config

HUMAN = "He sold 48/2 = 24 clips.\nIn total 48 + 24 = 1,072.\nThe final answer is \\boxed{1072}."


@pytest.mark.parametrize("text,expected", [
    ("First, 48/2 is 24. Then the total is 1072.", True),
    ("The total is 1072, since half is 24.", False),
    ("The total is 1072.", False),
    ("Half is 24.0, so the total is $1,072.00.", True)])
def test_steps_must_appear_in_order(text, expected):
    assert r.same_steps(HUMAN, text) is expected


def words(question, answer):
    return len(answer.split()) + 5, len(answer.split())


def done(text):
    return {"text": f"{text}\nThe final answer is \\boxed{{6}}.", "finish_reason": "stop"}


def test_select():
    config = load_config(r.CFG)
    row = {"id": "a", "question": "Q?", "gold": "6", "human": "3 * 2 = 6", "human_tokens": 5,
           "self": "long", "self_tokens": 100}
    own = {"a": [done("word " * 100), done("word " * 60), done("word " * 66),
                 {**done("word " * 65), "finish_reason": "length"}]}
    kept = r.select([row], own, words, config)
    assert kept[0]["middle_tokens"] == 71 and kept[0]["filled"].endswith("\n3 * 2 = 6")
    assert not r.select([row], {"a": own["a"][:1]}, words, config)


def test_filler_says_nothing_about_a_question():
    text = load_config(r.CFG)["filler"]
    assert not any(x.isdigit() for x in text) and "\n" not in text and "boxed" not in text


def test_same_sft_and_final_settings_as_round_42():
    config, earlier = load_config(r.CFG), load_config(r.r42.CFG)
    assert all(config[k] == earlier[k] for k in ("learning_rate", "final", "seeds", "bootstrap_draws"))


def test_stages():
    jobs = r.stages()
    names, outputs = [j[0] for j in jobs], [j[3] for j in jobs]
    assert len(set(names)) == len(names) == 1 + 12 * 4 + 3 and len(set(outputs)) == len(outputs)
    assert names[0] == "final_base" and outputs[-1].name == "summary.json"


SCORES = {"base": 960, "H": 820, "P": 950, "M": 955, "O": 960}


@pytest.mark.parametrize("change,tokens,expected", [
    ({}, {}, {"empty_length_removes": "most of the harm", "filler_falls_short_by": "a smaller part of the harm",
              "answers_equally_long": True}),
    ({"P": 830}, {}, {"empty_length_removes": "a smaller part of the harm", "filler_falls_short_by": "most of the harm"}),
    ({"M": 850}, {"P": 50}, {"middle_length_costs": "most of the harm", "answers_equally_long": False}),
    ({"M": 960}, {}, {"middle_length_costs": "at most a smaller part"}),
    ({"H": 960}, {}, {"empty_length_removes": "no harm to explain"})])
def test_report(tmp_path, monkeypatch, change, tokens, expected):
    monkeypatch.setattr(r, "WORK", tmp_path / "work")
    monkeypatch.setattr(r, "REPORT", tmp_path / "report")
    r.write_json(tmp_path / "report/data.json", {"config": {}, "kept": 2000})
    monkeypatch.setattr(r.r37, "better_epoch", lambda work, name: 1)
    for arm, right in (SCORES | change).items():
        for name in ["base"] if arm == "base" else [f"{arm}-{s}" for s in (42, 43, 44)]:
            r.write_json(r.WORK / "final" / f"{name}.json", {"rows": [
                {"id": str(i), "strict": i < right, "clear": i < right, "truncated": False, "source": "boxed",
                 "n_tokens": tokens.get(arm, 100)} for i in range(1201)]})
    r.report([42, 43, 44], tmp_path / "summary.json")
    s = load_config(tmp_path / "summary.json")
    assert s["complete"] and s["data"] == {"kept": 2000} and expected.items() <= s["readings"].items()
