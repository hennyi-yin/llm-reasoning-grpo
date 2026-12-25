import pytest

from src import recipe_expand as r
from src.common import load_config

HUMAN = "He sold 48/2 = 24 clips.\nIn total 48 + 24 = 1,072.\nThe final answer is \\boxed{1072}."


@pytest.mark.parametrize("text,expected", [
    ("First, 48/2 is 24. Then the total is 1072.", True),
    ("The total is 1072, since half is 24.", False),
    ("The total is 1072.", False),
    ("Half is 24.0, so the total is $1,072.00.", True)])
def test_steps_must_appear_in_order(text, expected):
    assert r.same_steps(HUMAN, text) is expected


def test_request_hides_the_boxed_line():
    text = r.request({"question": "Q?", "human": HUMAN}, "Rewrite.")
    assert "boxed" not in text and "48 + 24" in text and text.endswith("Rewrite.")


def words(question, answer):
    return len(answer.split()) + 5, len(answer.split())


def done(text):
    return {"text": f"{text}\nThe final answer is \\boxed{{6}}.", "finish_reason": "stop"}


def test_select():
    config = load_config(r.CFG)
    row = {"id": "a", "question": "Q?", "gold": "6", "human": "2 + 1 = 3 then 3 * 2 = 6", "human_tokens": 10,
           "self": "long", "self_tokens": 100}
    full = "First 2 + 1 = 3 and so 3 * 2 = 6 " + "word " * 80
    expanded = {"a": [done("wrong order 6 3 " + "word " * 80), done("This rewritten text has 3 then 6 " + "word " * 80),
                      {**done(full), "finish_reason": "length"}, done(full)]}
    own = {"a": [done("word " * 100), done("word " * 60), done("word " * 66)]}
    kept, found = r.select([row], expanded, own, words, config)
    assert found == {"written_out": 1, "middle": 1} and kept[0]["written_out"].startswith("First 2 + 1")
    assert kept[0]["middle_tokens"] == 71
    assert not r.select([row], expanded, {"a": own["a"][:1]}, words, config)[0]
    no_middle = {**config, "arms": ["H", "E", "O"]}
    assert "middle" not in r.select([row], expanded, {"a": []}, words, no_middle)[0][0]


def test_same_sft_and_final_settings_as_round_42():
    config, earlier = load_config(r.CFG), load_config(r.r42.CFG)
    assert all(config[k] == earlier[k] for k in ("learning_rate", "final", "seeds", "bootstrap_draws"))


def test_stages():
    jobs = r.stages()
    names, outputs = [j[0] for j in jobs], [j[3] for j in jobs]
    assert len(set(names)) == len(names) == 1 + 12 * 4 + 3 and len(set(outputs)) == len(outputs)
    assert names[0] == "final_base" and outputs[-1].name == "summary.json"


SCORES = {"base": 960, "H": 820, "E": 950, "M": 955, "O": 960}


@pytest.mark.parametrize("change,tokens,expected", [
    ({}, {}, {"writing_out_removes": "most of the harm", "human_steps_cost": "a smaller part of the harm",
              "answers_equally_long": True}),
    ({"E": 830}, {}, {"writing_out_removes": "a smaller part of the harm", "human_steps_cost": "most of the harm"}),
    ({"M": 850}, {"E": 50}, {"middle_length_costs": "most of the harm", "answers_equally_long": False}),
    ({"M": 960}, {}, {"middle_length_costs": "at most a smaller part"}),
    ({"H": 960}, {}, {"writing_out_removes": "no harm to explain"})])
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
