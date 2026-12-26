import pytest

from src import recipe_length as r
from src.common import load_config


def test_matching_is_per_question():
    rows = [{"human_tokens": 100, "brief_tokens": n} for n in (89, 90, 100, 110, 111)]
    assert [x["brief_tokens"] for x in r.matched(rows, .10)] == [90, 100, 110]


def test_same_sft_and_final_settings_as_before():
    config, earlier = load_config(r.CFG), load_config(r.r37.CFG)
    assert config["learning_rate"] == earlier["learning_rate"] and config["final"] == earlier["final"]


def test_stages():
    jobs = r.stages()
    names, outputs = [j[0] for j in jobs], [j[3] for j in jobs]
    assert len(set(names)) == len(names) == 1 + 9 * 4 + 3 and len(set(outputs)) == len(outputs)
    assert names[0] == "final_base" and outputs[-1].name == "summary.json"


SCORES = {"base": 960, "H": 820, "S": 930, "O": 960}


@pytest.mark.parametrize("change,tokens,expected", [
    ({}, {}, {"writer": "most of the harm", "length": "a smaller part of the harm", "answers_equally_long": True}),
    ({"S": 830}, {}, {"writer": "a smaller part of the harm", "length": "most of the harm"}),
    ({"S": 930, "O": 930}, {"S": 200}, {"length": "at most a smaller part", "answers_equally_long": False}),
    ({"H": 960}, {}, {"writer": "no harm to explain"})])
def test_report(tmp_path, monkeypatch, change, tokens, expected):
    monkeypatch.setattr(r, "WORK", tmp_path / "work")
    monkeypatch.setattr(r, "REPORT", tmp_path / "report")
    r.write_json(tmp_path / "report/data.json", {"config": {}, "kept": 3000})
    monkeypatch.setattr(r.r37, "better_epoch", lambda work, name: 1)
    for arm, right in (SCORES | change).items():
        for name in ["base"] if arm == "base" else [f"{arm}-{s}" for s in (42, 43, 44)]:
            r.write_json(r.WORK / "final" / f"{name}.json", {"rows": [
                {"id": str(i), "strict": i < right, "clear": i < right, "truncated": False, "source": "boxed",
                 "n_tokens": tokens.get(arm, 100)} for i in range(1201)]})
    r.report([42, 43, 44], tmp_path / "summary.json")
    s = load_config(tmp_path / "summary.json")
    assert s["complete"] and s["data"] == {"kept": 3000} and expected.items() <= s["readings"].items()


def test_report_uses_every_seed(tmp_path):
    rows = [{"clear": i < 5} for i in range(10)]
    better = [{"clear": i < 7} for i in range(10)]
    d = r.difference({"H-42": rows, "S-42": better, "H-43": rows, "S-43": rows}, "H", "S", [42, 43], "clear", 50)
    assert d["delta_pp"] == pytest.approx(10) and d["by_seed_pp"] == {"42": pytest.approx(20), "43": 0}
