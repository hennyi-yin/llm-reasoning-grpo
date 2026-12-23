import json

import pytest

from src import recipe_controls as r
from src.common import load_config

CONFIG = load_config(r.CFG)


def test_token_budget_stays_under_the_human_total_and_is_reproducible():
    rows = [{"id": str(i), "self_tokens": 300} for i in range(100)]
    chosen = r.token_budget(rows, 10_000, 42)
    assert len(chosen) == 33 and chosen == r.token_budget(rows, 10_000, 42)
    assert [int(x["id"]) for x in chosen] == sorted(int(x["id"]) for x in chosen)


def test_brief_solution_is_correct_finished_and_nearest_in_length():
    body = lambda n: "word " * n + "\n\\boxed{4}"
    samples = {"0": [{"text": body(80), "finish_reason": "stop"},
                     {"text": body(30), "finish_reason": "stop"},
                     {"text": body(41), "finish_reason": "length"},
                     {"text": "word " * 41 + "\\boxed{5}", "finish_reason": "stop"}],
               "1": [{"text": "\\boxed{4}", "finish_reason": "stop"}]}
    rows = [{"id": i, "question": "q", "gold": "4", "human_tokens": 45} for i in "01"]
    result = r.closest_brief(rows, samples, lambda q, a: (len(a.split()) + 5, len(a.split())), CONFIG)
    assert [x["id"] for x in result] == ["0"]
    assert result[0]["brief"].count("word") == 30 and result[0]["brief"].endswith("\\boxed{4}.")


def test_grpo_recipe_differs_only_in_start_and_paths():
    ours, original = load_config(r.GRPO), load_config("configs/grpo.yaml")
    for c in (ours, original):
        for key in ("model", "output_dir", "log_dir"):
            c.pop(key)
        for key in ("result_dir", "output_path"):
            c["selection"].pop(key)
    assert ours == original


@pytest.mark.parametrize("ci,expected", [((1, 3), "better"), ((-4, -1), "worse"),
                                         ((-2, 3), "matches within margin"), ((-4, 1), "inconclusive")])
def test_verdict(ci, expected):
    assert r.verdict({"ci_pp": ci}, 3.0) == expected


def dev_rows(n_right):
    return [{"id": str(i), "gold": "4", "strict": i < n_right, "candidate": "4" if i < n_right else "5",
             "source": "boxed", "truncated": False, "n_tokens": 9, "text": "3 + 1 = 4"} for i in range(500)]


def test_reports_have_the_right_direction(tmp_path, monkeypatch):
    monkeypatch.setattr(r, "WORK", tmp_path / "work")
    monkeypatch.setattr(r, "REPORT", tmp_path / "report")
    monkeypatch.setattr(r.r35, "WORK", tmp_path / "work35")
    monkeypatch.setattr(r.r35, "REPORT", tmp_path / "report35")
    r.write_json(r.r35.REPORT / "comparison.json", {"selected": {"A": "A-2", "C": "C-1"}})
    r.write_json(r.r35.WORK / "dev/A-2.json", {"rows": dev_rows(360)})
    right = {"base": 430, "C": 435, "direct": 434, "E-1": 400, "E-2": 400, "F-1": 365, "F-2": 370}
    for name, n in right.items():
        r.write_json(r.WORK / "dev" / f"{name}.json", {"rows": dev_rows(n)})
    for i in range(500):
        r.write_json(r.WORK / "dev/base_raw/raw" / f"{i}.json",
                     {"problem": {"id": str(i), "question": "3 pens and 1 cup"}})
    for arm in r.ARMS:
        r.write_json(r.WORK / f"train_{arm}.json", {})
    r.report_controls()
    result = load_config(r.REPORT / "controls.json")
    assert result["selected"] == {"E": "E-1", "F": "F-2"}
    assert result["recovers"] == {"E": True, "F": False}
    assert result["versus"]["E"]["A"]["clear"]["delta_pp"] == 8

    monkeypatch.setattr(r, "final_items", lambda c: [{"id": str(i), "question": "3 and 1"} for i in range(500)])
    for name, n in {"base": 300, "C": 310, "direct": 340, "C-GRPO": 400}.items():
        r.write_json(r.WORK / "final" / f"{name}.json", {"rows": [{**x, "clear": x["strict"]} for x in dev_rows(n)]})
    r.write_json(r.REPORT / "selected_grpo.json", {"step": 400, "correct": 440})
    r.report_final()
    result = load_config(r.REPORT / "final.json")
    assert result["verdict"] == "better" and result["C-GRPO_minus"]["direct"]["strict"]["delta_pp"] == 12


def test_stage_order_keeps_the_final_set_last():
    names = [name for name, *_ in r.stages()]
    assert names.index("build") < names.index("train_E") < names.index("report_controls") < names.index("grpo")
    assert names.index("select") < min(i for i, n in enumerate(names) if n.startswith("final_"))
    assert names[-1] == "report_final" and len(names) == len(set(names))
