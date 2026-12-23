import json

import pytest

from src import recipe_sft as r
from src.common import load_config
from src.extract import last_boxed

CONFIG = load_config(r.CFG)


def test_self_target_keeps_working_and_has_one_final_box():
    text = "He sells 3*5 = \\boxed{15}.\nThen 15+3 = 18.\n\\[ \\boxed{18} \\]"
    target = r.self_target(text, "18")
    assert target == "He sells 3*5 = 15.\nThen 15+3 = 18.\n\\[ 18 \\]\nThe final answer is \\boxed{18}."
    assert target.count("\\boxed{") == 1 and last_boxed(target) == "18"


def test_self_target_replaces_an_existing_closing_line():
    assert r.self_target("2+2=4\nThe final answer is \\boxed{4}.", "4") == "2+2=4\nThe final answer is \\boxed{4}."
    assert r.self_target("2+2=4\n**Final Answer:** 4", "4") == "2+2=4\nThe final answer is \\boxed{4}."


def test_self_target_never_searches_the_working_for_the_reference():
    assert r.self_target("2+2 = 4, so the result is \\boxed{5}.", "4") is None
    assert r.self_target("We get 4 cats here.\nThen the working stops.", "4") is None
    assert r.self_target("Total \\boxed{4", "4") is None
    assert r.self_target("\\boxed{4}", "4") is not None


def test_last_line_fallback_is_narrow():
    assert r.clear_candidate("Work.\nSo she has \\(1,200\\) dollars left.", True) == ("1,200", "last_line")
    for text in ("So 3 + 4 = 7 dollars.", "She has 3 cats and 4 dogs.", "\\boxed{4\nShe has 4 cats."):
        assert r.clear_candidate(text, True) == (None, "review")
    assert r.clear_candidate("She has 4 cats.", False) == (None, "review")


def test_choose_serves_the_same_questions_to_both_sources():
    items = [{"id": str(i), "question": "q", "gold": "4"} for i in range(4)]
    good = "word " * 60 + "\n\\boxed{4}"
    samples = {"0": [{"text": good, "finish_reason": "stop"}],
               "1": [{"text": good, "finish_reason": "length"}],
               "2": [{"text": "short \\boxed{4}", "finish_reason": "stop"}],
               "3": [{"text": good, "finish_reason": "stop"}]}
    human = {str(i): "h " * 20 for i in range(4)} | {"3": "h " * 2000}
    rows, stats = r.choose(items, samples, human,
                           lambda q, a: (len(a.split()) + 10, len(a.split())), CONFIG)
    assert [x["id"] for x in rows] == ["0"]
    assert stats["dropped"] == {"no_usable_solution": 2, "human_too_long": 1}
    assert rows[0]["human"] == human["0"] and rows[0]["self"].endswith("The final answer is \\boxed{4}.")


def test_scaling_changes_only_alpha(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "adapter_config.json").write_text(json.dumps({"r": 16, "lora_alpha": 32}))
    (source / "adapter_model.safetensors").write_bytes(b"weights")
    target = r.scaled_adapter(source, tmp_path / "target", 0.25)
    assert load_config(target / "adapter_config.json") == {"r": 16, "lora_alpha": 8}
    assert (target / "adapter_model.safetensors").read_bytes() == b"weights"


def count(strict, clear, unresolved=0):
    return {"strict": strict, "clear": clear, "unresolved": unresolved}


def test_gate_needs_half_the_loss_and_a_strict_gain():
    selected = {a: a for a in "ABCD"}
    counts = {"base": count(400, 440, 10), "A": count(360, 360), "B": count(399, 400),
              "C": count(400, 399), "D": count(360, 430)}
    result = r.decide(counts, selected, CONFIG["gate"])
    assert result["advance_to_grpo"] == ["B"]
    assert result["arms"]["B"]["recovered_fraction_if_unresolved_base_correct"] == 40 / 90
    counts["A"] = count(445, 445)
    result = r.decide(counts, selected, CONFIG["gate"])
    assert not result["loss_reproduced"] and result["advance_to_grpo"] == []


def test_report_selects_on_strict_dev_and_applies_blind_overrides(tmp_path, monkeypatch):
    monkeypatch.setattr(r, "WORK", tmp_path / "work")
    monkeypatch.setattr(r, "REPORT", tmp_path / "report")
    right = {"base": 400, "A-1": 300, "A-2": 300, "B-1": 380, "B-2": 390, "C-1": 310, "C-2": 305,
             "D-1": 395, "D-2": 390}
    inference, trained = r.names(CONFIG)
    for name in inference + trained:
        n = right.get(name, 350)
        r.write_json(r.WORK / "dev" / f"{name}.json", {"rows": [
            {"id": str(i), "gold": "4", "strict": i < n, "candidate": "4" if i < n else None,
             "source": "boxed" if i < n else "review", "truncated": False, "n_tokens": 9,
             "text": f"{name}{i}", "text_sha256": f"{name}{i}"} for i in range(500)]})
    for arm in "ABCD":
        r.write_json(r.WORK / f"train_{arm}.json", {})
    r.write_json(r.REPORT / "manual_answers.json", {"base499": "4", "base498": None})
    r.report()
    result = load_config(r.REPORT / "comparison.json")
    assert result["selected"] == {"A": "A-1", "B": "B-2", "C": "C-1", "D": "D-1"}
    assert result["counts"]["base"]["clear"] == 401 and result["counts"]["base"]["unresolved"] == 98
    assert result["gate"]["advance_to_grpo"] == ["D", "B"]
    r.write_json(r.REPORT / "manual_answers.json", {"stale": "4"})
    with pytest.raises(ValueError):
        r.report()


def test_stage0_never_trains():
    assert not any(name.startswith("train") for name, *_ in r.stages("stage0"))
    names = [name for name, *_ in r.stages("all")]
    assert names.index("build") < names.index("train_A") < names.index("dev_A-1") < names.index("report")


def test_number_use_counts_question_numbers_and_splits_the_gain():
    from scripts.analyze_number_use import decompose, used
    assert used("Buy 3 pens for $1,200.", "Take 3 pens.\n1200/3 = 400") == (1.0, 1.0)
    assert used("Buy 3 pens and 5 cups.", "There are 5 cups.\n3 = 3") == (1.0, 0.5)
    row = lambda share, ok: {"any": share, "correct": ok}
    split = decompose([row(.5, 0), row(1, 1), row(1, 0)], [row(1, 1), row(.5, 0), row(1, 1)])
    assert [split[k]["net_gain"] for k in ("right_uses_more", "left_uses_more", "same")] == [1, -1, 1]
