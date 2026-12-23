import copy

import pytest

from src import recipe_seeds as r
from src.common import load_config
from src.training import prepare_trainer_kwargs


@pytest.mark.parametrize("route", ["staged", "direct"])
def test_only_seed_start_and_paths_change(route):
    ours, original = r.grpo_config(route, 43), load_config("configs/grpo_no_sft.yaml")
    assert ours["model"] == ("base" if route == "direct" else "checkpoints/recipe_seeds/sft-43-merged")
    assert ours["replication_seed"] == ours["trainer"]["seed"] == ours["trainer"]["data_seed"] == 43
    for c in (ours, original):
        for key in ("model", "output_dir", "log_dir", "replication_seed"):
            c.pop(key, None)
        for key in ("result_dir", "output_path"):
            c["selection"].pop(key)
        for key in ("seed", "data_seed"):
            c["trainer"].pop(key)
    assert ours == original


def test_other_configs_still_require_seed_42():
    config = load_config("configs/grpo.yaml")
    assert prepare_trainer_kwargs(config, None)["seed"] == 42
    changed = copy.deepcopy(config)
    changed["trainer"]["seed"] = 43
    with pytest.raises(ValueError):
        prepare_trainer_kwargs(changed, None)
    assert prepare_trainer_kwargs(r.grpo_config("direct", 44), "rev")["seed"] == 44


def test_paths_never_collide():
    paths = [r.grpo_config(m, s)["output_dir"] for m in r.TEMPLATES for s in (43, 44)]
    outputs = [output for _, _, _, output, _ in r.stages()]
    assert len(set(paths)) == 4 and len(set(outputs)) == len(outputs)


def test_verdict_needs_the_interval_and_every_seed():
    ci = lambda low, high: {"ci_pp": [low, high]}
    assert r.verdict(ci(.1, 3), [1, 2], 3) == "better"
    assert r.verdict(ci(.1, 3), [-.1, 3], 3) == "matches within margin"
    assert r.verdict(ci(-5, -1), [-2, -3], 3) == "worse"
    assert r.verdict(ci(-3.5, 1), [-1, -1], 3) == "inconclusive"


def test_report_uses_new_seeds_only_for_the_verdict(tmp_path, monkeypatch):
    monkeypatch.setattr(r, "WORK", tmp_path / "work")
    monkeypatch.setattr(r, "REPORT", tmp_path / "report")
    monkeypatch.setattr(r.r36, "WORK", tmp_path / "work36")
    items = [{"id": str(i), "question": "3 and 1", "gold": "4"} for i in range(1201)]
    monkeypatch.setattr(r.r36, "final_items", lambda config: items)

    def save(path, right):
        r.write_json(path, {"rows": [{"id": str(i), "gold": "4", "text": "3 + 1", "source": "boxed", "n_tokens": 5,
                                      "strict": i < right, "clear": i < right, "truncated": False}
                                     for i in range(1201)]})
    for old, right in (("C", 800), ("C-GRPO", 700), ("direct", 900)):
        save(r.r36.WORK / "final" / f"{old}.json", right)
    for seed in (43, 44):
        for model, right in (("sft", 800), ("staged", 880), ("direct", 820)):
            save(r.WORK / "final" / f"{model}-{seed}.json", right)
        for model in r.TEMPLATES:
            r.write_json(r.REPORT / f"selected_{model}-{seed}.json", {"step": 300, "correct": 440})
    r.report([43, 44], r.REPORT / "summary.json")
    result = load_config(r.REPORT / "summary.json")
    assert result["verdict"] == "better" and result["complete"]
    main = result["comparisons"]["staged_minus_direct"]
    assert main["strict"]["delta_pp"] == pytest.approx(100 * 60 / 1201)
    assert main["by_seed"]["42"]["strict"]["delta_pp"] < 0
