import pytest

from src import recipe_after as r
from src.common import load_config


def test_grpo_recipe_changes_only_seed_start_and_paths():
    ours, original = r.grpo_config("M-43", 43), load_config("configs/grpo.yaml")
    assert ours["model"] == "checkpoints/recipe_after/M-43-merged"
    assert ours["replication_seed"] == ours["trainer"]["seed"] == ours["trainer"]["data_seed"] == 43
    for c in (ours, original):
        for key in ("model", "output_dir", "log_dir", "replication_seed"):
            c.pop(key, None)
        for key in ("result_dir", "output_path"):
            c["selection"].pop(key)
        for key in ("seed", "data_seed"):
            c["trainer"].pop(key)
    assert ours == original


def test_same_settings_and_seeds_as_round_37():
    config, previous = load_config(r.CFG), load_config(r.r37.CFG)
    assert config["seeds"] == previous["seeds"] and config["final"] == previous["final"]
    assert config["learning_rate"] == previous["learning_rate"] == r.mask.LEARNING_RATE


def test_stages_are_unique_and_test_answers_come_after_selection():
    jobs = r.stages()
    names, outputs = [j[0] for j in jobs], [j[3] for j in jobs]
    assert len(set(names)) == len(names) and len(set(outputs)) == len(outputs)
    assert names.index("select_M-43") < names.index("final_grpo_M-43") < names.index("report-43")
    assert names[-1] == "report-44" and outputs[-1].name == "summary.json"


def result(delta, low, high, seeds=(1, 1)):
    return {"delta_pp": delta, "ci_pp": [low, high], "by_seed_pp": dict(enumerate(seeds))}


@pytest.mark.parametrize("sft,grpo,label", [
    (result(10, 8, 12), result(8, 5, 10), "survives GRPO"),
    (result(10, 8, 12), result(3, 1, 5), "shrinks but survives GRPO"),
    (result(10, 8, 12), result(1, -1, 3), "erased by GRPO"),
    (result(10, 8, 12), result(4, -1, 9), "inconclusive"),
    (result(10, 8, 12), result(6, 1, 9, (13, -1)), "inconclusive"),
    (result(1, -1, 3), result(5, 3, 7), "no SFT difference to keep")])
def test_verdicts(sft, grpo, label):
    assert r.verdict(sft, grpo, .5)["verdict"] == label


def test_report_compares_before_and_after(tmp_path, monkeypatch):
    monkeypatch.setattr(r, "WORK", tmp_path / "work")
    monkeypatch.setattr(r, "REPORT", tmp_path / "report")
    monkeypatch.setattr(r.r37, "WORK", tmp_path / "work37")

    def save(path, right):
        r.write_json(path, {"rows": [{"id": str(i), "strict": i < right, "clear": i < right, "truncated": False,
                                      "source": "boxed", "n_tokens": 5} for i in range(1201)]})
    for seed in (43, 44):
        for arm, before, after in (("A", 700, 760), ("M", 820, 850), ("R", 690, 755)):
            save(r.WORK / "final" / f"sft_{arm}-{seed}.json", before)
            save(r.WORK / "final" / f"grpo_{arm}-{seed}.json", after)
            r.write_json(r.REPORT / f"selected_{arm}-{seed}.json",
                         {"candidates": [{"step": 100, "correct": 5}, {"step": 50, "correct": 4}]})
        for name, right in (("sft", 840), ("staged", 868), ("direct", 852)):
            save(r.r37.WORK / "final" / f"{name}-{seed}.json", right)
    r.report([43, 44], r.report_path([43, 44]))
    summary = load_config(r.REPORT / "summary.json")
    main = summary["comparisons"]["M_minus_A"]
    assert main["clear"] == {"kept_fraction": pytest.approx(.75), "verdict": "survives GRPO"}
    assert summary["after_grpo_versus_direct"]["A_minus_direct"]["clear"]["delta_pp"] < 0
    assert list(summary["dev_curves"]["M-43"]) == ["50", "100"]
