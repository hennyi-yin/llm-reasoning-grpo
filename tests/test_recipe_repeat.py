import pytest

from src import recipe_repeat as r
from src.common import load_config


def test_only_seed_and_paths_differ_from_round_39():
    for route in r.r39.ROUTES:
        ours, old = r.grpo_config(route, 43), r.r39.grpo_config(route)
        assert ours.pop("replication_seed") == ours["trainer"].pop("seed") == ours["trainer"].pop("data_seed") == 43
        assert old["trainer"].pop("seed") == old["trainer"].pop("data_seed") == 42
        assert (ours["model"] == "base") == (old["model"] == "base")
        for c in (ours, old):
            for key in ("model", "output_dir", "log_dir"):
                c.pop(key)
        assert ours == old


def test_stages_use_separate_outputs():
    jobs = r.stages()
    names, outputs = [j[0] for j in jobs], [j[3] for j in jobs]
    assert len(set(names)) == len(names) and len(set(outputs)) == len(outputs)
    assert names[0] == "prepare" and jobs[-1][3].name == "summary.json" and "report-43" in names
    order = ["train_H-43", "merge_H-43", "grpo_H-43", "grpo_direct-43", "grpo_F-43", "report-43", "train_H-44"]
    assert sorted(order, key=names.index) == order
    paths = [r.grpo_config(x, s)["output_dir"] for x in r.r39.ROUTES for s in (43, 44)]
    assert len(set(paths)) == 6


def test_epoch_rules(tmp_path, monkeypatch):
    monkeypatch.setattr(r, "WORK", tmp_path)

    def dev(name, strict, box):
        r.write_json(tmp_path / "dev" / f"{name}.json", {"rows": [
            {"strict": i < strict, "text": "\\boxed{1}" if i < box else "1"} for i in range(100)]})
    dev("H-43-1", 60, 100), dev("H-43-2", 70, 100), dev("F-43-1", 90, 94), dev("F-43-2", 10, 100), dev("F-44-1", 5, 95)
    assert (r.epoch("H-43"), r.epoch("F-43"), r.epoch("F-44")) == (2, 2, 1)


SCORES = {"sft_H": 660, "sft_F": 660, "grpo_H": 680, "grpo_F": 690, "grpo_direct": 780}


@pytest.mark.parametrize("change,p1,p2", [({}, True, True), ({"grpo_direct-44": 670}, False, True),
                                          ({"grpo_F-43": 600, "grpo_F-44": 600}, True, False)])
def test_report(tmp_path, monkeypatch, change, p1, p2):
    monkeypatch.setattr(r, "WORK", tmp_path / "new")
    monkeypatch.setattr(r.r39, "WORK", tmp_path / "old")

    def save(path, right):
        r.write_json(path, {"rows": [{"id": str(i), "strict": i < right, "clear": i < right, "truncated": False,
                                      "source": "boxed", "n_tokens": i, "text": "\\boxed{1}"} for i in range(1201)]})
    save(tmp_path / "old/final/start.json", 100)
    for name, right in SCORES.items():
        save(tmp_path / f"old/final/{name}.json", right)
        for s in (43, 44):
            save(tmp_path / f"new/final/{name}-{s}.json", change.get(f"{name}-{s}", right))
    monkeypatch.setattr(r, "epoch", lambda name: 1)
    r.report([43, 44], tmp_path / "summary.json")
    s = load_config(tmp_path / "summary.json")
    assert s["complete"] and len(s["counts"]) == 16 and s["counts"]["start"]["median_tokens"] == 600
    assert s["readings"] == {"P1_human_first_worse_than_direct": p1, "P2_sums_no_worse_than_human": p2}
    assert s["comparisons"]["grpo_H_minus_grpo_direct"]["seed_42"]["strict"]["delta_pp"] == pytest.approx(-100 / 12.01)
