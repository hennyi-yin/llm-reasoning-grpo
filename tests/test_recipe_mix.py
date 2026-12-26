import json

import pytest

from src import recipe_mix as r
from src.common import load_config


def test_grpo_changes_only_start_and_paths_from_round_38():
    ours, earlier = r.grpo_config("S-43", 43), r.r38.grpo_config("S-43", 43)
    assert ours["model"] == "checkpoints/recipe_mix/S-43-merged"
    for c in (ours, earlier):
        for key in ("model", "output_dir", "log_dir"):
            assert "recipe_mix" in c[key] or c is earlier
            del c[key]
        for key in ("result_dir", "output_path"):
            assert "recipe_mix" in c["selection"][key] or c is earlier
            del c["selection"][key]
    assert ours == earlier


def test_same_settings_as_the_rounds_it_is_compared_with():
    config = load_config(r.CFG)
    for other in (r.r37.CFG, r.r38.CFG):
        assert all(config[k] == load_config(other)[k] for k in ("seeds", "learning_rate", "final"))
    earlier = load_config(r.r42.CFG)
    assert config["learning_rate"] == earlier["learning_rate"] and set(config["seeds"]) <= set(earlier["seeds"])


def test_mixed_replaces_a_tenth():
    rows = [{"id": str(i), "question": f"q{i}", "human": "h", "self": "own"} for i in range(200)]
    pairs, own = r.mixed(rows, .1, 43)
    assert [q for q, _ in pairs] == [x["question"] for x in rows]
    assert len(own) == 20 and {q[1:] for q, a in pairs if a == "own"} == set(own)
    assert r.mixed(rows, .1, 43)[1] == own != r.mixed(rows, .1, 44)[1]


def test_stages():
    jobs = r.stages()
    names, outputs = [j[0] for j in jobs], [j[3] for j in jobs]
    assert len(set(names)) == len(names) == 2 * 5 + 2 * 9 and len(set(outputs)) == len(outputs)
    assert "train_S-43" not in names and names[0] == "merge_S-43" and outputs[-1].name == "summary.json"
    assert names.index("select_X-43") < names.index("final_grpo_X-43")


def test_lengths_keep_the_later_entry_of_a_repeated_step(tmp_path, monkeypatch):
    monkeypatch.setattr(r, "WORK", tmp_path)
    log = tmp_path / "logs/grpo-S-43/metrics.jsonl"
    log.parent.mkdir(parents=True)
    log.write_text("".join(json.dumps(x) + "\n" for x in (
        {"step": 1, "completions/mean_length": 100}, {"step": 100, "completions/mean_length": 900},
        {"step": 100, "completions/mean_length": 200}, {"step": 101, "completions/mean_length": 50},
        {"step": 600, "train_runtime": 5})))
    assert r.lengths("S-43") == [{"steps": "1-100", "mean_tokens": 150}, {"steps": "101-200", "mean_tokens": 50}]


def test_long_answers_are_judged_per_question():
    rows = [{"n_tokens": n, "clear": c} for n, c in ((70, True), (69, True), (140, False))]
    base = [{"n_tokens": n} for n in (100, 100, 200)]
    assert r.long_answers(rows, base, .7) == {"long_answers": 2, "long_and_clear": 1}


def result(delta, low, high, seeds):
    return {"delta_pp": delta, "ci_pp": [low, high], "by_seed_pp": dict(enumerate(seeds))}


HARM = result(-12, -14, -10, (-11, -13))


@pytest.mark.parametrize("before,after,label", [
    (HARM, result(-11, -13, -9, (-10, -12)), "not repaired"),
    (HARM, result(-5, -7, -3, (-4, -6)), "partly repaired"),
    (HARM, result(-1, -2.5, .5, (0, -2)), "repaired"),
    (HARM, result(-4, -6, -2, (-9, 1)), "unclear"),
    (result(-1, -2, 0, (-1, -1)), HARM, "no harm to repair")])
def test_repair(before, after, label):
    assert r.repair(before, after, 3)["verdict"] == label


def test_report(tmp_path, monkeypatch):
    monkeypatch.setattr(r, "WORK", tmp_path / "44")
    monkeypatch.setattr(r, "REPORT", tmp_path / "report")
    for module, name in ((r.r37, "37"), (r.r38, "38"), (r.r42, "42")):
        monkeypatch.setattr(module, "WORK", tmp_path / name)

    def save(folder, name, right):
        r.write_json(tmp_path / folder / "final" / f"{name}.json", {"rows": [
            {"id": str(i), "strict": i < right, "clear": i < right, "truncated": False, "source": "boxed",
             "n_tokens": 5} for i in range(1201)]})
    for s in (43, 44):
        for folder, name, right in (
                ("42", "base", 820), ("37", "direct", 850), ("37", "staged", 850), ("38", "sft_A", 650), ("38", "grpo_A", 680),
                ("42", "S", 700), ("44", "grpo_S", 720), ("44", "sft_X", 660), ("44", "grpo_X", 800)):
            save(folder, name if name == "base" else f"{name}-{s}", right)
    names = r.run_names()
    r.report(names[:1], r.report_path(names[0]))
    assert not load_config(r.report_path(names[0]))["complete"]
    r.report(names, r.report_path(names[-1]))
    summary = load_config(r.REPORT / "summary.json")
    s, x = (summary["routes"][a]["reading"] for a in "SX")
    assert summary["complete"] and s["verdict"] == "not repaired" and not s["gains_more_than_human"]
    assert x["verdict"] == "partly repaired" and x["gains_more_than_human"]
    assert summary["counts"]["grpo_X-43"]["long_answers"] == 1201
    extra = summary["routes"]["X"]["clear"]["gain_minus_human_gain"]
    assert extra["delta_pp"] == pytest.approx(100 * (140 - 30) / 1201)
