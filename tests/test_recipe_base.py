import copy

import pytest

from src import recipe_base as r
from src.common import load_config


def test_only_model_length_and_paths_differ_from_the_grpo_recipe():
    original = load_config("configs/grpo_no_sft.yaml")
    for route in r.ROUTES:
        ours, base = r.grpo_config(route), copy.deepcopy(original)
        assert ours["trainer"].pop("max_steps") == 300 and base["trainer"].pop("max_steps") == 600
        assert (ours["model"] == "base") == (route == "direct")
        for c in (ours, base):
            for key in ("model", "output_dir", "log_dir", "selection"):
                c.pop(key)
        assert ours == base


def test_same_sft_and_final_settings_as_before():
    config, earlier = load_config(r.CFG), load_config(r.r37.CFG)
    assert config["learning_rate"] == earlier["learning_rate"] and config["final"] == earlier["final"]
    assert config["start"]["chat_revision"] == load_config("configs/memory_decision.json")["revision"]


def test_format_sums_give_60_steps_and_are_right():
    pairs = r.format_pairs(load_config(r.CFG)["format_sft"]["repeats"])
    assert r.r35.expected_steps(len(pairs), load_config("configs/sft.yaml")["trainer"]) == 60
    for question, reply in pairs[:8]:
        a, b = (int(x) for x in question.removeprefix("What is ").rstrip("?").split(" + "))
        assert r.last_boxed(reply) == str(a + b)


def test_decision_reaches_the_shared_code(monkeypatch):
    from src import merge, protocol, train_grpo, training
    for module in (training, merge, train_grpo):
        monkeypatch.setattr(module, "memory_decision", module.memory_decision)
    monkeypatch.setattr(protocol, "require_memory_decision", lambda: {"model_id": "x", "revision": "y", "plan": "B"})
    r.use_start_model()
    for module in (training, merge, train_grpo):
        found = module.memory_decision()
        assert found["model_id"].endswith(r.START) and found["revision"] is None and found["plan"] == "B"
    assert training.resolve_model(r.grpo_config("direct"), found) == (found["model_id"], None)


def test_stages():
    jobs = r.stages()
    names, outputs = [j[0] for j in jobs], [j[3] for j in jobs]
    assert len(set(names)) == len(names) and len(set(outputs)) == len(outputs)
    assert names[0] == "prepare" and names[-1] == "report"
    assert names.index("merge_H") < names.index("grpo_H") < names.index("grpo_direct") < names.index("grpo_F")


def save(path, right, total, box=True):
    text = "\\boxed{1}" if box else "1"
    r.write_json(path, {"rows": [{"id": str(i), "strict": i < right, "clear": i < right, "truncated": False,
                                  "source": "boxed", "n_tokens": 5, "text": text, "candidate": "1", "gold": "1"}
                                 for i in range(total)]})


def run_report(tmp_path, monkeypatch, scores, boxes):
    monkeypatch.setattr(r, "WORK", tmp_path / "work")
    for name, right in scores.items():
        save(r.WORK / "final" / f"{name}.json", right, 1201, boxes.get(name, True))
    for name in ("start", "H-1", "H-2", "F-1", "F-2"):
        save(r.WORK / "dev" / f"{name}.json", 300, 500)
    r.report(tmp_path / "summary.json", required=len(scores) == 6)
    return load_config(tmp_path / "summary.json")


SCORES = {"start": 100, "sft_H": 700, "sft_F": 600, "grpo_direct": 500, "grpo_H": 750, "grpo_F": 760}


@pytest.mark.parametrize("change,boxes,key,value", [
    ({}, {"start": False, "grpo_direct": False}, "P3_wins_only_without_format", True),
    ({}, {"start": False, "grpo_direct": False}, "P2_format_matches_human", True),
    ({}, {"start": False}, "account_fails_on_direct", True),
    ({"grpo_F": 600}, {"start": False}, "account_fails_on_format", True),
    ({"grpo_direct": 900}, {"start": False}, "account_fails_on_direct", False)])
def test_readings(tmp_path, monkeypatch, change, boxes, key, value):
    s = run_report(tmp_path, monkeypatch, SCORES | change, boxes)
    assert s["complete"] and s["readings"]["format_gap_at_start"] and s["readings"]["P1_human_sft_helps"]
    assert s["readings"][key] == value and s["epochs"] == {"H": 1, "F": 1}


def test_partial_report(tmp_path, monkeypatch):
    s = run_report(tmp_path, monkeypatch, {"start": 100, "sft_H": 700}, {"start": False})
    assert not s["complete"] and set(s["readings"]) == {"format_gap_at_start", "P1_human_sft_helps"}


def test_chat_template_keeps_the_prompt_and_ends_answers_with_a_learnable_token():
    from src.prompts import build_messages
    jinja2 = pytest.importorskip("jinja2")
    render = jinja2.Environment().from_string(r.CHAT_TEMPLATE).render
    messages = build_messages("How many?")
    prompt = render(messages=messages, add_generation_prompt=True)
    assert prompt == ("<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant."
                      f"<|im_end|>\n<|im_start|>user\n{messages[0]['content']}<|im_end|>\n<|im_start|>assistant\n")
    full = render(messages=messages + [{"role": "assistant", "content": "Two."}])
    assert full == prompt + "Two." + r.END
