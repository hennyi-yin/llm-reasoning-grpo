import copy

import pytest

from src import recipe_olmo as r
from src.common import load_config
from src.prompts import build_messages


def test_only_model_length_reward_and_paths_differ_from_the_grpo_recipe():
    original = load_config("configs/grpo_no_sft.yaml")
    for route in r.ROUTES:
        ours, base = r.grpo_config(route), copy.deepcopy(original)
        assert ours["model"] == r.start_of(route)
        assert ours["trainer"].pop("max_steps") == 300 and base["trainer"].pop("max_steps") == 600
        assert ours["trainer"].pop("reward_weights") == [1.0, 0.0] and base["trainer"].pop("reward_weights") == [1, 1]
        for c in (ours, base):
            for key in ("model", "output_dir", "log_dir", "selection"):
                c.pop(key)
        assert ours == base


def test_same_sft_and_final_settings_as_before():
    config, earlier = load_config(r.CFG), load_config(r.r37.CFG)
    assert config["learning_rate"] == earlier["learning_rate"] and config["final"] == earlier["final"]


def render(template, messages):
    sandbox = pytest.importorskip("jinja2.sandbox")
    env = sandbox.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)  # as transformers does
    return env.from_string(template).render(messages=messages, eos_token="<|endoftext|>", add_generation_prompt=True)


def test_prompts_are_plain_text_and_differ_only_by_the_examples():
    shown = [{"question": f"Q{i}'s {{x}}?", "human": f"1 + {i}\nThe final answer is \\boxed{{{i}}}."} for i in range(3)]
    messages = build_messages("How many?")
    zero, three = (render(r.chat_template(x), messages) for x in ([], shown))
    assert zero == f"Question: {messages[0]['content']}\nAnswer:"
    assert three.endswith("\n\n" + zero) and three.count(r.STOP) == 4
    assert three.startswith(f"Question: {build_messages(shown[0]['question'])[0]['content']}\nAnswer: 1 + 0\n"
                            "The final answer is \\boxed{0}.\n\nQuestion: ")
    answered = messages + [{"role": "assistant", "content": "Two."}]
    assert render(r.chat_template([]), answered) == zero + " Two.<|endoftext|>"
    with pytest.raises(ValueError):
        r.chat_template([{"question": "{{x}}", "human": "1"}])


def test_rollouts_are_cut_at_the_token_that_completes_the_stop_string():
    pieces = ["Answer", " 4", "\n", "Quest", "ion", ": more", " Question:", " end"]

    def decode(ids):
        return "".join(pieces[i] for i in ids)
    assert r.until_stop(list(range(8)), decode) == [0, 1, 2, 3, 4, 5]
    assert r.until_stop([0, 1, 7], decode) == [0, 1, 7]
    assert r.until_stop([6], decode) == [6]


def test_trainer_cuts_rollouts():
    class Base:
        class _tokenizer:
            decode = staticmethod(lambda ids: "".join(ids))

        def _generate_single_turn(self, prompts):
            return [("a", "Question:", "b"), ("c",)], None
    trainer = r.stopping(lambda base: base)(Base)()
    assert trainer._generate_single_turn([]) == ([["a", "Question:"], ["c"]], None)


def test_decision_reaches_the_shared_code(monkeypatch):
    from src import merge, protocol, train_grpo, training
    for module in (training, merge, train_grpo):
        monkeypatch.setattr(module, "memory_decision", module.memory_decision)
    monkeypatch.setattr(train_grpo, "resume_safe_trainer", train_grpo.resume_safe_trainer)
    monkeypatch.setattr(protocol, "require_memory_decision", lambda: {"model_id": "x", "revision": "y", "plan": "B"})
    r.use_olmo(evaluating=False)
    for module in (training, merge, train_grpo):
        found = module.memory_decision()
        assert found["model_id"].endswith(r.STARTS["Z"]) and found["revision"] is None and found["plan"] == "B"


def test_stop_string_is_added_after_vllm_has_loaded(monkeypatch):
    import os
    import sys
    import types
    from src import merge, train_grpo, training
    for module in (training, merge, train_grpo):
        monkeypatch.setattr(module, "memory_decision", module.memory_decision)
    monkeypatch.setattr(train_grpo, "resume_safe_trainer", train_grpo.resume_safe_trainer)

    class LazyModule(types.ModuleType):
        def __getattr__(self, name):  # the real module needs the class when it loads LLM
            if name != "LLM":
                raise AttributeError(name)
            assert isinstance(self.SamplingParams, type)
            self.LLM = object
            return object
    fake = LazyModule("vllm")
    fake.SamplingParams = type("SamplingParams", (), {"__init__": lambda self, **k: self.__dict__.update(k)})
    monkeypatch.setitem(sys.modules, "vllm", fake)
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "fork")
    r.use_olmo(evaluating=True)
    assert os.environ["VLLM_WORKER_MULTIPROC_METHOD"] == "spawn"  # the engine must not inherit the wrapper
    assert "LLM" in vars(fake) and vars(fake.SamplingParams(n=8)) == {"n": 8, "stop": [r.STOP]}


def test_stages():
    jobs = r.stages()
    names, outputs = [j[0] for j in jobs], [j[3] for j in jobs]
    assert len(set(names)) == len(names) and len(set(outputs)) == len(outputs)
    assert names[0] == "prepare" and names[-1] == "report"
    order = ["gate_check", "train_H", "merge_H", "grpo_H", "grpo_Z", "grpo_S"]
    assert sorted(order, key=names.index) == order


def gate_rows(right_per_group):
    return {"rows": [{"id": str(i), "gold": "1", "samples": [
        {"text": "\\boxed{1}" if j < n else "1", "finish_reason": "stop", "n_tokens": 4} for j in range(8)]}
        for i, n in enumerate(right_per_group)]}


@pytest.mark.parametrize("zero,three,go", [([0] * 9 + [1], [1] * 10, True), ([1] * 10, [1] * 10, False),
                                           ([0] * 10, [0] * 9 + [7], False)])
def test_gate(tmp_path, monkeypatch, zero, three, go):
    monkeypatch.setattr(r, "WORK", tmp_path / "work")
    monkeypatch.setattr(r, "REPORT", tmp_path / "report")
    r.write_json(r.WORK / "gate/Z.json", gate_rows(zero))
    r.write_json(r.WORK / "gate/S.json", gate_rows(three))
    if go:
        r.check_gate()
    else:
        with pytest.raises(SystemExit):
            r.check_gate()
    result = load_config(r.REPORT / "gate.json")
    assert result["go"] == go == (r.WORK / "gate_passed.json").is_file()
    assert result["prompts"]["Z"]["mixed_groups"] == sum(0 < n < 8 for n in zero) / 10


SCORES = {"start_Z": 1, "start_S": 200, "sft_H": 300, "grpo_H": 400, "grpo_Z": 5, "grpo_S": 500}


def run_report(tmp_path, monkeypatch, scores, boxed=1201):
    monkeypatch.setattr(r, "WORK", tmp_path / "work")
    for name, right in scores.items():
        r.write_json(r.WORK / "final" / f"{name}.json", {"rows": [
            {"id": str(i), "strict": i < right, "clear": i < right, "truncated": False, "source": "boxed",
             "n_tokens": 5, "text": "\\boxed{1}" if i < boxed else "1"} for i in range(1201)]})
    r.report(tmp_path / "summary.json", required=len(scores) == 6)
    return load_config(tmp_path / "summary.json")


@pytest.mark.parametrize("change,boxed,expected", [
    ({}, 600, {"account_fails": False, "P3_Z_stalls": True, "P3_S_learns": True,
               "human_first_versus_examples": "loses", "no_signal_mechanism_wrong": False}),
    ({}, 1201, {"account_fails": False, "no_signal_mechanism_wrong": True}),
    ({"grpo_Z": 400}, 600, {"account_fails": True, "P3_Z_stalls": False}),
    ({"grpo_S": 300}, 600, {"account_fails": True, "human_first_versus_examples": "beats", "P3_S_learns": False}),
    ({"grpo_S": 400}, 600, {"account_fails": False, "human_first_versus_examples": "not shown to beat"})])
def test_readings(tmp_path, monkeypatch, change, boxed, expected):
    s = run_report(tmp_path, monkeypatch, SCORES | change, boxed)
    assert s["complete"] and expected.items() <= s["readings"].items()


def test_partial_report_and_rewards(tmp_path, monkeypatch):
    log = tmp_path / "work/logs/grpo-H/metrics.jsonl"
    log.parent.mkdir(parents=True)
    log.write_text("".join(r.json.dumps({"step": s, "rewards/correctness_reward/mean": v,
                                         "rewards/format_reward/mean": .1}) + "\n"
                           for s, v in ((5, 9), (5, .2), (50, .4), (55, 1))) + '{"step": 60, "train_loss": 1}\n')
    s = run_report(tmp_path, monkeypatch, {k: SCORES[k] for k in ("start_Z", "sft_H", "grpo_H")})
    assert not s["complete"] and s["readings"] == {} and s["gate"] is None
    assert [(x["steps"], round(x["correctness"], 6)) for x in s["rewards"]["H"]] == [("1-50", .3), ("51-100", 1)]
