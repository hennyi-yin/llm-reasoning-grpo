"""Round 40: does SFT before GRPO help only when GRPO alone has nothing to learn from?

A study of OLMo-2-1B finds that human-solution SFT helps GRPO. Our first rounds, on
Qwen2.5-1.5B-Instruct, found that it hurts. This round starts from the untuned OLMo-2-1B
and gives three routes the same GRPO recipe:
Z  GRPO alone, no examples in the prompt
S  GRPO alone, three worked examples in the prompt
H  SFT on human solutions, then GRPO on Z's prompt
Predictions and the go rule for the gate are in docs/recipe-olmo.md.
"""
from __future__ import annotations

import argparse
import bisect
import functools
import json
import os
import random
import shutil

from . import recipe_controls as r36
from . import recipe_seeds as r37
from . import recipe_sft as r35
from .common import ROOT, load_config, sha256_file, write_json
from .extract import last_boxed, numeric_equal
from .prompts import build_messages

CFG = ROOT / "configs/recipe_olmo.yaml"
WORK = ROOT / "results/followup/work/recipe_olmo"
REPORT = ROOT / "results/recipe_olmo"
STARTS = {p: f"checkpoints/recipe_olmo/start-{p}" for p in ("Z", "S")}  # one per prompt
MERGED = "checkpoints/recipe_olmo/H-merged"
TEMPLATE = "configs/grpo_self_sft.yaml"
ROUTES = ("H", "Z", "S")  # the run order: the main pair first
FINALS = ("start_Z", "start_S", "sft_H", *(f"grpo_{x}" for x in ROUTES))
STOP = "Question:"  # an untuned model answers and then invents the next question
# Plain text, written as a chat template so that all shared code builds the same prompt.
TURNS = ("{% for m in messages %}"
         "{{ 'Question: ' + m['content'] + '\\nAnswer:' if m['role'] == 'user' else ' ' + m['content'] + eos_token }}"
         "{% endfor %}")


def chat_template(examples: list[dict]) -> str:
    """The examples stand in the template as literal text, in the form of a finished turn."""
    shown = "".join(f"Question: {build_messages(x['question'])[0]['content']}\nAnswer: {x['human']}\n\n"
                    for x in examples)
    if any(mark in shown for mark in ("{{", "{%", "{#")):
        raise ValueError("An example contains template syntax")
    return shown + TURNS


def decision() -> dict:
    """The recorded decision with only the starting model replaced."""
    from . import protocol
    return {**protocol.require_memory_decision(), "model_id": str(ROOT / STARTS["Z"]), "revision": None}


def until_stop(ids: list[int], decode) -> list[int]:
    """The tokens up to and including the one that completes STOP, as a server would return."""
    if STOP not in decode(ids):
        return ids
    return ids[:bisect.bisect_left(range(len(ids) + 1), True, key=lambda n: STOP in decode(ids[:n]))]


def stopping(resume_safe_trainer):
    """Continuous batching has no stop strings, so cut each rollout where it would have stopped."""
    def build(base_trainer):
        class StoppingGRPOTrainer(resume_safe_trainer(base_trainer)):
            def _generate_single_turn(self, *args, **kwargs):
                completions, logprobs = super()._generate_single_turn(*args, **kwargs)
                if logprobs is not None:
                    raise RuntimeError("Expected rollouts without log-probabilities")
                return [until_stop(list(ids), self._tokenizer.decode) for ids in completions], None
        return StoppingGRPOTrainer
    return build


def use_olmo(evaluating: bool):
    """Point the shared code of this process at round 40's model, prompt and stop string."""
    from . import merge, train_grpo, training
    for module in (training, merge, train_grpo):
        module.memory_decision = decision
    train_grpo.resume_safe_trainer = stopping(train_grpo.resume_safe_trainer)
    if evaluating:
        # A forked engine would inherit the wrapped name, and it needs the class itself.
        os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
        import vllm
        original = vllm.SamplingParams
        getattr(vllm, "LLM")  # loads the modules that need the class itself, before it is wrapped
        vllm.SamplingParams = functools.partial(original, stop=[STOP])


def examples(rows: list[dict], count: int, seed: int) -> list[dict]:
    return [{k: x[k] for k in ("id", "question", "human")} for x in random.Random(seed).sample(rows, count)]


def prepare():
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    from .data import load_items

    config = load_config(CFG)
    spec = config["start"]
    source = ROOT / snapshot_download(spec["weights"], revision=spec["revision"],
                                      allow_patterns=["*.json", "*.safetensors", "merges.txt"])
    shown = examples(r36.round35_rows(), config["shots"], config["seed"])
    questions = [x["question"] for split in ("train", "dev") for x in load_items("gsm8k", split)]
    questions += [x["question"] for x in r36.final_items(config)]
    settings, longest = load_config("configs/eval.yaml"), {}
    for prompt, relative in STARTS.items():
        target = ROOT / relative
        shutil.rmtree(target, ignore_errors=True)
        target.mkdir(parents=True)
        for path in source.iterdir():
            if not path.is_file() or path.name in ("tokenizer_config.json", "chat_template.jinja"):
                continue
            if prompt == "S" and path.suffix == ".safetensors":
                os.link(ROOT / STARTS["Z"] / path.name, target / path.name)
            else:
                shutil.copyfile(path, target / path.name)
        write_json(target / "tokenizer_config.json",
                   {**load_config(source / "tokenizer_config.json"), "eos_token": spec["end"],
                    "chat_template": chat_template(shown if prompt == "S" else [])})
        # The merge and GRPO code accept a local starting model only with a lineage record.
        write_json(target / "merge_manifest.json", {"selected_model_id": str(ROOT / STARTS["Z"]),
                                                    "selected_revision": None, "prompt": prompt, **spec})
        tokenizer = AutoTokenizer.from_pretrained(target)
        if tokenizer.eos_token != spec["end"] or tokenizer.pad_token in (None, tokenizer.eos_token):
            raise ValueError("Unexpected end or padding token")
        longest[prompt] = max(len(tokenizer.apply_chat_template(
            build_messages(q), add_generation_prompt=True, tokenize=True, return_dict=False)) for q in questions)
        if longest[prompt] + settings["max_tokens"]["gsm8k"] > settings["max_model_len"]:
            raise ValueError(f"Prompt {prompt} leaves too little room for an answer")
    write_json(WORK / "prepared.json", {
        **spec, "examples": shown, "longest_prompt_tokens": longest,
        "sha256": {p: {f.name: sha256_file(f) for f in sorted((ROOT / STARTS[p]).iterdir())} for p in STARTS}})


def sample_gate(prompt: str):
    """What GRPO would see at its first step: training-style samples on dev questions."""
    from vllm import LLM, SamplingParams
    from .data import load_items

    config, trainer = load_config(CFG), load_config(TEMPLATE)["trainer"]
    c = config["gate"]
    items = random.Random(config["seed"]).sample(load_items("gsm8k", "dev"), c["questions"])
    llm = LLM(model=str(ROOT / STARTS[prompt]), dtype="bfloat16", seed=config["seed"],
              max_model_len=2048, gpu_memory_utilization=0.65)
    params = [SamplingParams(n=trainer["num_generations"], temperature=trainer["temperature"], top_p=1.0, top_k=-1,
                             max_tokens=trainer["max_completion_length"], seed=400_000 + i * trainer["num_generations"])
              for i in range(len(items))]
    outputs = llm.chat([build_messages(x["question"]) for x in items], params)
    write_json(WORK / "gate" / f"{prompt}.json", {"rows": [
        {"id": x["id"], "gold": x["gold"],
         "samples": [{"text": s.text, "finish_reason": s.finish_reason, "n_tokens": len(s.token_ids)}
                     for s in o.outputs]} for x, o in zip(items, outputs, strict=True)]})


def gate_summary(rows: list[dict]) -> dict:
    samples = [s for x in rows for s in x["samples"]]
    right = [[numeric_equal(last_boxed(s["text"]), x["gold"]) for s in x["samples"]] for x in rows]
    return {"questions": len(rows), "samples": len(samples),
            "strict": sum(map(sum, right)) / len(samples),
            "mixed_groups": sum(0 < sum(g) < len(g) for g in right) / len(right),
            "boxed": boxed(samples), "stopped": sum(s["finish_reason"] == "stop" for s in samples) / len(samples),
            "mean_tokens": sum(s["n_tokens"] for s in samples) / len(samples)}


def check_gate():
    c = load_config(CFG)["gate"]
    found = {p: gate_summary(load_config(WORK / "gate" / f"{p}.json")["rows"]) for p in STARTS}
    go = found["Z"]["strict"] < c["max_strict_Z"] and found["S"]["strict"] >= c["min_strict_S"]
    result = {"rule": c, "prompts": found, "go": go}
    write_json(REPORT / "gate.json", result)
    print(json.dumps(result, indent=2), flush=True)
    if not go:
        raise SystemExit("The gate is closed: the two prompts do not start where the test needs them")
    write_json(WORK / "gate_passed.json", result)


def train():
    pairs = [(x["question"], x["human"]) for x in r36.round35_rows()]
    config = load_config(CFG)
    r35.fit("H", pairs, config["learning_rate"], config["seed"], WORK,
            {"train_sha256": sha256_file(r35.WORK / "train.json")})


def boxed(rows: list[dict]) -> float:
    return sum(last_boxed(x["text"]) is not None for x in rows) / len(rows)


def sft_adapter():
    return r35.checkpoints("H", WORK)[r37.better_epoch(WORK, "H") - 1]


def merge_h():
    from .merge import merge
    from .select_checkpoint import artifact_fingerprint, relative_path
    adapter, target = sft_adapter(), ROOT / MERGED
    if not (target / "merge_manifest.json").is_file():
        shutil.rmtree(target, ignore_errors=True)  # only ever a partial merge of ours
        merge(decision()["model_id"], str(adapter), MERGED, None,
              {"split": "dev", "checkpoint": relative_path(adapter),
               "artifact_sha256": artifact_fingerprint(adapter), "source": "round 40 route H"})
    write_json(WORK / "merged_H.json", load_config(target / "merge_manifest.json"))


def start_of(route: str) -> str:
    return MERGED if route == "H" else STARTS[route]


def grpo_config(route: str) -> dict:
    """The original GRPO recipe, shortened, rewarding only a correct boxed answer."""
    config = load_config(TEMPLATE)
    config.update(model=start_of(route), output_dir=f"checkpoints/recipe_olmo/grpo-{route}",
                  log_dir=f"results/followup/work/recipe_olmo/logs/grpo-{route}")
    # Weight 0 keeps the format reward in the logs without training on it.
    config["trainer"].update(max_steps=load_config(CFG)["grpo_steps"], reward_weights=[1.0, 0.0])
    return config


def config_path(route: str) -> str:
    path, config = WORK / "configs" / f"{route}.json", grpo_config(route)
    if path.exists() and load_config(path) != config:
        raise ValueError(f"{path.name} changed since the run started")
    if not path.exists():
        write_json(path, config)
    return path.relative_to(ROOT).as_posix()


def final(name: str):
    """GSM1k answers of one of FINALS, each on its own route's prompt; GRPO at its last step."""
    phase, _, route = name.partition("_")
    model, adapter = start_of(route), None
    if phase == "sft":
        model, adapter = STARTS["Z"], sft_adapter()
    elif phase == "grpo":
        config = grpo_config(route)
        adapter = ROOT / config["output_dir"] / f"checkpoint-{config['trainer']['max_steps']}"
    r36.score_final(WORK / "final" / f"{name}.json", str(ROOT / model), None, adapter,
                    r36.final_items(load_config(CFG)))


def reward_curve(route: str, width: int = 50) -> list[dict]:
    path = WORK / "logs" / f"grpo-{route}" / "metrics.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.is_file() else []
    result = []
    for end in range(width, load_config(CFG)["grpo_steps"] + 1, width):
        # A resumed run logs some steps twice; the later entry is the one that counted.
        part = {x["step"]: x for x in rows if end - width < x["step"] <= end and "rewards/correctness_reward/mean" in x}
        if part:
            result.append({"steps": f"{end - width + 1}-{end}", **{
                k: sum(float(x[f"rewards/{k}_reward/mean"]) for x in part.values()) / len(part)
                for k in ("correctness", "format")}})
    return result


def readings(counts: dict, compared: dict, config: dict) -> dict:
    """The predictions and failure rules of docs/recipe-olmo.md, on the strict score."""
    result, c = {}, config["predictions"]
    share = {n: 100 * x["strict"] / x["n"] for n, x in counts.items()}
    if "grpo_H_minus_grpo_Z" in compared:
        result["P1_human_first_beats_no_examples"] = compared["grpo_H_minus_grpo_Z"]["strict"]["ci_pp"][0] > 0
        result["no_signal_mechanism_wrong"] = (result["P1_human_first_beats_no_examples"]
                                               and counts["grpo_Z"]["boxed"] > c["boxed_solved"])
    if "grpo_H_minus_grpo_S" in compared:
        low, high = compared["grpo_H_minus_grpo_S"]["strict"]["ci_pp"]
        result["human_first_versus_examples"] = "beats" if low > 0 else "loses" if high < 0 else "not shown to beat"
        result["P2_human_first_does_not_beat_examples"] = low <= 0
    if {"grpo_Z", "grpo_S", "start_S"} <= counts.keys():
        result["P3_Z_stalls"] = share["grpo_Z"] < c["stalled_pp"]
        result["P3_S_learns"] = share["grpo_S"] - share["start_S"] >= c["learned_pp"]
    if {"P1_human_first_beats_no_examples", "P2_human_first_does_not_beat_examples"} <= result.keys():
        result["account_fails"] = not (result["P1_human_first_beats_no_examples"]
                                       and result["P2_human_first_does_not_beat_examples"])
    return result


def report(output, required: bool = True):
    import statistics
    runs = {n: load_config(WORK / "final" / f"{n}.json")["rows"] for n in FINALS
            if required or (WORK / "final" / f"{n}.json").is_file()}
    config = load_config(CFG)
    counts = {n: {**r36.counts(rows), "boxed": boxed(rows), "median_tokens": statistics.median(
        x["n_tokens"] for x in rows)} for n, rows in runs.items()}
    pairs = (("grpo_Z", "grpo_H"), ("grpo_S", "grpo_H"), ("grpo_Z", "grpo_S"), ("start_Z", "sft_H"),
             ("start_Z", "grpo_Z"), ("start_S", "grpo_S"), ("sft_H", "grpo_H"))
    compared = {f"{b}_minus_{a}": r36.compare(runs[a], runs[b]) for a, b in pairs if a in runs and b in runs}
    dev = {p.stem: r36.counts(r36.read_dev(p)) for p in sorted((WORK / "dev").glob("*.json"))}
    gate = WORK / "gate_passed.json"
    result = {"dataset": "GSM1k, deduplicated against GSM8K", "complete": len(runs) == len(FINALS),
              "start": config["start"], "grpo_steps": config["grpo_steps"], "seed": config["seed"],
              "gate": load_config(gate) if gate.is_file() else None, "counts": counts, "comparisons": compared,
              "dev": dev, "rewards": {x: reward_curve(x) for x in ROUTES},
              "readings": readings(counts, compared, config)}
    write_json(output, result)
    print(json.dumps(result, indent=2), flush=True)


def stages() -> list:
    jobs, module = [], "src.recipe_olmo"

    def add(name, args, output, gpu=True):
        jobs.append((name, module, args, output, gpu))

    def add_final(name):
        add(f"final_{name}", ["final", "--name", name], WORK / "final" / f"{name}.json")
    add("prepare", ["prepare"], WORK / "prepared.json", False)
    for prompt in STARTS:
        add(f"gate_{prompt}", ["gate", "--name", prompt], WORK / "gate" / f"{prompt}.json")
    add("gate_check", ["gate-check"], WORK / "gate_passed.json", False)
    for prompt in STARTS:
        add_final(f"start_{prompt}")
    add("train_H", ["train"], WORK / "train_H.json")
    for epoch in (1, 2):
        add(f"dev_H-{epoch}", ["dev", "--name", f"H-{epoch}"], WORK / "dev" / f"H-{epoch}.json")
    add("merge_H", ["merge"], WORK / "merged_H.json", False)
    add_final("sft_H")
    for route in ROUTES:
        add(f"grpo_{route}", ["grpo", "--name", route], WORK / f"grpo_{route}.json")
        add_final(f"grpo_{route}")
        if route != ROUTES[-1]:
            add(f"report_{route}", ["report", "--name", route], REPORT / f"through_{route}.json", False)
    add("report", ["report"], REPORT / "summary.json", False)
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "gate", "gate-check", "dev", "train", "merge", "grpo",
                                          "final", "report"))
    parser.add_argument("--name")
    args = parser.parse_args()
    if args.stage == "prepare":
        return prepare()
    if args.stage == "gate-check":
        return check_gate()
    if args.stage == "report":
        return report(REPORT / (f"through_{args.name}.json" if args.name else "summary.json"), not args.name)
    if args.stage in ("gate", "dev", "grpo", "final") and not args.name:
        parser.error("this stage needs --name")
    use_olmo(evaluating=args.stage in ("gate", "dev", "final"))
    if args.stage == "gate":
        sample_gate(args.name)
    elif args.stage == "dev":
        r35.score_dev(args.name, r35.checkpoints("H", WORK)[int(args.name.removeprefix("H-")) - 1], WORK)
    elif args.stage == "train":
        train()
    elif args.stage == "merge":
        merge_h()
    elif args.stage == "grpo":
        r36.run_grpo(config_path(args.name), WORK / f"grpo_{args.name}.json")
    else:
        final(args.name)


if __name__ == "__main__":
    main()
