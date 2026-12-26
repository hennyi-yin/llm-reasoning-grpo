"""Could GRPO make short answers longer again?

Samples the model after SFT on human solutions as GRPO does, and asks two things: does it ever
write a long answer, and are longer answers to the same question right more often? Inference
only, on dev questions. Rules are in docs/length-signal.md.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from math import comb
from pathlib import Path
from statistics import mean, median

from . import length_check
from .common import ROOT, load_config, sha256_file, write_json
from .extract import last_boxed, numeric_equal

WORK = ROOT / "results/followup/work/length_signal"
REPORT = ROOT / "results/length_signal"
MODELS = ("base", "A")
SAMPLES, GROUP, DRAWS = 32, 8, 10_000
LONG = 0.70         # of the base model's median length for the same question
RARE_GROUPS = 0.10  # below this share of groups of 8 with a long answer, GRPO hardly sees one


def generate(adapters: dict, work: Path):
    """Samples of each model; None stands for the original model."""
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    from .data import load_items
    from .prompts import build_messages
    from .training import memory_decision, pinned_local_model

    decision, trainer = memory_decision(), load_config("configs/grpo_self_sft.yaml")["trainer"]
    items = load_items("gsm8k", "dev")
    llm = LLM(model=pinned_local_model(decision["model_id"], decision["revision"]), dtype="bfloat16", seed=0,
              max_model_len=1536, enable_lora=True, max_lora_rank=16, gpu_memory_utilization=0.65)
    params = [SamplingParams(n=SAMPLES, temperature=trainer["temperature"], top_p=1.0, top_k=-1,
                             max_tokens=trainer["max_completion_length"], seed=600_000 + i * SAMPLES)
              for i in range(len(items))]
    for number, (model, adapter) in enumerate(adapters.items(), 1):
        path = work / f"{model}.json"
        if path.exists():
            continue
        outputs = llm.chat([build_messages(x["question"]) for x in items], params,
                           lora_request=LoRARequest(model, number, str(adapter)) if adapter else None)
        write_json(path, {"rows": [{"id": x["id"], "gold": x["gold"], "samples": [
            {"text": s.text, "finish_reason": s.finish_reason, "n_tokens": len(s.token_ids),
             "right": numeric_equal(last_boxed(s.text), x["gold"])} for s in o.outputs]}
            for x, o in zip(items, outputs, strict=True)]})


def interval(values: list[float], seed: int = 0) -> dict:
    """Mean over questions, with a 95% interval from resampling them."""
    if not values:
        return {"questions": 0, "mean": None, "ci": None}
    rng = random.Random(seed)
    draws = sorted(mean(rng.choices(values, k=len(values))) for _ in range(DRAWS))
    return {"questions": len(values), "mean": mean(values), "ci": [draws[int(.025 * DRAWS)], draws[int(.975 * DRAWS)]]}


def length_push(rows: list[dict], finished_only: bool) -> dict:
    """For each question with right and wrong samples: how much longer the right ones are, in log tokens."""
    result = {}
    for x in rows:
        samples = [s for s in x["samples"] if s["finish_reason"] == "stop" or not finished_only]
        by = {r: [math.log(s["n_tokens"]) for s in samples if s["right"] is r] for r in (True, False)}
        if by[True] and by[False]:
            result[x["id"]] = mean(by[True]) - mean(by[False])
    return result


def judge(rows: dict) -> dict:
    if [x["id"] for x in rows["base"]] != [x["id"] for x in rows["A"]]:
        raise ValueError("Questions are not paired")
    result = {"questions": len(rows["A"]), "samples": SAMPLES}
    limit = {x["id"]: LONG * median(s["n_tokens"] for s in x["samples"]) for x in rows["base"]}
    for model in MODELS:
        samples = [(s, x["id"]) for x in rows[model] for s in x["samples"]]
        long = [sum(s["n_tokens"] >= limit[x["id"]] for s in x["samples"]) for x in rows[model]]
        right = {k: [s["right"] for s, i in samples if (s["n_tokens"] >= limit[i]) is k] for k in (True, False)}
        result[model] = {
            "right": mean(s["right"] for s, _ in samples), "median_tokens": median(s["n_tokens"] for s, _ in samples),
            "cut": mean(s["finish_reason"] == "length" for s, _ in samples),
            "long_answers": sum(long) / len(samples),
            "groups_with_a_long_answer": mean(1 - comb(SAMPLES - n, GROUP) / comb(SAMPLES, GROUP) for n in long),
            # Across questions, so harder questions can hide or fake an effect. The push below does not mix them.
            "right_if_long": mean(right[True]) if right[True] else None,
            "right_if_short": mean(right[False]) if right[False] else None,
            "push": interval([*length_push(rows[model], False).values()]),
            "push_finished_only": interval([*length_push(rows[model], True).values()])}
    tried = result["A"]["groups_with_a_long_answer"] >= RARE_GROUPS
    push, clean = (result["A"][k]["ci"] for k in ("push", "push_finished_only"))
    rewarded = push is not None and clean is not None and push[0] > 0 and clean[0] > 0
    result["reading"] = {"long_answers_tried": tried, "longer_is_rewarded": rewarded}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round35", type=Path, required=True)
    parser.add_argument("--round37", type=Path, required=True)
    args = parser.parse_args()
    generate({"base": None, "A": length_check.adapters(args.round35, args.round37)["A"]}, WORK)
    files = {m: WORK / f"{m}.json" for m in MODELS}
    result = {**judge({m: load_config(p)["rows"] for m, p in files.items()}),
              "sha256": {m: sha256_file(p) for m, p in files.items()}}
    write_json(REPORT / "summary.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
