"""Start one model's answer with the other model's first words, then let it continue.

The question, controls and decision rule are in docs/first-words.md. Inference only.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

from .common import ROOT, load_config, sha256_file, write_json
from .surprise_lenses import question_numbers, values

LENGTHS = (4, 8, 16, 32)
MAIN = 16
FIXED = "To solve this problem, we need to follow these steps one at a time:\n\n"
PLAIN = ("fixed", "own_question", "other_question")
WORK = ROOT / "results/followup/work/first_words"
REPORT = ROOT / "results/first_words"


def conditions() -> dict:
    """name -> (model that answers, whose first words, how many tokens at most)."""
    other = {"A": "base", "base": "A"}
    runs = {f"{m}_from_{o}_{k}": (m, o, k) for m, o in other.items() for k in LENGTHS}
    runs |= {f"{m}_from_{m}_{MAIN}": (m, m, MAIN) for m in other}
    return runs | {f"A_from_{p}": ("A", p, MAIN) for p in PLAIN}


def clean(question: str, start: str) -> bool:
    return "=" not in start and values(start) <= question_numbers(question)


def cut(tokens: list[int], question: str, decode) -> list[int]:
    """The longest start with no calculation and no number missing from the question."""
    n = len(tokens)
    while n and not clean(question, decode(tokens[:n])):
        n -= 1
    while 0 < n < len(tokens) and re.search(r"\d$", decode(tokens[:n])):  # never stop inside a number
        n -= 1
    return tokens[:n]


def shifted(ids: list[str], seed: int = 0) -> dict:
    """Each question gets the opening of a different question."""
    order = random.Random(seed).sample(ids, len(ids))
    return dict(zip(order, order[1:] + order[:1], strict=True))


def saved_answers(folder: Path) -> dict:
    """Question id -> problem and the exact tokens the model wrote."""
    rows = [load_config(p) for p in folder.glob("*.json")]
    if len(rows) != 500:
        raise ValueError(f"Expected 500 saved dev answers in {folder}, found {len(rows)}")
    return {r["problem"]["id"]: (r["problem"], r["generation"]["token_ids"]) for r in rows}


def verdict(recovery: dict, main: dict, clean_main: dict) -> str:
    """`main` and `clean_main` hold recovery and the gain's interval at the main length."""
    if all(x["recovery"] is not None and x["recovery"] >= .5 and x["gain"]["ci95"][0] > 0
           for x in (main, clean_main)):
        return "supported"
    if all(recovery[k] is not None and recovery[k] < .25 for k in (16, 32)):
        return "rejected"
    return "partial or unclear"


def reading(plain: dict) -> str:
    """Does the start help through its style, or through the plan it carries?"""
    helps = {p: x["recovery"] is not None and x["gain"]["ci95"][0] > 0 for p, x in plain.items()}
    if not helps["own_question"]:
        return "the base model's opening does not help"
    half = plain["own_question"]["recovery"] / 2
    style = [p for p in ("fixed", "other_question") if helps[p] and plain[p]["recovery"] >= half]
    return {0: "plan", 1: "mixed", 2: "style"}[len(style)]


def compare(changed: list[dict], own: list[dict], target: list[dict], keep: set) -> dict:
    """How far `changed` moves from `own` towards `target`, on the kept questions."""
    from .surprise_lenses import interval, mean
    rows = [(c["clear"], o["clear"], t["clear"]) for c, o, t in zip(changed, own, target, strict=True)
            if c["id"] in keep]
    if not rows:
        return {"questions": 0, "recovery": None, "gain": None}
    gain, gap = mean(c - o for c, o, _ in rows), mean(t - o for _, o, t in rows)
    return {"questions": len(rows), "clear": [sum(x[j] for x in rows) for j in range(3)],
            "gain": interval(len(rows), lambda r: mean(rows[i][0] - rows[i][1] for i in r)),
            "recovery": gain / gap if gap else None}


def report(runs: dict) -> dict:
    from .surprise_lenses import mean
    ids = [x["id"] for x in runs["A_from_fixed"]]
    result = {"counts": {n: {"clear": sum(x["clear"] for x in rows), "strict": sum(x["strict"] for x in rows),
                             "clean_starts": sum(x["clean"] for x in rows),
                             "mean_start_tokens": mean(x["start_tokens"] for x in rows),
                             "mean_tokens": mean(x["n_tokens"] for x in rows)} for n, rows in runs.items()}}
    own = {m: runs[f"{m}_from_{m}_{MAIN}"] for m in ("A", "base")}
    for model, other in (("A", "base"), ("base", "A")):
        table = {}
        for name in [f"{model}_from_{other}_{k}" for k in LENGTHS] + ([f"A_from_{p}" for p in PLAIN] if model == "A" else []):
            keep = {x["id"] for x in runs[name] if x["clean"]}
            table[name] = {"all": compare(runs[name], own[model], own[other], set(ids)),
                           "clean": compare(runs[name], own[model], own[other], keep)}
        result[f"{model}_started_by_{other}"] = table
    table = result["A_started_by_base"]
    main = table[f"A_from_base_{MAIN}"]
    result["verdict"] = verdict({k: table[f"A_from_base_{k}"]["all"]["recovery"] for k in LENGTHS},
                                main["all"], main["clean"])
    result["what_helps"] = reading({p: table[f"A_from_{p}"]["all"] for p in PLAIN})
    reverse = result["base_started_by_A"][f"base_from_A_{MAIN}"]
    result["terse_start_is_enough"] = all(
        x["recovery"] is not None and x["recovery"] >= .5 and x["gain"]["ci95"][1] < 0 for x in reverse.values())
    return result


def main():
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    from .extract import numeric_equal
    from .evaluate import judge
    from .prompts import build_messages
    from .recipe_sft import clear_candidate
    from .training import memory_decision, pinned_local_model

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round35", type=Path, required=True)
    args = parser.parse_args()
    work35 = args.round35 / "results/followup/work/recipe_sft"
    name = load_config(args.round35 / "results/recipe_sft/comparison.json")["selected"]["A"]
    folders = sorted((work35 / "adapters/A").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    adapter = folders[int(name.split("-")[1]) - 1]
    if sha256_file(adapter / "adapter_model.safetensors") != load_config(work35 / "train_A.json")["adapter_sha256"][adapter.name]:
        raise ValueError("Arm A's adapter changed")
    saved = {"A": saved_answers(work35 / f"dev/{name}_raw/raw"), "base": saved_answers(work35 / "dev/base_raw/raw")}
    if saved["A"].keys() != saved["base"].keys():
        raise ValueError("Saved answers are not paired")
    ids = sorted(saved["A"])

    settings, decision = load_config("configs/eval.yaml"), memory_decision()
    llm = LLM(model=pinned_local_model(decision["model_id"], decision["revision"]), dtype=settings["dtype"],
              seed=0, gpu_memory_utilization=settings["gpu_memory_utilization"],
              max_model_len=settings["max_model_len"], enable_lora=True, max_lora_rank=16)
    tokenizer = llm.get_tokenizer()
    lora = LoRARequest("A", 1, str(adapter))
    fixed = tokenizer.encode(FIXED, add_special_tokens=False)
    prompts = {}
    for i in ids:
        text = tokenizer.apply_chat_template(build_messages(saved["A"][i][0]["question"]), tokenize=False,
                                             add_generation_prompt=True)
        prompts[i] = tokenizer.encode(text, add_special_tokens=False)

    other = shifted(ids)

    def start(source, i, length):
        if source == "fixed":
            return fixed
        if source in PLAIN:
            opening = saved["base"][other[i] if source == "other_question" else i][1][:length]
            return cut(opening, saved["A"][i][0]["question"], tokenizer.decode)
        return [t for t in saved[source][i][1][:length] if t != tokenizer.eos_token_id]

    runs = {}
    for run, (model, source, length) in conditions().items():
        output = WORK / f"{run}.json"
        if not output.exists():
            starts = [start(source, i, length) for i in ids]
            params = [SamplingParams(temperature=0., top_p=1., top_k=-1, n=1, seed=0,
                                     max_tokens=settings["max_tokens"]["gsm8k"] - len(s)) for s in starts]
            outputs = llm.generate([{"prompt_token_ids": prompts[i] + s} for i, s in zip(ids, starts, strict=True)],
                                   params, lora_request=lora if model == "A" else None)
            rows = []
            for i, begin, out in zip(ids, starts, outputs, strict=True):
                problem, done = saved["A"][i][0], out.outputs[0]
                text = tokenizer.decode(begin + list(done.token_ids), skip_special_tokens=True)
                candidate = clear_candidate(text, done.finish_reason != "length")[0]
                rows.append({"id": i, "clear": int(numeric_equal(candidate, problem["gold"])),
                             "strict": int(judge("gsm8k", problem["gold"], text)),
                             "clean": clean(problem["question"], tokenizer.decode(begin)),
                             "start_tokens": len(begin),
                             "n_tokens": len(begin) + len(done.token_ids), "text": text})
            write_json(output, rows)
        runs[run] = json.loads(output.read_text(encoding="utf-8"))
        print(run, sum(x["clear"] for x in runs[run]), flush=True)
    result = {"adapter": name, "fixed_start": FIXED, "main_length": MAIN, **report(runs)}
    write_json(REPORT / "summary.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
