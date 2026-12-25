"""Round 43: do human solutions still hurt when their steps are written out in full?

SFT only, on one set of questions and four kinds of solution:
H  the human solution, which is short
E  the same steps written out by the model, about as long as its usual solution
M  the model's own solution at about 70% of its usual length
O  the model's own usual solution
E against H changes the length and keeps the human's steps. O against M shows whether a mild
cut already does harm. Rules are in docs/recipe-expand.md.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from statistics import median

from . import recipe_controls as r36
from . import recipe_length as r42
from . import recipe_seeds as r37
from . import recipe_sft as r35
from .common import ROOT, load_config, sha256_file, write_json

CFG = ROOT / "configs/recipe_expand.yaml"
WORK = ROOT / "results/followup/work/recipe_expand"
REPORT = ROOT / "results/recipe_expand"
KINDS = {"H": "human", "E": "written_out", "M": "middle", "O": "self"}
NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?|\.\d+")
RESULT = re.compile(r"=\s*[$€£]?\s*(\d[\d,]*(?:\.\d+)?|\.\d+)")
MENTIONS = re.compile(r"\b(rewrit\w*|(given|original|short|provided|above) solution)\b", re.IGNORECASE)


def value(text: str) -> float:
    return float(text.replace(",", ""))


def same_steps(human: str, text: str) -> bool:
    """Every result the human calculates appears in the text, in the same order."""
    wanted = [value(x) for x in RESULT.findall(human)]
    for x in NUMBER.findall(text):
        if wanted and math.isclose(value(x), wanted[0], rel_tol=1e-9):
            wanted.pop(0)
    return not wanted


def steps_only(human: str) -> str:
    """The human solution without the closing line that carries the boxed answer."""
    return "\n".join(x for x in human.splitlines() if "\\boxed" not in x).strip()


def request(row: dict, instruction: str) -> str:
    return f"{row['question']}\n\nHere is a correct solution:\n{steps_only(row['human'])}\n\n{instruction}"


def round42_rows(root: Path) -> list[dict]:
    path = root / "results/followup/work/recipe_length/train.json"
    if sha256_file(path) != load_config(root / "results/recipe_length/data.json")["train_sha256"]:
        raise ValueError("Round 42 training data changed")
    return load_config(path)["rows"]


def sample(round42: Path):
    from vllm import LLM, SamplingParams
    from .training import memory_decision, pinned_local_model

    config, rows, decision = load_config(CFG), round42_rows(round42), memory_decision()
    c = config["sampling"]
    llm = LLM(model=pinned_local_model(decision["model_id"], decision["revision"]), dtype="bfloat16",
              seed=config["seeds"][0], max_model_len=2048, max_num_seqs=c["max_num_seqs"],
              gpu_memory_utilization=c["gpu_memory_utilization"])
    params = [SamplingParams(n=c["n"], temperature=c["temperature"], top_p=1.0, top_k=-1,
                             max_tokens=c["max_tokens"], seed=550_000 + i * c["n"]) for i in range(len(rows))]
    outputs = llm.chat([[{"role": "user", "content": request(x, c["instruction"])}] for x in rows], params)
    write_json(WORK / "samples.json", {"sampling": c, "rows": [
        {"id": x["id"], "samples": [{"text": s.text, "finish_reason": s.finish_reason} for s in o.outputs]}
        for x, o in zip(rows, outputs, strict=True)]})


def closest(row: dict, samples: list[dict], length, target: float, tolerance: float, limit: int, keep=None):
    """The correct sample nearest to the target length, if one is within the tolerance."""
    usable = []
    for i, s in enumerate(samples):
        text = r35.self_target(s["text"], row["gold"]) if s["finish_reason"] == "stop" else None
        if text is None or (keep and not keep(text)):
            continue
        total, reply = length(row["question"], text)
        if total <= limit and abs(reply - target) <= tolerance * target:
            usable.append((abs(reply - target), i, text, reply))
    return min(usable)[2:] if usable else None


def select(rows: list[dict], expanded: dict, own: dict, length, config: dict) -> tuple[list[dict], dict]:
    c, kept = config["data"], []
    found = {"written_out": 0, "middle": 0}
    for x in rows:
        full = closest(x, expanded[x["id"]], length, x["self_tokens"], c["written_out_tolerance"],
                       c["max_sequence_tokens"],
                       lambda text: same_steps(x["human"], text) and not MENTIONS.search(text))
        middle = closest(x, own[x["id"]], length, c["middle_length"] * x["self_tokens"], c["middle_tolerance"],
                         c["max_sequence_tokens"]) if "M" in config["arms"] else None
        found["written_out"] += full is not None
        found["middle"] += middle is not None
        if full is None or ("M" in config["arms"] and middle is None):
            continue
        row = {k: x[k] for k in ("id", "question", "gold", "human", "human_tokens", "self", "self_tokens")}
        row |= {"written_out": full[0], "written_out_tokens": full[1]}
        if middle:
            row |= {"middle": middle[0], "middle_tokens": middle[1]}
        kept.append(row)
    return kept, found


def own_samples(round35: Path, round36: Path) -> dict:
    """Round 35's usual samples and round 36's short ones, for each question."""
    result = {}
    for work in (round35 / "results/followup/work/recipe_sft", round36 / "results/followup/work/recipe_controls"):
        for name, digest in load_config(work / "samples.json")["sha256"].items():
            if sha256_file(work / "samples" / name) != digest:
                raise ValueError(f"Sample shard changed: {name}")
            for x in load_config(work / "samples" / name)["rows"]:
                result.setdefault(x["id"], []).extend(x["samples"])
    return result


def build(round35: Path, round36: Path, round42: Path):
    from transformers import AutoTokenizer
    from .math_sft import chat_lengths
    from .training import memory_decision, pinned_local_model

    config, decision, rows = load_config(CFG), memory_decision(), round42_rows(round42)
    samples = load_config(WORK / "samples.json")
    if samples["sampling"] != config["sampling"]:
        raise ValueError("The sampling settings changed since the samples were drawn")
    expanded = {x["id"]: x["samples"] for x in samples["rows"]}
    tokenizer = AutoTokenizer.from_pretrained(
        pinned_local_model(decision["model_id"], decision["revision"]), local_files_only=True)
    kept, found = select(rows, expanded, own_samples(round35, round36),
                         lambda q, a: chat_lengths(tokenizer, q, a), config)
    write_json(WORK / "train.json", {"rows": kept})
    n, ids = max(1, len(kept)), {x["id"] for x in kept}
    result = {"config": config, "round42_questions": len(rows), "found": found, "kept": len(kept),
              "repeats": math.ceil(config["data"]["min_rows_per_epoch"] / n),
              "tokens_per_solution": {a: sum(x[f"{KINDS[a]}_tokens"] for x in kept) / n for a in config["arms"]},
              "follows_human_steps": {a: sum(same_steps(x["human"], x[KINDS[a]]) for x in kept) / n
                                      for a in config["arms"]},
              "human_tokens_left_out": sum(x["human_tokens"] for x in rows if x["id"] not in ids)
              / max(1, len(rows) - len(kept)),
              "samples_sha256": sha256_file(WORK / "samples.json"), "train_sha256": sha256_file(WORK / "train.json")}
    write_json(REPORT / "data.json", result)
    print(json.dumps(result, indent=2), flush=True)
    if len(kept) < config["data"]["min_questions"]:
        raise SystemExit("Too few questions have every kind of solution")


def train(arm: str, seed: int):
    config, data = load_config(CFG), load_config(REPORT / "data.json")
    if data["config"] != config or data["train_sha256"] != sha256_file(WORK / "train.json"):
        raise ValueError("Training data or config changed since build")
    rows, kind = load_config(WORK / "train.json")["rows"], KINDS[arm]
    r35.fit(f"{arm}-{seed}", [(x["question"], x[kind]) for x in rows] * data["repeats"], config["learning_rate"],
            seed, WORK, {"train_sha256": data["train_sha256"],
                         "target_tokens_per_epoch": data["repeats"] * sum(x[f"{kind}_tokens"] for x in rows)})


def final(name: str):
    from .training import memory_decision
    decision = memory_decision()
    adapter = None if name == "base" else r35.checkpoints(name, WORK)[r37.better_epoch(WORK, name) - 1]
    r36.score_final(WORK / "final" / f"{name}.json", decision["model_id"], decision["revision"], adapter,
                    r36.final_items(load_config(CFG)))


def readings(compared: dict, lengths: dict, config: dict) -> dict:
    harm, ratio = compared["base_minus_H"]["clear"], lengths["E"] / lengths["O"]
    result = {"answers_equally_long": abs(ratio - 1) <= config["answer_length_tolerance"], "answer_length_ratio": ratio}
    names = {"writing_out_removes": "E_minus_H", "human_steps_cost": "O_minus_E", "middle_length_costs": "O_minus_M"}
    for key, pair in names.items():
        if pair in compared:
            result[key] = (r42.part(compared[pair]["clear"], harm) if harm["ci_pp"][0] > 0 else "no harm to explain")
    return result


def report(seeds: list[int], output):
    config = load_config(CFG)
    arms = config["arms"]
    runs = {n: load_config(WORK / "final" / f"{n}.json")["rows"]
            for n in ("base", *(f"{a}-{s}" for a in arms for s in seeds))}
    ids = [x["id"] for x in runs["base"]]
    if len(ids) != config["final"]["count"] or any([x["id"] for x in rows] != ids for rows in runs.values()):
        raise ValueError("Final rows are not paired")
    pairs = [(a, b) for a, b in (("H", "base"), ("H", "E"), ("E", "O"), ("M", "O"), ("H", "M"), ("H", "O"))
             if {a, b} <= {"base", *arms}]
    compared = {f"{b}_minus_{a}": {k: r42.difference(runs, a, b, seeds, k, config["bootstrap_draws"])
                                   for k in ("clear", "strict")} for a, b in pairs}
    counts = {n: {**r36.counts(rows), "median_tokens": median(x["n_tokens"] for x in rows)} for n, rows in runs.items()}
    lengths = {a: sum(counts[f"{a}-{s}"]["median_tokens"] for s in seeds) / len(seeds) for a in arms}
    result = {"dataset": "GSM1k, deduplicated against GSM8K", "seeds": seeds, "complete": seeds == config["seeds"],
              "primary": "E minus H, clear score, mean over seeds", "counts": counts, "comparisons": compared,
              "median_answer_tokens": lengths, "readings": readings(compared, lengths, config),
              "data": {k: v for k, v in load_config(REPORT / "data.json").items() if k != "config"},
              "epochs": {f"{a}-{s}": r37.better_epoch(WORK, f"{a}-{s}") for a in arms for s in seeds}}
    write_json(output, result)
    print(json.dumps(result, indent=2), flush=True)


def run_names() -> list[str]:
    config = load_config(CFG)
    return [f"{a}-{s}" for s in config["seeds"] for a in config["arms"]]


def stages() -> list:
    jobs, module, config = [], "src.recipe_expand", load_config(CFG)
    seeds = config["seeds"]

    def add(name, args, output, gpu=True):
        jobs.append((name, module, [str(a) for a in args], output, gpu))
    add("final_base", ["final", "--name", "base"], WORK / "final/base.json")
    for s in seeds:
        for arm in config["arms"]:
            name = f"{arm}-{s}"
            add(f"train_{name}", ["train", "--name", name], WORK / f"train_{name}.json")
            for e in (1, 2):
                add(f"dev_{name}-{e}", ["dev", "--name", name, "--epoch", e], WORK / "dev" / f"{name}-{e}.json")
            add(f"final_{name}", ["final", "--name", name], WORK / "final" / f"{name}.json")
        add(f"report-{s}", ["report", "--seed", s],
            REPORT / ("summary.json" if s == seeds[-1] else f"through_{s}.json"), False)
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="stage", required=True)
    modes.add_parser("sample").add_argument("--round42", type=Path, required=True)
    b = modes.add_parser("build")
    for name in ("--round35", "--round36", "--round42"):
        b.add_argument(name, type=Path, required=True)
    seeds, names = load_config(CFG)["seeds"], run_names()
    modes.add_parser("train").add_argument("--name", choices=names, required=True)
    d = modes.add_parser("dev")
    d.add_argument("--name", choices=names, required=True)
    d.add_argument("--epoch", type=int, choices=(1, 2), required=True)
    modes.add_parser("final").add_argument("--name", choices=["base", *names], required=True)
    modes.add_parser("report").add_argument("--seed", type=int, choices=seeds, required=True)
    args = parser.parse_args()
    if args.stage == "sample":
        sample(args.round42)
    elif args.stage == "build":
        build(args.round35, args.round36, args.round42)
    elif args.stage == "train":
        arm, seed = args.name.split("-")
        train(arm, int(seed))
    elif args.stage == "dev":
        r35.score_dev(f"{args.name}-{args.epoch}", r35.checkpoints(args.name, WORK)[args.epoch - 1], WORK)
    elif args.stage == "final":
        final(args.name)
    else:
        done = seeds[:seeds.index(args.seed) + 1]
        report(done, REPORT / ("summary.json" if done == seeds else f"through_{args.seed}.json"))


if __name__ == "__main__":
    main()
