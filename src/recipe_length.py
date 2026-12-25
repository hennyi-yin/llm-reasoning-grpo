"""Round 42: is it who wrote the solutions, or only how short they are?

SFT only, on one set of questions and three kinds of solution:
H  the human solution
S  the model's own short solution, within 10% of the human one's length for that question
O  the model's own usual solution, which is longer
S against H changes the writer at equal length. O against S compares the usual and the short
style of one writer. Rules are in docs/recipe-length.md.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median

from . import recipe_controls as r36
from . import recipe_seeds as r37
from . import recipe_sft as r35
from .common import ROOT, load_config, sha256_file, write_json

CFG = ROOT / "configs/recipe_length.yaml"
WORK = ROOT / "results/followup/work/recipe_length"
REPORT = ROOT / "results/recipe_length"
ARMS = {"H": "human", "S": "brief", "O": "self"}


def matched(rows: list[dict], tolerance: float) -> list[dict]:
    return [x for x in rows if abs(x["brief_tokens"] - x["human_tokens"]) <= tolerance * x["human_tokens"]]


def build(round35: Path, round36: Path):
    from transformers import AutoTokenizer
    from .math_sft import chat_lengths
    from .training import memory_decision, pinned_local_model

    config, decision, old = load_config(CFG), memory_decision(), load_config(r36.CFG)
    source = round35 / "results/followup/work/recipe_sft/train.json"
    if sha256_file(source) != load_config(round35 / "results/recipe_sft/data.json")["train_sha256"]:
        raise ValueError("Round 35 training data changed")
    work, samples = round36 / "results/followup/work/recipe_controls", {}
    for name, digest in load_config(work / "samples.json")["sha256"].items():
        if sha256_file(work / "samples" / name) != digest:
            raise ValueError(f"Brief-solution shard changed: {name}")
        samples.update({x["id"]: x["samples"] for x in load_config(work / "samples" / name)["rows"]})
    tokenizer = AutoTokenizer.from_pretrained(
        pinned_local_model(decision["model_id"], decision["revision"]), local_files_only=True)
    rows = load_config(source)["rows"]
    brief = r36.closest_brief(rows, samples, lambda q, a: chat_lengths(tokenizer, q, a), old)
    kept = matched(brief, config["length_tolerance"])
    data = {"rows": [{k: x[k] for k in ("id", "question", "gold", *ARMS.values(),
                                       *(f"{v}_tokens" for v in ARMS.values()))} for x in kept]}
    write_json(WORK / "train.json", data)
    everyone = {x["id"] for x in kept}
    result = {"config": config, "round35_questions": len(rows), "with_brief_solution": len(brief), "kept": len(kept),
              "tokens_per_solution": {a: sum(x[f"{v}_tokens"] for x in kept) / len(kept) for a, v in ARMS.items()},
              # Is the kept set unusual? Human length on the questions that were left out.
              "human_tokens_left_out": sum(x["human_tokens"] for x in rows if x["id"] not in everyone)
              / max(1, len(rows) - len(kept)),
              "train_sha256": sha256_file(WORK / "train.json")}
    write_json(REPORT / "data.json", result)
    print(json.dumps(result, indent=2), flush=True)
    if len(kept) < config["min_questions"]:
        raise SystemExit("Too few questions have a matched short solution")


def train(arm: str, seed: int):
    config, data = load_config(CFG), load_config(REPORT / "data.json")
    if data["config"] != config or data["train_sha256"] != sha256_file(WORK / "train.json"):
        raise ValueError("Training data or config changed since build")
    rows, kind = load_config(WORK / "train.json")["rows"], ARMS[arm]
    r35.fit(f"{arm}-{seed}", [(x["question"], x[kind]) for x in rows] * config["repeats"], config["learning_rate"], seed, WORK,
            {"train_sha256": data["train_sha256"],
             "target_tokens_per_epoch": config["repeats"] * sum(x[f"{kind}_tokens"] for x in rows)})


def final(name: str):
    from .training import memory_decision
    decision = memory_decision()
    adapter = None if name == "base" else r35.checkpoints(name, WORK)[r37.better_epoch(WORK, name) - 1]
    r36.score_final(WORK / "final" / f"{name}.json", decision["model_id"], decision["revision"], adapter,
                    r36.final_items(load_config(CFG)))


def difference(runs: dict, left: str, right: str, seeds: list[int], score: str, draws: int) -> dict:
    """Right minus left in points, averaged over seeds; questions are resampled."""
    def rows(name, seed):
        return runs["base" if name == "base" else f"{name}-{seed}"]
    pairs = {s: [int(b[score]) - int(a[score]) for a, b in zip(rows(left, s), rows(right, s), strict=True)]
             for s in seeds}
    return {**r37.pooled(list(pairs.values()), draws),
            "by_seed_pp": {str(s): 100 * sum(d) / len(d) for s, d in pairs.items()}}


def part(x: dict, harm: dict) -> str:
    if x["ci_pp"][0] > 0 and min(x["by_seed_pp"].values()) > 0:
        return "most of the harm" if x["delta_pp"] >= harm["delta_pp"] / 2 else "a smaller part of the harm"
    return "at most a smaller part" if x["ci_pp"][1] < harm["delta_pp"] / 2 else "unclear"


def readings(compared: dict, lengths: dict, config: dict) -> dict:
    harm, writer, length = (compared[k]["clear"] for k in ("base_minus_H", "S_minus_H", "O_minus_S"))
    ratio = lengths["S"] / lengths["H"]
    result = {"answers_equally_long": abs(ratio - 1) <= config["answer_length_tolerance"], "answer_length_ratio": ratio}
    if harm["ci_pp"][0] <= 0:
        return {**result, "writer": "no harm to explain", "length": "no harm to explain"}
    return {**result, "writer": part(writer, harm), "length": part(length, harm),
            "share_of_harm": {"writer": writer["delta_pp"] / harm["delta_pp"],
                              "length": length["delta_pp"] / harm["delta_pp"]}}


def report(seeds: list[int], output):
    config = load_config(CFG)
    runs = {n: load_config(WORK / "final" / f"{n}.json")["rows"]
            for n in ("base", *(f"{a}-{s}" for a in ARMS for s in seeds))}
    ids = [x["id"] for x in runs["base"]]
    if len(ids) != config["final"]["count"] or any([x["id"] for x in rows] != ids for rows in runs.values()):
        raise ValueError("Final rows are not paired")
    compared = {f"{b}_minus_{a}": {k: difference(runs, a, b, seeds, k, config["bootstrap_draws"])
                                   for k in ("clear", "strict")}
                for a, b in (("H", "base"), ("H", "S"), ("S", "O"), ("H", "O"))}
    counts = {n: {**r36.counts(rows), "median_tokens": median(x["n_tokens"] for x in rows)} for n, rows in runs.items()}
    lengths = {a: sum(counts[f"{a}-{s}"]["median_tokens"] for s in seeds) / len(seeds) for a in ARMS}
    result = {"dataset": "GSM1k, deduplicated against GSM8K", "seeds": seeds, "complete": seeds == config["seeds"],
              "primary": "S minus H, clear score, mean over seeds", "counts": counts, "comparisons": compared,
              "median_answer_tokens": lengths, "readings": readings(compared, lengths, config),
              "data": {k: v for k, v in load_config(REPORT / "data.json").items() if k != "config"},
              "epochs": {f"{a}-{s}": r37.better_epoch(WORK, f"{a}-{s}") for a in ARMS for s in seeds}}
    write_json(output, result)
    print(json.dumps(result, indent=2), flush=True)


def stages() -> list:
    jobs, module, seeds = [], "src.recipe_length", load_config(CFG)["seeds"]

    def add(name, args, output, gpu=True):
        jobs.append((name, module, [str(a) for a in args], output, gpu))
    add("final_base", ["final", "--name", "base"], WORK / "final/base.json")
    for s in seeds:
        for arm in ARMS:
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
    b = modes.add_parser("build")
    b.add_argument("--round35", type=Path, required=True)
    b.add_argument("--round36", type=Path, required=True)
    seeds = load_config(CFG)["seeds"]
    names = [f"{a}-{s}" for a in ARMS for s in seeds]
    modes.add_parser("train").add_argument("--name", choices=names, required=True)
    d = modes.add_parser("dev")
    d.add_argument("--name", choices=names, required=True)
    d.add_argument("--epoch", type=int, choices=(1, 2), required=True)
    modes.add_parser("final").add_argument("--name", choices=["base", *names], required=True)
    modes.add_parser("report").add_argument("--seed", type=int, choices=seeds, required=True)
    args = parser.parse_args()
    if args.stage == "build":
        build(args.round35, args.round36)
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
