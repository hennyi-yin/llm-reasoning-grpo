"""Round 37, part 1: does leaving surprising tokens out of the loss undo the harm?

Both arms repeat round 35's arm A (human solutions, learning rate 1e-4, seed 42).
Arm M gives no loss to the tokens the base model finds surprising. Arm R leaves out
the same number of tokens from each solution, chosen at random from the others.
The model still reads every token; only the training target changes.
"""
from __future__ import annotations

import argparse
import json
import random

from . import recipe_controls as r36
from . import recipe_sft as r35
from .common import ROOT, load_config, sha256_file, write_json
from .token_surprise import THRESHOLD, encode

WORK = ROOT / "results/followup/work/recipe_seeds"
REPORT = ROOT / "results/recipe_seeds"
SCORES = ROOT / "results/followup/work/token_surprise/human.json"
ARMS = ("M", "R")
LEARNING_RATE, SEED, MIN_RECOVERED = 1e-4, 42, .5


def dropped(surprise: list[float], arm: str, rng: random.Random) -> set[int]:
    high = [i for i, x in enumerate(surprise) if x > THRESHOLD]
    if arm == "M":
        return set(high)
    low = [i for i, x in enumerate(surprise) if x <= THRESHOLD]
    return set(rng.sample(low, min(len(high), len(low))))


def examples(tokenizer, rows: list[dict], scores: dict, arm: str, seed: int = SEED) -> list[dict]:
    rng, result = random.Random(seed), []
    for row in rows:
        ids, first = encode(tokenizer, row["question"], row["human"])
        score = scores[row["id"]]
        if ids[first:] != score["tokens"]:
            raise ValueError(f"Scores belong to other tokens: {row['id']}")
        out = dropped(score["surprise"], arm, rng)
        labels = [-100] * first + [-100 if i in out else t for i, t in enumerate(ids[first:])]
        result.append({"input_ids": ids, "labels": labels})
    return result


def train(arm: str):
    fit_masked(arm, arm, SEED, WORK)


def fit_masked(name: str, arm: str, seed: int, work):
    from transformers import AutoTokenizer
    from .training import memory_decision, pinned_local_model

    if sha256_file(SCORES) != load_config("results/token_surprise/summary.json")["scored_sha256"]["human"]:
        raise ValueError("Token scores differ from the measured ones")
    decision = memory_decision()
    tokenizer = AutoTokenizer.from_pretrained(
        pinned_local_model(decision["model_id"], decision["revision"]), local_files_only=True)
    data = examples(tokenizer, r36.round35_rows(), load_config(SCORES), arm, seed)
    trained = sum(t != -100 for x in data for t in x["labels"])
    r35.fit(name, data, LEARNING_RATE, seed, work,
            {"threshold_nats": THRESHOLD, "scores_sha256": sha256_file(SCORES),
             "loss_tokens_per_epoch": trained})


def report():
    selected35 = load_config(r35.REPORT / "comparison.json")["selected"]["A"]
    runs = {"base": r36.read_dev(r36.WORK / "dev/base.json"),
            "A": r36.read_dev(r35.WORK / "dev" / f"{selected35}.json"),
            **{f"{a}-{e}": r36.read_dev(WORK / "dev" / f"{a}-{e}.json") for a in ARMS for e in (1, 2)}}
    totals = {n: r36.counts(rows) for n, rows in runs.items()}
    best = {a: max((f"{a}-1", f"{a}-2"), key=lambda n: (totals[n]["strict"], -int(n[-1]))) for a in ARMS}
    loss = totals["base"]["clear"] - totals["A"]["clear"]
    recovered = {a: (totals[n]["clear"] - totals["A"]["clear"]) / loss for a, n in best.items()}
    difference = r36.compare(runs[best["R"]], runs[best["M"]])
    result = {"split": "dev", "counts": totals, "selected": best, "recovered_fraction": recovered,
              "M_minus_R": difference,
              "M_minus": {n: r36.compare(runs[n], runs[best["M"]]) for n in ("base", "A")},
              "supported": recovered["M"] >= MIN_RECOVERED and difference["clear"]["ci_pp"][0] > 0,
              "training": {a: load_config(WORK / f"train_{a}.json") for a in ARMS}}
    write_json(REPORT / "mask.json", result)
    print(json.dumps(result, indent=2), flush=True)


def stages() -> list:
    module, jobs = "src.recipe_mask", []
    for a in ARMS:
        jobs.append((f"train_{a}", module, ["train", "--arm", a], WORK / f"train_{a}.json", True))
        for e in ("1", "2"):
            jobs.append((f"dev_{a}-{e}", module, ["dev", "--arm", a, "--epoch", e],
                         WORK / "dev" / f"{a}-{e}.json", True))
    return [*jobs, ("report_mask", module, ["report"], REPORT / "mask.json", False)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "dev", "report"))
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--epoch", type=int, choices=(1, 2))
    args = parser.parse_args()
    if args.stage == "train":
        train(args.arm)
    elif args.stage == "dev":
        r35.score_dev(f"{args.arm}-{args.epoch}", r35.checkpoints(args.arm, WORK)[args.epoch - 1], WORK)
    else:
        report()


if __name__ == "__main__":
    main()
