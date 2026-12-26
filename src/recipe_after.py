"""Round 38: do the effects of surprising SFT tokens survive GRPO?

Human solutions, three ways: all tokens trained (A), surprising tokens left out of the
loss (M), the same number of random other tokens left out (R). Each is followed by the
unchanged GRPO recipe. Round 37 supplies the own-solution and direct routes.
"""
from __future__ import annotations

import argparse
import json

from . import recipe_controls as r36
from . import recipe_mask as mask
from . import recipe_seeds as r37
from . import recipe_sft as r35
from .common import ROOT, load_config, sha256_file, write_json

CFG = ROOT / "configs/recipe_after.yaml"
WORK = ROOT / "results/followup/work/recipe_after"
REPORT = ROOT / "results/recipe_after"
TEMPLATE = "configs/grpo_self_sft.yaml"
PHASES = ("sft", "grpo")


def merged(name: str) -> str:
    return f"checkpoints/recipe_after/{name}-merged"


def grpo_config(name: str, seed: int) -> dict:
    """The original GRPO recipe with only the seed, starting model and paths changed."""
    config = load_config(TEMPLATE)
    config.update(replication_seed=seed, model=merged(name), output_dir=f"checkpoints/recipe_after/{name}",
                  log_dir=f"results/followup/work/recipe_after/logs/grpo-{name}")
    config["trainer"].update(seed=seed, data_seed=seed)
    config["selection"].update(result_dir=f"results/followup/work/recipe_after/dev_grpo/{name}",
                               output_path=f"results/recipe_after/selected_{name}.json")
    return config


def config_path(name: str, seed: int) -> str:
    path, config = WORK / "configs" / f"{name}.json", grpo_config(name, seed)
    if path.exists() and load_config(path) != config:
        raise ValueError(f"{path.name} changed since the run started")
    if not path.exists():
        write_json(path, config)
    return path.relative_to(ROOT).as_posix()


def train(arm: str, seed: int):
    name = f"{arm}-{seed}"
    if arm != "A":
        return mask.fit_masked(name, arm, seed, WORK)
    rows = r36.round35_rows()
    r35.fit(name, [(x["question"], x["human"]) for x in rows], load_config(CFG)["learning_rate"], seed, WORK,
            {"train_sha256": sha256_file(r35.WORK / "train.json"),
             "loss_tokens_per_epoch": sum(x["human_tokens"] for x in rows)})


def final(phase: str, name: str):
    from .training import memory_decision, project_path

    decision = memory_decision()
    if phase == "sft":
        base, revision = decision["model_id"], decision["revision"]
        adapter = r35.checkpoints(name, WORK)[r37.better_epoch(WORK, name) - 1]
    else:
        base, revision = str(project_path(merged(name))), None
        adapter = project_path(load_config(REPORT / f"selected_{name}.json")["checkpoint"])
    r36.score_final(WORK / "final" / f"{phase}_{name}.json", base, revision, adapter,
                    r36.final_items(load_config(CFG)))


def difference(runs: dict, left: str, right: str, phase: str, seeds: list[int], score: str, draws: int) -> dict:
    """Right minus left in points, averaged over seeds; questions are resampled."""
    pairs = [[int(b[score]) - int(a[score]) for a, b in
              zip(runs[f"{phase}_{left}-{s}"], runs[f"{phase}_{right}-{s}"], strict=True)] for s in seeds]
    return {**r37.pooled(pairs, draws), "by_seed_pp": {str(s): 100 * sum(d) / len(d) for s, d in zip(seeds, pairs)}}


def verdict(sft: dict, grpo: dict, min_kept: float) -> dict:
    """Does the SFT advantage survive GRPO? Judged only if there was one to keep."""
    if sft["ci_pp"][0] <= 0:
        return {"kept_fraction": None, "verdict": "no SFT difference to keep"}
    kept = grpo["delta_pp"] / sft["delta_pp"]
    survives = grpo["ci_pp"][0] > 0 and min(grpo["by_seed_pp"].values()) > 0
    if survives:
        label = "survives GRPO" if kept >= min_kept else "shrinks but survives GRPO"
    else:
        label = "erased by GRPO" if grpo["ci_pp"][1] < min_kept * sft["delta_pp"] else "inconclusive"
    return {"kept_fraction": kept, "verdict": label}


def curve(name: str) -> dict:
    history = load_config(REPORT / f"selected_{name}.json")["candidates"]
    return {str(x["step"]): x["correct"] for x in sorted(history, key=lambda x: x["step"])}


def report(seeds: list[int], output):
    config = load_config(CFG)
    arms, draws = config["arms"], config["bootstrap_draws"]
    runs = {f"{p}_{a}-{s}": load_config(WORK / "final" / f"{p}_{a}-{s}.json")["rows"]
            for p in PHASES for a in arms for s in seeds}
    for s in seeds:  # round 37, same seeds and questions
        runs[f"sft_own-{s}"] = load_config(r37.WORK / "final" / f"sft-{s}.json")["rows"]
        runs[f"grpo_own-{s}"] = load_config(r37.WORK / "final" / f"staged-{s}.json")["rows"]
        runs[f"grpo_direct-{s}"] = load_config(r37.WORK / "final" / f"direct-{s}.json")["rows"]
    ids = [x["id"] for x in runs[f"grpo_direct-{seeds[0]}"]]
    if len(ids) != config["final"]["count"] or any([x["id"] for x in rows] != ids for rows in runs.values()):
        raise ValueError("Final rows are not paired")
    comparisons = {}
    pairs = [(left, right) for left, right in (("A", "M"), ("R", "M"), ("A", "own")) if left in arms]
    for left, right in pairs:
        entry = {p: {k: difference(runs, left, right, p, seeds, k, draws) for k in ("strict", "clear")}
                 for p in PHASES}
        entry |= {k: verdict(entry["sft"][k], entry["grpo"][k], config["min_kept_fraction"])
                  for k in ("strict", "clear")}
        comparisons[f"{right}_minus_{left}"] = entry
    against = {f"{a}_minus_direct": {k: difference(runs, "direct", a, "grpo", seeds, k, draws)
                                     for k in ("strict", "clear")} for a in (*arms, "own")}
    result = {"dataset": "GSM1k, deduplicated against GSM8K", "seeds": seeds,
              "complete": seeds == config["seeds"], "primary": "M minus A, clear score, before and after GRPO",
              "counts": {n: r36.counts(rows) for n, rows in runs.items()},
              "comparisons": comparisons, "after_grpo_versus_direct": against,
              "before_and_after": [{"arm": a, "seed": s, **{p: sum(x["clear"] for x in runs[f"{p}_{a}-{s}"])
                                                          for p in PHASES}} for a in (*arms, "own") for s in seeds],
              "dev_curves": {f"{a}-{s}": curve(f"{a}-{s}") for a in arms for s in seeds}}
    write_json(output, result)
    print(json.dumps(result, indent=2), flush=True)


def report_path(seeds: list[int]):
    return REPORT / ("summary.json" if seeds == load_config(CFG)["seeds"] else f"through_{seeds[-1]}.json")


def stages() -> list:
    config, module, jobs = load_config(CFG), "src.recipe_after", []

    def add(name, args, output, gpu=True):
        jobs.append((name, module, [str(a) for a in args], output, gpu))
    for i, s in enumerate(config["seeds"], 1):
        for a in config["arms"]:
            n, which = f"{a}-{s}", ["--arm", a, "--seed", s]
            add(f"train_{n}", ["train", *which], WORK / f"train_{n}.json")
            for e in (1, 2):
                add(f"dev_{n}-{e}", ["dev", *which, "--epoch", e], WORK / "dev" / f"{n}-{e}.json")
            add(f"final_sft_{n}", ["final", *which, "--phase", "sft"], WORK / "final" / f"sft_{n}.json")
            add(f"merge_{n}", ["merge", *which], WORK / f"merged_{n}.json", False)
            add(f"grpo_{n}", ["grpo", *which], WORK / f"grpo_{n}.json")
            add(f"select_{n}", ["select", *which], REPORT / f"selected_{n}.json")
            add(f"final_grpo_{n}", ["final", *which, "--phase", "grpo"], WORK / "final" / f"grpo_{n}.json")
        add(f"report-{s}", ["report", "--seed", s], report_path(config["seeds"][:i]), False)
    return jobs


def main():
    config = load_config(CFG)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "dev", "merge", "grpo", "select", "final", "report"))
    parser.add_argument("--seed", type=int, choices=config["seeds"], required=True)
    parser.add_argument("--arm", choices=config["arms"])
    parser.add_argument("--epoch", type=int, choices=(1, 2))
    parser.add_argument("--phase", choices=PHASES)
    args = parser.parse_args()
    name = f"{args.arm}-{args.seed}"
    if args.stage == "report":
        done = config["seeds"][:config["seeds"].index(args.seed) + 1]
        report(done, report_path(done))
    elif not args.arm:
        parser.error("this stage needs --arm")
    elif args.stage == "train":
        train(args.arm, args.seed)
    elif args.stage == "dev":
        r35.score_dev(f"{name}-{args.epoch}", r35.checkpoints(name, WORK)[args.epoch - 1], WORK)
    elif args.stage == "merge":
        r37.merge_best(WORK, name, merged(name), WORK / f"merged_{name}.json", f"round 38 arm {name}")
    elif args.stage == "grpo":
        r36.run_grpo(config_path(name, args.seed), WORK / f"grpo_{name}.json")
    elif args.stage == "select":
        r36.run_selection(config_path(name, args.seed))
    else:
        final(args.phase, name)


if __name__ == "__main__":
    main()
