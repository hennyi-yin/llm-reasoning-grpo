"""Round 41: repeat round 39 with two new training seeds.

Round 39 started from Qwen2.5-1.5B without instruction tuning and compared three routes
once each: GRPO alone, after human-solution SFT (H), and after SFT on eight sums (F).
Everything here is round 39's recipe with another seed. Rules are in docs/recipe-repeat.md.
"""
from __future__ import annotations

import argparse
import json
import shutil

from . import recipe_base as r39
from . import recipe_controls as r36
from . import recipe_seeds as r37
from . import recipe_sft as r35
from .common import ROOT, load_config, sha256_file, write_json

CFG = ROOT / "configs/recipe_repeat.yaml"
WORK = ROOT / "results/followup/work/recipe_repeat"
REPORT = ROOT / "results/recipe_repeat"


def merged(name: str) -> str:
    return f"checkpoints/recipe_repeat/{name}-merged"


def grpo_config(route: str, seed: int) -> dict:
    """Round 39's GRPO settings with only the seed and paths changed."""
    config, name = r39.grpo_config(route), f"{route}-{seed}"
    config.update(replication_seed=seed, model="base" if route == "direct" else merged(name),
                  output_dir=f"checkpoints/recipe_repeat/grpo-{name}",
                  log_dir=f"results/followup/work/recipe_repeat/logs/grpo-{name}")
    config["trainer"].update(seed=seed, data_seed=seed)
    return config


def config_path(route: str, seed: int) -> str:
    path, config = WORK / "configs" / f"{route}-{seed}.json", grpo_config(route, seed)
    if path.exists() and load_config(path) != config:
        raise ValueError(f"{path.name} changed since the run started")
    if not path.exists():
        write_json(path, config)
    return path.relative_to(ROOT).as_posix()


def train(arm: str, seed: int):
    config = load_config(r39.CFG)
    if arm == "H":
        pairs = [(x["question"], x["human"]) for x in r36.round35_rows()]
        details = {"train_sha256": sha256_file(r35.WORK / "train.json")}
    else:
        pairs, details = r39.format_pairs(config["format_sft"]["repeats"]), {"sums": [list(x) for x in r39.SUMS]}
    r35.fit(f"{arm}-{seed}", pairs, config["learning_rate"], seed, WORK, details)


def epoch(name: str) -> int:
    """Round 39's rules. H: best strict dev score. F: the first epoch that boxes enough answers."""
    if name.startswith("H"):
        return r37.better_epoch(WORK, name)
    first = load_config(WORK / f"dev/{name}-1.json")["rows"]
    return 1 if r39.boxed(first) >= load_config(r39.CFG)["format_sft"]["boxed_target"] else 2


def sft_adapter(name: str):
    return r35.checkpoints(name, WORK)[epoch(name) - 1]


def merge_arm(name: str):
    from .merge import merge
    from .select_checkpoint import artifact_fingerprint, relative_path
    adapter, target = sft_adapter(name), ROOT / merged(name)
    if not (target / "merge_manifest.json").is_file():
        shutil.rmtree(target, ignore_errors=True)  # only ever a partial merge of ours
        merge(r39.decision()["model_id"], str(adapter), merged(name), None,
              {"split": "dev", "checkpoint": relative_path(adapter), "epoch": epoch(name),
               "artifact_sha256": artifact_fingerprint(adapter), "source": f"round 41 arm {name}"})
    write_json(WORK / f"merged_{name}.json", load_config(target / "merge_manifest.json"))


def final(phase: str, route: str, seed: int):
    name, model = f"{route}-{seed}", r39.decision()["model_id"]
    if phase == "sft":
        adapter = sft_adapter(name)
    else:
        config = grpo_config(route, seed)
        adapter = ROOT / config["output_dir"] / f"checkpoint-{config['trainer']['max_steps']}"
        if route != "direct":
            model = str(ROOT / merged(name))
    r36.score_final(WORK / "final" / f"{phase}_{name}.json", model, None, adapter,
                    r36.final_items(load_config(r39.CFG)))


def difference(runs: dict, left: str, right: str, seeds: list[int], score: str, draws: int) -> dict:
    """Right minus left in points, averaged over the new seeds; questions are resampled."""
    pairs = {s: [int(b[score]) - int(a[score]) for a, b in
                 zip(runs[f"{left}-{s}"], runs[f"{right}-{s}"], strict=True)] for s in seeds}
    return {**r37.pooled(list(pairs.values()), draws),
            "by_seed_pp": {str(s): 100 * sum(d) / len(d) for s, d in pairs.items()}}


def report(seeds: list[int], output):
    config, old = load_config(CFG), load_config(r39.CFG)
    draws, margin, earlier = old["bootstrap_draws"], old["margin_pp"], config["earlier_seed"]
    names = [*(f"sft_{a}" for a in r39.ARMS), *(f"grpo_{x}" for x in r39.ROUTES)]
    runs = {f"{n}-{s}": load_config(WORK / "final" / f"{n}-{s}.json")["rows"] for n in names for s in seeds}
    runs |= {f"{n}-{earlier}": load_config(r39.WORK / "final" / f"{n}.json")["rows"] for n in names}
    runs["start"] = load_config(r39.WORK / "final/start.json")["rows"]
    ids = [x["id"] for x in runs["start"]]
    if len(ids) != old["final"]["count"] or any([x["id"] for x in rows] != ids for rows in runs.values()):
        raise ValueError("Final rows are not paired")
    comparisons = {}
    for left, right in (("grpo_direct", "grpo_H"), ("grpo_direct", "grpo_F"), ("grpo_H", "grpo_F"),
                        ("sft_H", "sft_F"), ("sft_H", "grpo_H"), ("sft_F", "grpo_F")):
        entry = {k: difference(runs, left, right, seeds, k, draws) for k in ("strict", "clear")}
        entry["verdict"] = r37.verdict(entry["strict"], list(entry["strict"]["by_seed_pp"].values()), margin)
        entry[f"seed_{earlier}"] = r36.compare(runs[f"{left}-{earlier}"], runs[f"{right}-{earlier}"])
        comparisons[f"{right}_minus_{left}"] = entry
    result = {"dataset": "GSM1k, deduplicated against GSM8K", "new_seeds": seeds,
              "complete": seeds == config["seeds"],
              "primary": "H then GRPO minus GRPO alone, strict, mean over the new seeds",
              "counts": {n: {**r36.counts(rows), "boxed": r39.boxed(rows), "median_tokens": sorted(
                  x["n_tokens"] for x in rows)[len(rows) // 2]} for n, rows in runs.items()},
              "comparisons": comparisons, "epochs": {f"{a}-{s}": epoch(f"{a}-{s}") for a in r39.ARMS for s in seeds},
              "readings": {"P1_human_first_worse_than_direct":
                           comparisons["grpo_H_minus_grpo_direct"]["verdict"] == "worse",
                           "P2_sums_no_worse_than_human":
                           comparisons["grpo_F_minus_grpo_H"]["strict"]["ci_pp"][0] > -margin}}
    write_json(output, result)
    print(json.dumps(result, indent=2), flush=True)


def stages() -> list:
    jobs, module, seeds = [], "src.recipe_repeat", load_config(CFG)["seeds"]

    def add(name, args, output, gpu=True):
        jobs.append((name, module, [str(a) for a in args], output, gpu))
    # Building the starting model is round 39's own stage.
    jobs.append(("prepare", "src.recipe_base", ["prepare"], r39.WORK / "prepared.json", False))
    for i, s in enumerate(seeds, 1):
        for arm in r39.ARMS:
            name = f"{arm}-{s}"
            add(f"train_{name}", ["train", "--name", arm, "--seed", s], WORK / f"train_{name}.json")
            for e in (1, 2):
                add(f"dev_{name}-{e}", ["dev", "--name", arm, "--seed", s, "--epoch", e],
                    WORK / "dev" / f"{name}-{e}.json")
            add(f"merge_{name}", ["merge", "--name", arm, "--seed", s], WORK / f"merged_{name}.json", False)
            add(f"final_sft_{name}", ["final", "--phase", "sft", "--name", arm, "--seed", s],
                WORK / "final" / f"sft_{name}.json")
        for route in r39.ROUTES:
            name = f"{route}-{s}"
            add(f"grpo_{name}", ["grpo", "--name", route, "--seed", s], WORK / f"grpo_{name}.json")
            add(f"final_grpo_{name}", ["final", "--phase", "grpo", "--name", route, "--seed", s],
                WORK / "final" / f"grpo_{name}.json")
        add(f"report-{s}", ["report", "--seed", s],
            REPORT / ("summary.json" if i == len(seeds) else f"through_{s}.json"), False)
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "dev", "merge", "grpo", "final", "report"))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--name", choices=r39.ROUTES)
    parser.add_argument("--epoch", type=int, choices=(1, 2))
    parser.add_argument("--phase", choices=("sft", "grpo"))
    args = parser.parse_args()
    seeds = load_config(CFG)["seeds"]
    if args.seed not in seeds:
        parser.error("not a planned seed")
    if args.stage == "report":
        done = seeds[:seeds.index(args.seed) + 1]
        return report(done, REPORT / ("summary.json" if done == seeds else f"through_{args.seed}.json"))
    if not args.name or (args.stage == "dev" and not args.epoch) or (args.stage == "final" and not args.phase):
        parser.error("this stage needs --name, dev needs --epoch and final needs --phase")
    r39.use_start_model()
    name = f"{args.name}-{args.seed}"
    if args.stage == "train":
        train(args.name, args.seed)
    elif args.stage == "dev":
        r35.score_dev(f"{name}-{args.epoch}", r35.checkpoints(name, WORK)[args.epoch - 1], WORK)
    elif args.stage == "merge":
        merge_arm(name)
    elif args.stage == "grpo":
        r36.run_grpo(config_path(args.name, args.seed), WORK / f"grpo_{name}.json")
    else:
        final(args.phase, args.name, args.seed)


if __name__ == "__main__":
    main()
