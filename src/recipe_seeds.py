"""Round 37: repeat round 36's main comparison with new training seeds.

For each seed, both routes are trained on one machine: SFT on the model's own
solutions followed by GRPO, and GRPO alone. Only the training seed changes.
"""
from __future__ import annotations

import argparse
import json
import shutil

from . import recipe_controls as r36
from . import recipe_sft as r35
from .common import ROOT, load_config, sha256_file, write_json

CFG = ROOT / "configs/recipe_seeds.yaml"
WORK = ROOT / "results/followup/work/recipe_seeds"
REPORT = ROOT / "results/recipe_seeds"
TEMPLATES = {"staged": "configs/grpo_self_sft.yaml", "direct": "configs/grpo_no_sft.yaml"}
MODELS = ("sft", "staged", "direct")


def merged(seed: int) -> str:
    return f"checkpoints/recipe_seeds/sft-{seed}-merged"


def grpo_config(route: str, seed: int) -> dict:
    """The original GRPO recipe with only the seed, starting model and paths changed."""
    config = load_config(TEMPLATES[route])
    name = f"{route}-{seed}"
    config.update(replication_seed=seed, output_dir=f"checkpoints/recipe_seeds/{name}",
                  log_dir=f"results/followup/work/recipe_seeds/logs/{name}")
    if route == "staged":
        config["model"] = merged(seed)
    config["trainer"].update(seed=seed, data_seed=seed)
    config["selection"].update(result_dir=f"results/followup/work/recipe_seeds/dev/{name}",
                               output_path=f"results/recipe_seeds/selected_{name}.json")
    return config


def config_path(route: str, seed: int) -> str:
    path = WORK / "configs" / f"{route}-{seed}.json"
    config = grpo_config(route, seed)
    if path.exists() and load_config(path) != config:
        raise ValueError(f"{path.name} changed since the run started")
    if not path.exists():
        write_json(path, config)
    return path.relative_to(ROOT).as_posix()


def train_sft(seed: int):
    rows = r36.round35_rows()
    config = load_config(CFG)
    r35.fit(f"sft-{seed}", [(x["question"], x["self"]) for x in rows], config["learning_rate"], seed, WORK,
            {"seed": seed, "train_sha256": sha256_file(r35.WORK / "train.json"),
             "target_tokens_per_epoch": sum(x["self_tokens"] for x in rows)})


def evaluate_sft(seed: int, epoch: int):
    r35.score_dev(f"sft-{seed}-{epoch}", r35.checkpoints(f"sft-{seed}", WORK)[epoch - 1], WORK)


def best_epoch(seed: int) -> int:
    return better_epoch(WORK, f"sft-{seed}")


def better_epoch(work, name: str) -> int:
    """Most strict-correct dev answers, then the earlier epoch, as in rounds 35 and 36."""
    def correct(epoch):
        return sum(x["strict"] for x in load_config(work / "dev" / f"{name}-{epoch}.json")["rows"])
    return max((1, 2), key=lambda epoch: (correct(epoch), -epoch))


def merge_sft(seed: int):
    merge_best(WORK, f"sft-{seed}", merged(seed), WORK / f"merged-{seed}.json", f"round 37 SFT, seed {seed}")


def merge_best(work, name: str, output: str, receipt, source: str):
    from .merge import merge
    from .select_checkpoint import artifact_fingerprint, relative_path
    from .training import memory_decision, project_path

    decision, epoch = memory_decision(), better_epoch(work, name)
    adapter = r35.checkpoints(name, work)[epoch - 1]
    target = project_path(output)
    if not (target / "merge_manifest.json").is_file():
        shutil.rmtree(target, ignore_errors=True)  # only ever a partial merge of ours
        merge(decision["model_id"], str(adapter), output, decision["revision"],
              {"split": "dev", "checkpoint": relative_path(adapter), "epoch": epoch,
               "artifact_sha256": artifact_fingerprint(adapter), "source": source})
    write_json(receipt, load_config(target / "merge_manifest.json"))


def final(model: str, seed: int):
    from .training import memory_decision, project_path

    decision = memory_decision()
    base, revision = decision["model_id"], decision["revision"]
    if model == "sft":
        adapter = r35.checkpoints(f"sft-{seed}", WORK)[best_epoch(seed) - 1]
    else:
        adapter = project_path(load_config(REPORT / f"selected_{model}-{seed}.json")["checkpoint"])
        if model == "staged":
            base, revision = str(project_path(merged(seed))), None
    r36.score_final(WORK / "final" / f"{model}-{seed}.json", base, revision, adapter,
                    r36.final_items(load_config(CFG)))


def pooled(differences: list[list[int]], draws: int) -> dict:
    """Mean paired difference over seeds, with questions (not seeds) resampled."""
    import numpy as np
    per_question = np.mean(np.array(differences), axis=0)
    rng = np.random.default_rng(0)
    means = [per_question[rng.integers(0, len(per_question), len(per_question))].mean() for _ in range(draws)]
    return {"delta_pp": 100 * float(per_question.mean()),
            "ci_pp": [100 * float(x) for x in np.percentile(means, [2.5, 97.5])]}


def verdict(result: dict, by_seed: list[float], margin: float) -> str:
    low, high = result["ci_pp"]
    if low > 0 and min(by_seed) > 0:
        return "better"
    if high < 0 and max(by_seed) < 0:
        return "worse"
    return "matches within margin" if low > -margin else "inconclusive"


def report(seeds: list[int], output):
    config = load_config(CFG)
    earlier = {"sft": "C", "staged": "C-GRPO", "direct": "direct"}
    runs = {f"{m}-{s}": load_config(WORK / "final" / f"{m}-{s}.json")["rows"] for s in seeds for m in MODELS}
    runs |= {f"{m}-{config['earlier_seed']}": load_config(r36.WORK / "final" / f"{old}.json")["rows"]
             for m, old in earlier.items()}
    ids = [x["id"] for x in runs[f"direct-{seeds[0]}"]]
    if len(ids) != config["final"]["count"] or any([x["id"] for x in rows] != ids for rows in runs.values()):
        raise ValueError("Final rows are not paired")
    result = {"dataset": "GSM1k, deduplicated against GSM8K", "new_seeds": seeds,
              "planned_seeds": config["seeds"], "complete": seeds == config["seeds"],
              "primary": "staged minus direct, strict, mean over the new seeds",
              "counts": {name: r36.counts(rows) for name, rows in runs.items()}, "comparisons": {}}
    for left, right in (("direct", "staged"), ("sft", "staged")):
        entry = {}
        for score in ("strict", "clear"):
            pairs = [[int(b[score]) - int(a[score]) for a, b in
                      zip(runs[f"{left}-{s}"], runs[f"{right}-{s}"], strict=True)] for s in seeds]
            entry[score] = {**pooled(pairs, config["bootstrap_draws"]),
                            "by_seed_pp": {str(s): 100 * sum(d) / len(d) for s, d in zip(seeds, pairs)}}
        entry["by_seed"] = {str(s): r36.compare(runs[f"{left}-{s}"], runs[f"{right}-{s}"])
                            for s in (config["earlier_seed"], *seeds)}
        result["comparisons"][f"{right}_minus_{left}"] = entry
    primary = result["comparisons"]["staged_minus_direct"]["strict"]
    result["verdict"] = verdict(primary, list(primary["by_seed_pp"].values()),
                                config["noninferiority_margin_pp"])
    questions = {x["id"]: x["question"] for x in r36.final_items(config)}
    result["number_use"] = r36.number_use(runs, questions)
    result["selected"] = {f"{m}-{s}": {k: load_config(REPORT / f"selected_{m}-{s}.json")[k]
                                       for k in ("step", "correct")}
                          for s in seeds for m in ("staged", "direct")}
    write_json(output, result)
    print(json.dumps(result, indent=2), flush=True)


def stages() -> list:
    from .recipe_mask import stages as mask_stages
    module, jobs, seeds = "src.recipe_seeds", mask_stages(), load_config(CFG)["seeds"]

    def add(name, args, output, gpu=True):
        jobs.append((name, module, [str(a) for a in args], output, gpu))
    for i, s in enumerate(seeds, 1):
        add(f"sft-{s}", ["sft", "--seed", s], WORK / f"train_sft-{s}.json")
        for e in (1, 2):
            add(f"dev_sft-{s}-{e}", ["dev", "--seed", s, "--epoch", e], WORK / "dev" / f"sft-{s}-{e}.json")
        add(f"merge-{s}", ["merge", "--seed", s], WORK / f"merged-{s}.json", False)
        for route in TEMPLATES:
            add(f"grpo_{route}-{s}", ["grpo", "--seed", s, "--model", route], WORK / f"grpo_{route}-{s}.json")
            add(f"select_{route}-{s}", ["select", "--seed", s, "--model", route],
                REPORT / f"selected_{route}-{s}.json")
        for m in MODELS:
            add(f"final_{m}-{s}", ["final", "--seed", s, "--model", m], WORK / "final" / f"{m}-{s}.json")
        last = i == len(seeds)
        add(f"report-{s}", ["report", "--seed", s], REPORT / ("summary.json" if last else f"through_{s}.json"), False)
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("sft", "dev", "merge", "grpo", "select", "final", "report"))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epoch", type=int, choices=(1, 2))
    parser.add_argument("--model", choices=MODELS)
    args = parser.parse_args()
    seeds = load_config(CFG)["seeds"]
    if args.seed not in seeds:
        parser.error("not a planned seed")
    if args.stage == "sft":
        train_sft(args.seed)
    elif args.stage == "dev":
        evaluate_sft(args.seed, args.epoch)
    elif args.stage == "merge":
        merge_sft(args.seed)
    elif args.stage == "grpo":
        r36.run_grpo(config_path(args.model, args.seed), WORK / f"grpo_{args.model}-{args.seed}.json")
    elif args.stage == "select":
        r36.run_selection(config_path(args.model, args.seed))
    elif args.stage == "final":
        final(args.model, args.seed)
    else:
        done = seeds[:seeds.index(args.seed) + 1]
        report(done, REPORT / ("summary.json" if done == seeds else f"through_{args.seed}.json"))


if __name__ == "__main__":
    main()
