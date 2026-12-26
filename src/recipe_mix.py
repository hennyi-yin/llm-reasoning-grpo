"""Round 44: can GRPO repair SFT on very short solutions, and does a small share of long ones help?

S  GRPO after SFT on the model's own very short solutions; round 42 trained the SFT step
X  SFT on the human solutions with 10% of them replaced by the model's usual long ones, then GRPO
Rounds 37 and 38 supply GRPO alone, the model's own solutions, and human solutions, each with
the same seeds and GRPO recipe. Rules are in docs/recipe-mix.md.
"""
from __future__ import annotations

import argparse
import json
import random
from statistics import median

from . import recipe_after as r38
from . import recipe_controls as r36
from . import recipe_length as r42
from . import recipe_seeds as r37
from . import recipe_sft as r35
from .common import ROOT, load_config, sha256_file, write_json

CFG = ROOT / "configs/recipe_mix.yaml"
WORK = ROOT / "results/followup/work/recipe_mix"
REPORT = ROOT / "results/recipe_mix"
STEPS, BLOCK = 600, 100


def merged(name: str) -> str:
    return f"checkpoints/recipe_mix/{name}-merged"


def grpo_config(name: str, seed: int) -> dict:
    """Round 38's GRPO settings with only the starting model and paths changed."""
    config = r38.grpo_config(name, seed)
    config.update(model=merged(name), output_dir=f"checkpoints/recipe_mix/{name}",
                  log_dir=f"results/followup/work/recipe_mix/logs/grpo-{name}")
    config["selection"].update(result_dir=f"results/followup/work/recipe_mix/dev_grpo/{name}",
                               output_path=f"results/recipe_mix/selected_{name}.json")
    return config


def config_path(name: str, seed: int) -> str:
    path, config = WORK / "configs" / f"{name}.json", grpo_config(name, seed)
    if path.exists() and load_config(path) != config:
        raise ValueError(f"{path.name} changed since the run started")
    if not path.exists():
        write_json(path, config)
    return path.relative_to(ROOT).as_posix()


def sft_work(name: str):
    return r42.WORK if name.startswith("S") else WORK


def mixed(rows: list[dict], share: float, seed: int) -> tuple[list[tuple[str, str]], list[str]]:
    """Human solutions, except for a random share of the questions, which get the model's own."""
    own = set(random.Random(seed).sample([x["id"] for x in rows], round(share * len(rows))))
    return [(x["question"], x["self" if x["id"] in own else "human"]) for x in rows], sorted(own)


def train(seed: int):
    config, rows = load_config(CFG), r36.round35_rows()
    pairs, own = mixed(rows, config["own_share"], seed)
    r35.fit(f"X-{seed}", pairs, config["learning_rate"], seed, WORK,
            {"train_sha256": sha256_file(r35.WORK / "train.json"), "own_questions": own})


def final(phase: str, name: str):
    from .training import memory_decision, project_path

    decision = memory_decision()
    if phase == "sft":
        base, revision = decision["model_id"], decision["revision"]
        adapter = r35.checkpoints(name, sft_work(name))[r37.better_epoch(sft_work(name), name) - 1]
    else:
        base, revision = str(project_path(merged(name))), None
        adapter = project_path(load_config(REPORT / f"selected_{name}.json")["checkpoint"])
    r36.score_final(WORK / "final" / f"{phase}_{name}.json", base, revision, adapter,
                    r36.final_items(load_config(CFG)))


def lengths(name: str) -> list[dict]:
    """Mean length of GRPO's own samples, per block of steps."""
    path = WORK / "logs" / f"grpo-{name}" / "metrics.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.is_file() else []
    result = []
    for end in range(BLOCK, STEPS + 1, BLOCK):
        # A resumed run logs some steps twice; the later entry is the one that counted.
        part = {x["step"]: x["completions/mean_length"] for x in rows
                if end - BLOCK < x["step"] <= end and "completions/mean_length" in x}
        if part:
            result.append({"steps": f"{end - BLOCK + 1}-{end}", "mean_tokens": sum(part.values()) / len(part)})
    return result


def long_answers(rows: list[dict], base: list[dict], share: float) -> dict:
    """Answers at least `share` as long as the untrained model's answer to the same question."""
    chosen = [x for x, b in zip(rows, base, strict=True) if x["n_tokens"] >= share * b["n_tokens"]]
    return {"long_answers": len(chosen), "long_and_clear": sum(x["clear"] for x in chosen)}


def average(per_seed: dict[int, list[int]], draws: int) -> dict:
    return {**r37.pooled(list(per_seed.values()), draws),
            "by_seed_pp": {str(s): 100 * sum(d) / len(d) for s, d in per_seed.items()}}


def repair(before: dict, after: dict, margin: float) -> dict:
    """Both are this route minus GRPO alone, before and after its own GRPO."""
    if before["ci_pp"][0] > -margin:
        return {"repaired_share": None, "verdict": "no harm to repair"}
    share = 1 - after["delta_pp"] / before["delta_pp"]
    worse = after["ci_pp"][1] < 0 and max(after["by_seed_pp"].values()) < 0
    if after["ci_pp"][0] > -margin:
        label = "repaired"
    elif worse:
        label = "partly repaired" if share >= .5 else "not repaired"
    else:
        label = "unclear"
    return {"repaired_share": share, "verdict": label}


def report(names: list[str], output):
    config = load_config(CFG)
    seeds, draws = config["seeds"], config["bootstrap_draws"]
    runs = {}
    for name in names:
        source = r42.WORK / "final" / f"{name}.json" if name.startswith("S") else WORK / "final" / f"sft_{name}.json"
        runs[f"sft_{name}"] = load_config(source)["rows"]
        runs[f"grpo_{name}"] = load_config(WORK / "final" / f"grpo_{name}.json")["rows"]
    for s in seeds:
        runs[f"direct-{s}"] = load_config(r37.WORK / "final" / f"direct-{s}.json")["rows"]
        runs[f"grpo_own-{s}"] = load_config(r37.WORK / "final" / f"staged-{s}.json")["rows"]
        for p in ("sft", "grpo"):
            runs[f"{p}_A-{s}"] = load_config(r38.WORK / "final" / f"{p}_A-{s}.json")["rows"]
    runs["base"] = load_config(r42.WORK / "final" / "base.json")["rows"]
    ids = [x["id"] for x in runs["base"]]
    if len(ids) != config["final"]["count"] or any([x["id"] for x in rows] != ids for rows in runs.values()):
        raise ValueError("Final rows are not paired")

    def minus(right, left, score):
        done = [s for s in seeds if f"{right}-{s}" in runs]
        return {s: [int(b[score]) - int(a[score]) for a, b in
                    zip(runs[f"{left}-{s}"], runs[f"{right}-{s}"], strict=True)] for s in done}
    routes = {}
    for arm in [a for a in config["arms"] if any(n.startswith(a) for n in names)]:
        entry = {}
        for score in ("clear", "strict"):
            gain, human = minus(f"grpo_{arm}", f"sft_{arm}", score), minus("grpo_A", "sft_A", score)
            values = {"before_minus_direct": minus(f"sft_{arm}", "direct", score),
                      "after_minus_direct": minus(f"grpo_{arm}", "direct", score), "gain": gain,
                      "before_minus_human": minus(f"sft_{arm}", "sft_A", score),
                      "after_minus_human": minus(f"grpo_{arm}", "grpo_A", score),
                      "gain_minus_human_gain": {s: [a - b for a, b in zip(gain[s], human[s], strict=True)]
                                                for s in gain}}
            entry[score] = {k: average(v, draws) for k, v in values.items()}
        entry["reading"] = repair(entry["clear"]["before_minus_direct"], entry["clear"]["after_minus_direct"],
                                  config["margin_pp"])
        extra = entry["clear"]["gain_minus_human_gain"]
        entry["reading"]["gains_more_than_human"] = extra["ci_pp"][0] > 0 and min(extra["by_seed_pp"].values()) > 0
        routes[arm] = entry
    result = {"dataset": "GSM1k, deduplicated against GSM8K", "finished": names,
              "complete": names == run_names(), "primary": "S after GRPO minus GRPO alone, clear score",
              "counts": {n: {**r36.counts(rows), "median_tokens": median(x["n_tokens"] for x in rows),
                             **long_answers(rows, runs["base"], config["long_answer"])}
                         for n, rows in runs.items()},
              "routes": routes, "grpo_sample_lengths": {n: lengths(n) for n in names}}
    write_json(output, result)
    print(json.dumps(result, indent=2), flush=True)


def run_names() -> list[str]:
    config = load_config(CFG)
    return [f"{a}-{s}" for a in config["arms"] for s in config["seeds"]]


def report_path(last: str):
    return REPORT / ("summary.json" if last == run_names()[-1] else f"through_{last}.json")


def stages() -> list:
    jobs, module = [], "src.recipe_mix"

    def add(name, args, output, gpu=True):
        jobs.append((name, module, [str(a) for a in args], output, gpu))
    for name in run_names():
        which = ["--name", name]
        if name.startswith("X"):
            add(f"train_{name}", ["train", *which], WORK / f"train_{name}.json")
            for e in (1, 2):
                add(f"dev_{name}-{e}", ["dev", *which, "--epoch", e], WORK / "dev" / f"{name}-{e}.json")
            add(f"final_sft_{name}", ["final", *which, "--phase", "sft"], WORK / "final" / f"sft_{name}.json")
        add(f"merge_{name}", ["merge", *which], WORK / f"merged_{name}.json", False)
        add(f"grpo_{name}", ["grpo", *which], WORK / f"grpo_{name}.json")
        add(f"select_{name}", ["select", *which], REPORT / f"selected_{name}.json")
        add(f"final_grpo_{name}", ["final", *which, "--phase", "grpo"], WORK / "final" / f"grpo_{name}.json")
        add(f"report_{name}", ["report", *which], report_path(name), False)
    return jobs


def main():
    names = run_names()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "dev", "merge", "grpo", "select", "final", "report"))
    parser.add_argument("--name", choices=names, required=True)
    parser.add_argument("--epoch", type=int, choices=(1, 2))
    parser.add_argument("--phase", choices=("sft", "grpo"))
    args = parser.parse_args()
    name, seed = args.name, int(args.name.split("-")[1])
    if args.stage in ("train", "dev") and name.startswith("S"):
        parser.error("round 42 trained arm S")
    if args.stage == "train":
        train(seed)
    elif args.stage == "dev":
        r35.score_dev(f"{name}-{args.epoch}", r35.checkpoints(name, WORK)[args.epoch - 1], WORK)
    elif args.stage == "merge":
        r37.merge_best(sft_work(name), name, merged(name), WORK / f"merged_{name}.json", f"round 44 arm {name}")
    elif args.stage == "grpo":
        r36.run_grpo(config_path(name, seed), WORK / f"grpo_{name}.json")
    elif args.stage == "select":
        r36.run_selection(config_path(name, seed))
    elif args.stage == "final":
        final(args.phase, name)
    else:
        report(names[:names.index(name) + 1], report_path(name))


if __name__ == "__main__":
    main()
