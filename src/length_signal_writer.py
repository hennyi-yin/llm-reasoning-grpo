"""Does the length signal differ between the two writers of round 42's short solutions?

The measure of docs/length-signal.md on round 42's models H (human) and S (the model's own very
short solutions), which share the questions and the length. H and S are the epochs that round 42
scored, which can differ. E is H at the epoch of S, so that S and E also share the number of SFT
steps. Inference only, on dev questions. Reuses the original model's samples from the first check.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import length_signal as signal
from . import recipe_seeds as r37
from . import recipe_sft as r35
from .common import ROOT, load_config, sha256_file, write_json

WORK = ROOT / "results/followup/work/length_signal_writer"
REPORT = ROOT / "results/length_signal_writer"
SEEDS = (43, 44)
MODELS = [f"{arm}-{seed}" for arm in "HSE" for seed in SEEDS]


def adapters(round42: Path) -> dict:
    work, result = round42 / "results/followup/work/recipe_length", {}
    for model in MODELS:
        arm, seed = model.split("-")
        epoch = r37.better_epoch(work, f"{'H' if arm == 'H' else 'S'}-{seed}")
        result[model] = r35.checkpoints(f"{'S' if arm == 'S' else 'H'}-{seed}", work)[epoch - 1]
    return result


def compare(base: list[dict], rows: dict) -> dict:
    result = {"models": {}, "S_minus_H": {}, "S_minus_E": {}}
    for model in MODELS:
        judged = signal.judge({"base": base, "A": rows[model]})
        result["original"] = judged["base"]
        # GRPO learns only from questions whose samples are not all right or all wrong.
        result["models"][model] = {**judged["A"], **judged["reading"], "questions_with_right_and_wrong":
                                   len(signal.length_push(rows[model], False)) / len(rows[model])}
    for seed in SEEDS:
        for other in "HE":
            for name, finished in (("push", False), ("push_finished_only", True)):
                h, s = (signal.length_push(rows[f"{arm}-{seed}"], finished) for arm in (other, "S"))
                result[f"S_minus_{other}"].setdefault(str(seed), {})[name] = signal.interval(
                    [s[i] - h[i] for i in h if i in s])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round42", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True, help="base.json of the first length-signal check")
    args = parser.parse_args()
    chosen = adapters(args.round42)
    signal.generate(chosen, WORK)
    files = {"base": args.base, **{m: WORK / f"{m}.json" for m in MODELS}}
    rows = {m: load_config(p)["rows"] for m, p in files.items()}
    result = {**compare(rows.pop("base"), rows), "checkpoints": {m: p.name for m, p in chosen.items()}, "sha256": {m: sha256_file(p) for m, p in files.items()}}
    write_json(REPORT / "summary.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
