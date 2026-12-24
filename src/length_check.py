"""Do the masked models score better because of what they learned, or because they write more?

Leaving surprising words out of SFT (M) raised accuracy over a random mask (R), and also
made answers about twice as long. Two free checks, with rules in docs/length-check.md:
  match    the M minus R gap at equal answer length, from saved answers
  prompts  ask every model for short, usual and detailed answers, and compare again
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import median

from .common import ROOT, load_config, sha256_file, write_json
from .extract import last_boxed, numeric_equal
from .prompts import INSTRUCTION

REPORT = ROOT / "results/length_check"
WORK = ROOT / "results/followup/work/length_check"
INSTRUCTIONS = {
    "usual": INSTRUCTION,
    "brief": load_config("configs/recipe_controls.yaml")["sampling"]["instruction"],
    "detailed": "Solve the problem step by step, explaining the reason for every step in full sentences, "
                "then give the final answer as \\boxed{answer}."}
MODELS = ("base", "A", "M", "R")
DRAWS, NEAR, SAME_LENGTH, LONG_ENOUGH = 10_000, .20, 1.25, .8


def right(row: dict) -> int:
    return int(row["clear"] if "clear" in row else numeric_equal(row["candidate"], row["gold"]))


def interval(values) -> list[float]:
    import numpy as np
    return [float(x) for x in np.percentile(values, [2.5, 97.5])]


def gap(low: list[dict], high: list[dict]) -> dict:
    """High minus low in points, with a 95% interval from resampling questions."""
    import numpy as np
    d = np.array([right(b) - right(a) for a, b in zip(low, high, strict=True)], dtype=float)
    rows = np.random.default_rng(0).integers(0, len(d), (DRAWS, len(d)))
    return {"questions": len(d), "delta_pp": 100 * float(d.mean()), "ci_pp": interval(100 * d[rows].mean(axis=1))}


def label(kept_ci_low: float, kept: float, upper: float, half: float) -> str:
    if kept >= half and kept_ci_low > 0:
        return "length does not carry it"
    return "length may carry it" if upper < half else "unclear"


def match(pairs: list[tuple[list[dict], list[dict]]]) -> dict:
    """`pairs` holds (R rows, M rows) per seed. A question's seeds are resampled together."""
    import numpy as np
    ids = [x["id"] for x in pairs[0][0]]
    if any([x["id"] for x in rows] != ids for pair in pairs for rows in pair):
        raise ValueError("Rows are not paired")
    d = np.array([[right(m) - right(r) for r, m in zip(*pair)] for pair in pairs], dtype=float)
    x = np.array([[math.log(m["n_tokens"] / r["n_tokens"]) for r, m in zip(*pair)] for pair in pairs])
    near = np.abs(x) <= math.log(1 + NEAR)

    def at_equal_length(columns):  # a line through gap against log length ratio, read at ratio 1
        a, b = x[:, columns].ravel(), d[:, columns].ravel()
        return b.mean() - np.cov(a, b, bias=True)[0, 1] / a.var() * a.mean()

    def among_near(columns):
        keep = near[:, columns]
        return d[:, columns][keep].mean() if keep.any() else np.nan
    draws = np.random.default_rng(0).integers(0, len(ids), (DRAWS, len(ids)))
    everything, full = np.arange(len(ids)), 100 * float(d.mean())
    result = {"questions": len(ids), "seeds": len(pairs), "gap_pp": full,
              "median_length_ratio": float(np.exp(np.median(x))),
              "similar_length_share": float(near.mean())}
    for name, value in (("line_at_equal_length", at_equal_length), ("similar_length_only", among_near)):
        sampled = np.array([100 * value(c) for c in draws])
        point, ci = 100 * float(value(everything)), interval(sampled[~np.isnan(sampled)])
        result[name] = {"delta_pp": point, "ci_pp": ci, "reading": label(ci[0], point, ci[1], full / 2)}
    readings = {result[k]["reading"] for k in ("line_at_equal_length", "similar_length_only")}
    result["reading"] = readings.pop() if len(readings) == 1 else "unclear"
    return result


def judge_prompts(runs: dict) -> dict:
    """`runs` maps MODEL_PROMPT to rows on the same questions."""
    length = {n: median(x["n_tokens"] for x in rows) for n, rows in runs.items()}
    full, kept = gap(runs["R_usual"], runs["M_usual"]), gap(runs["R_usual"], runs["M_brief"])
    gained, half = gap(runs["R_usual"], runs["R_detailed"]), full["delta_pp"] / 2
    result = {"M_minus_R": full, "short_M_minus_R": kept, "detailed_R_minus_R": gained,
              "cost_of_brevity": {m: gap(runs[f"{m}_brief"], runs[f"{m}_usual"]) for m in MODELS},
              "counts": {n: {"clear": sum(map(right, rows)), "strict": sum(x["strict"] for x in rows),
                             "median_tokens": length[n]} for n, rows in runs.items()}}
    if full["ci_pp"][0] <= 0:
        return {**result, "short_M": "no gap to explain", "detailed_R": "no gap to explain"}
    result["short_M"] = (label(kept["ci_pp"][0], kept["delta_pp"], kept["ci_pp"][1], half)
                         if length["M_brief"] <= SAME_LENGTH * length["R_usual"] else "M did not become short enough")
    result["detailed_R"] = ("R did not become long enough" if length["R_detailed"] < LONG_ENOUGH * length["M_usual"]
                            else "length or the new prompt helps" if gained["ci_pp"][0] > 0 and gained["delta_pp"] >= half
                            else "writing more is not enough" if gained["ci_pp"][1] < half else "unclear")
    return result


def adapters(round35: Path, round37: Path) -> dict:
    """The epochs that rounds 35 and 37 selected, checked against their training receipts."""
    found = {}
    for arm in ("A", "M", "R"):
        root, short = (round35, "recipe_sft") if arm == "A" else (round37, "recipe_seeds")
        work = root / "results/followup/work" / short
        report = root / "results" / short / ("comparison.json" if arm == "A" else "mask.json")
        epoch = int(load_config(report)["selected"][arm].split("-")[1])
        folders = sorted((work / "adapters" / arm).glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
        path = folders[epoch - 1]
        if sha256_file(path / "adapter_model.safetensors") != load_config(
                work / f"train_{arm}.json")["adapter_sha256"][path.name]:
            raise ValueError(f"Arm {arm}'s adapter changed")
        found[arm] = path
    return found


def generate(round35: Path, round37: Path):
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    from .data import load_items
    from .recipe_sft import clear_candidate
    from .training import memory_decision, pinned_local_model

    decision, settings, items = memory_decision(), load_config("configs/eval.yaml"), load_items("gsm8k", "dev")
    paths = adapters(round35, round37)
    llm = LLM(model=pinned_local_model(decision["model_id"], decision["revision"]), dtype=settings["dtype"],
              seed=settings["seed"], max_model_len=settings["max_model_len"], enable_lora=True, max_lora_rank=16,
              gpu_memory_utilization=settings["gpu_memory_utilization"])
    params = SamplingParams(temperature=0.0, max_tokens=settings["max_tokens"]["gsm8k"], seed=0)
    for number, model in enumerate(MODELS):
        request = LoRARequest(model, number, str(paths[model])) if model != "base" else None
        for prompt, instruction in INSTRUCTIONS.items():
            path = WORK / f"{model}_{prompt}.json"
            if path.exists():
                continue
            outputs = llm.chat([[{"role": "user", "content": f"{x['question']}\n\n{instruction}"}] for x in items],
                               params, lora_request=request)
            rows = []
            for item, output in zip(items, outputs, strict=True):
                answer = output.outputs[0]
                candidate, _ = clear_candidate(answer.text, answer.finish_reason != "length")
                rows.append({"id": item["id"], "gold": item["gold"], "text": answer.text,
                             "strict": numeric_equal(last_boxed(answer.text), item["gold"]),
                             "clear": numeric_equal(candidate, item["gold"]), "n_tokens": len(answer.token_ids)})
            write_json(path, {"model": model, "instruction": instruction, "rows": rows})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    m = modes.add_parser("match")
    m.add_argument("--name", required=True, help="names the report")
    m.add_argument("--pair", nargs=2, action="append", required=True, metavar=("R_JSON", "M_JSON"))
    p = modes.add_parser("prompts")
    p.add_argument("--round35", type=Path, required=True)
    p.add_argument("--round37", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "match":
        result = match([tuple(load_config(Path(x).resolve())["rows"] for x in pair) for pair in args.pair])
        output = REPORT / f"match_{args.name}.json"
    else:
        generate(args.round35, args.round37)
        result = judge_prompts({f"{a}_{b}": load_config(WORK / f"{a}_{b}.json")["rows"]
                                for a in MODELS for b in INSTRUCTIONS})
        output = REPORT / "prompts.json"
    write_json(output, result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
