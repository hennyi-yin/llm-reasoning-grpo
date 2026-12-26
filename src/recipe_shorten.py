"""Round 45: which cut of a human solution does harm, fewer words or fewer steps?

SFT only, on one set of questions with long human solutions:
H  the human solution
W  fewer words: the earlier calculations stand alone, the last sentence keeps its wording
T  fewer steps: only the last sentence, with the earlier calculations put into its expression
W and T end with the same sentence, so they differ only in whether the intermediate results are
written. A script makes the cuts from GSM8K's own calculation marks. Rules: docs/recipe-shorten.md.
"""
from __future__ import annotations

import argparse
import ast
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
from .recipe_filler import value

CFG = ROOT / "configs/recipe_shorten.yaml"
WORK = ROOT / "results/followup/work/recipe_shorten"
REPORT = ROOT / "results/recipe_shorten"
KINDS = {"H": "human", "W": "fewer_words", "T": "fewer_steps"}
MARK = re.compile(r"<<([^<>=]+)=([^<>=]+)>>")
NUMBER = re.compile(r"(?<![\d.])(?:\d[\d,]*(?:\.\d+)?|\.\d+)")
WRITTEN = re.compile(r"[\d.$(][\d\s.,$()+*/x×-]*$")  # the expression in front of an equals sign

# Numbers a solution may use without explaining them: small counts written as words, and units.
COMMON = {*range(13), 24, 30, 31, 52, 60, 100, 365, 1000}


def compute(expression: str) -> float:
    """The value of an expression made of numbers, + - * / and brackets."""
    def walk(node):
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.BinOp):
            a, b = walk(node.left), walk(node.right)
            if isinstance(node.op, ast.Add):
                return a + b
            if isinstance(node.op, ast.Sub):
                return a - b
            if isinstance(node.op, ast.Mult):
                return a * b
            if isinstance(node.op, ast.Div):
                return a / b
        raise ValueError("Not plain arithmetic")
    # GSM8K also writes numbers such as 05, which Python rejects.
    return walk(ast.parse(re.sub(r"(?<![\d.])0+(?=\d)", "", expression.replace(",", "")).strip(), mode="eval"))


def spaced(expression: str) -> str:
    return re.sub(r"\s*([-+*/])\s*", r" \1 ", expression.strip())


def put_in(expressions: list[str], results: list[str]) -> str | None:
    """The last expression with every earlier result replaced by how it was calculated.

    None unless each is used exactly once, so that no calculation is lost or written twice."""
    done, used = [], []
    for expression in expressions:
        def replace(match):
            for i, result in enumerate(results[:len(done)]):
                if math.isclose(value(match.group()), value(result), rel_tol=1e-9):
                    used.append(i)
                    return f"({done[i]})"
            return match.group()
        done.append(NUMBER.sub(replace, expression))
    return done[-1] if sorted(used) == list(range(len(done) - 1)) else None


def cuts(question: str, answer: str) -> tuple[int, str, str] | None:
    """Steps, the text with fewer words and the one with fewer steps, or None if the cut is unsafe."""
    body, gold = answer.rsplit("####", 1)
    lines = [x for x in body.strip().split("\n") if x.strip()]
    marks = MARK.findall(body)
    # An equals sign without a mark is a calculation that the cuts would lose.
    if not lines or MARK.sub("", body).count("=") != len(marks) or body.count("<<") != len(marks) or len(MARK.findall(lines[-1])) != 1:
        return None
    expressions, results = [spaced(e) for e, _ in marks], [r.strip() for _, r in marks]
    if not all(re.search(r"\S [-+*/] \S", e) for e in expressions):  # such as 15=15, which calculates nothing
        return None
    try:
        numbers = [value(x) for x in results]
        given = {value(x) for x in NUMBER.findall(question)}
        # A result that is also given, or found twice, could be put in at the wrong place.
        if len(set(numbers)) != len(numbers) or given & set(numbers[:-1]):
            return None
        known = given | {x / 100 for x in given} | COMMON
        for i, e in enumerate(expressions):
            if any(value(x) not in known | set(numbers[:i]) for x in NUMBER.findall(e)):
                return None  # worked out without being written as a calculation
        merged = put_in(expressions, results)
        if merged is None or not math.isclose(numbers[-1], value(gold.strip()), rel_tol=1e-9) or not all(
                math.isclose(compute(e), n, rel_tol=1e-6) for e, n in zip([*expressions, merged], [*numbers, numbers[-1]])):
            return None
    except (ValueError, SyntaxError, ZeroDivisionError):
        return None
    mark = MARK.search(lines[-1])
    before = re.fullmatch(r"(.*?)\s*=\s*(\$?\s*)", lines[-1][:mark.start()], re.S)
    written = before and WRITTEN.search(before[1])
    if not written or [value(x) for x in NUMBER.findall(written[0])] != [value(x) for x in NUMBER.findall(expressions[-1])]:
        return None

    opening, ending = before[1][:written.start()], before[2] + lines[-1][mark.end():]
    said = [value(x) for x in NUMBER.findall(f"{opening} {ending.replace(results[-1], '', 1)}")]
    left = [value(x) for x in NUMBER.findall(merged)]
    if set(said + left) & set(numbers[:-1]) or numbers[-1] in [value(x) for x in NUMBER.findall(opening)]:
        return None  # an earlier result is still there, or the answer comes before its calculation

    def last(expression):
        return f"{opening}{expression} = {ending}".strip()
    earlier = [f"{e} = {r}" for e, r in zip(expressions[:-1], results)]
    return len(marks), "\n".join([*earlier, last(expressions[-1])]), last(merged)


def select(rows: list[dict], answers: dict, length, config: dict) -> list[dict]:
    """The longer human solutions among those with the same number of steps."""
    c, by_steps = config["data"], {}
    for x in rows:
        cut = cuts(x["question"], answers[x["id"]])
        if cut and c["steps"][0] <= cut[0] <= c["steps"][1]:
            closing = r35.CLOSING.format(x["gold"])
            row = {k: x[k] for k in ("id", "question", "gold", "human", "human_tokens")} | {"steps": cut[0]}
            for kind, text in zip(("fewer_words", "fewer_steps"), cut[1:]):
                row[kind] = f"{text}\n{closing}"
                row[f"{kind}_tokens"] = length(x["question"], row[kind])[1]
            by_steps.setdefault(cut[0], []).append(row)
    chosen = {x["id"] for group in by_steps.values() for x in
              sorted(group, key=lambda x: (-x["human_tokens"], x["id"]))[:round(c["longest_share"] * len(group))]}
    return [x for x in (y for g in by_steps.values() for y in g) if x["id"] in chosen]


def build(round35: Path):
    from transformers import AutoTokenizer
    from .data import load_items
    from .math_sft import chat_lengths
    from .training import memory_decision, pinned_local_model

    config, decision = load_config(CFG), memory_decision()
    source = round35 / "results/followup/work/recipe_sft/train.json"
    if sha256_file(source) != load_config(round35 / "results/recipe_sft/data.json")["train_sha256"]:
        raise ValueError("Round 35 training data changed")
    rows = load_config(source)["rows"]
    answers = {x["id"]: x["answer"] for x in load_items("gsm8k", "train")}
    tokenizer = AutoTokenizer.from_pretrained(
        pinned_local_model(decision["model_id"], decision["revision"]), local_files_only=True)
    kept = select(rows, answers, lambda q, a: chat_lengths(tokenizer, q, a), config)
    n = max(1, len(kept))
    tokens = {a: sum(x[f"{k}_tokens"] for x in kept) / n for a, k in KINDS.items()}
    result = {"config": config, "round35_questions": len(rows), "kept": len(kept),
              "repeats": math.ceil(config["data"]["min_rows_per_epoch"] / n),
              "tokens_per_solution": tokens, "steps_per_solution": sum(x["steps"] for x in kept) / n,
              "human_tokens_round_35": sum(x["human_tokens"] for x in rows) / len(rows)}
    print(json.dumps(result, indent=2), flush=True)
    if len(kept) < config["data"]["min_questions"]:
        raise SystemExit("Too few questions can be cut safely")
    if abs(tokens["T"] / tokens["W"] - 1) > config["data"]["max_length_gap"]:
        raise SystemExit("The two cuts differ too much in length")
    # Written only now, so that rejected data cannot be trained on.
    write_json(WORK / "train.json", {"rows": kept})
    write_json(REPORT / "data.json", result | {"train_sha256": sha256_file(WORK / "train.json")})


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


def cost(x: dict, margin: float) -> str:
    low, high = x["ci_pp"]
    seeds = x["by_seed_pp"].values()
    if low > 0 and min(seeds) > 0:
        return "does harm"
    if high < 0 and max(seeds) < 0:
        return "helps"
    return "no harm above the margin" if high < margin else "unclear"


def report(seeds: list[int], output):
    config = load_config(CFG)
    runs = {n: load_config(WORK / "final" / f"{n}.json")["rows"]
            for n in ("base", *(f"{a}-{s}" for a in config["arms"] for s in seeds))}
    ids = [x["id"] for x in runs["base"]]
    if len(ids) != config["final"]["count"] or any([x["id"] for x in rows] != ids for rows in runs.values()):
        raise ValueError("Final rows are not paired")
    draws = config["bootstrap_draws"]
    compared = {f"{b}_minus_{a}": {k: r42.difference(runs, a, b, seeds, k, draws) for k in ("clear", "strict")}
                for a, b in (("H", "base"), ("W", "H"), ("T", "W"), ("T", "H"))}
    gap = {s: [int(w["clear"]) * 2 - int(h["clear"]) - int(t["clear"]) for h, w, t in
               zip(*(runs[f"{a}-{s}"] for a in "HWT"), strict=True)] for s in seeds}
    extra = {**r37.pooled(list(gap.values()), draws), "by_seed_pp": {str(s): 100 * sum(d) / len(d) for s, d in gap.items()}}
    counts = {n: {**r36.counts(rows), "median_tokens": median(x["n_tokens"] for x in rows)} for n, rows in runs.items()}
    margin = config["margin_pp"]
    result = {"dataset": "GSM1k, deduplicated against GSM8K", "seeds": seeds, "complete": seeds == config["seeds"],
              "primary": "W minus T, clear score, mean over seeds", "counts": counts, "comparisons": compared,
              "steps_cost_minus_words_cost": extra,
              "readings": {"leaving_out_steps": cost(compared["W_minus_T"]["clear"], margin),
                           "leaving_out_words": cost(compared["H_minus_W"]["clear"], margin),
                           "worse_cut": {"does harm": "steps", "helps": "words"}.get(cost(extra, margin), "unclear")},
              "data": {k: v for k, v in load_config(REPORT / "data.json").items() if k != "config"},
              "epochs": {n: r37.better_epoch(WORK, n) for n in runs if n != "base"}}
    write_json(output, result)
    print(json.dumps(result, indent=2), flush=True)


def run_names() -> list[str]:
    config = load_config(CFG)
    return [f"{a}-{s}" for s in config["seeds"] for a in config["arms"]]


def stages() -> list:
    jobs, module, config = [], "src.recipe_shorten", load_config(CFG)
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
    modes.add_parser("build").add_argument("--round35", type=Path, required=True)
    seeds, names = load_config(CFG)["seeds"], run_names()
    modes.add_parser("train").add_argument("--name", choices=names, required=True)
    d = modes.add_parser("dev")
    d.add_argument("--name", choices=names, required=True)
    d.add_argument("--epoch", type=int, choices=(1, 2), required=True)
    modes.add_parser("final").add_argument("--name", choices=["base", *names], required=True)
    modes.add_parser("report").add_argument("--seed", type=int, choices=seeds, required=True)
    args = parser.parse_args()
    if args.stage == "build":
        build(args.round35)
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
