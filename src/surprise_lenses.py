"""Three explanations for the harm from human solutions, checked on saved data only.

Definitions and predictions are in docs/surprise-lenses.md.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from .common import ROOT, load_config, write_json
from .token_surprise import THRESHOLD, WORK, load_sources

REPORT = ROOT / "results/surprise_lenses"
NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
WORDS = {w: str(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen twenty".split())} | {"dozen": "12", "twice": "2", "half": "2"}


def values(text: str) -> set[str]:
    return {x.replace(",", "") for x in NUMBER.findall(text)}


def question_numbers(text: str) -> set[str]:
    return values(text) | {WORDS[w] for w in re.findall(r"[a-z]+", text.lower()) if w in WORDS}


def sentences(pieces: list[str]) -> list[list[int]]:
    """Token positions per sentence, without the shared closing line that holds the box."""
    result, current = [], []
    for i, piece in enumerate(pieces):
        current.append(i)
        following = pieces[i + 1] if i + 1 < len(pieces) else "\n"
        if "\n" in piece or (re.search(r"[.!?]$", piece) and following[:1].isspace()):
            result.append(current)
            current = []
    if current:
        result.append(current)
    text = ["".join(pieces[i] for i in s) for s in result]
    return [s for s, t in zip(result, text, strict=True) if re.search(r"\w", t) and "\\boxed" not in t]


def jumps(question: str, sentence_texts: list[str]) -> list[bool]:
    """Does the sentence use a number that is neither known nor shown being calculated?"""
    known, result = question_numbers(question), []
    for text in sentence_texts:
        jump = False
        for match in NUMBER.finditer(text):
            value = match.group().replace(",", "")
            shown = re.search(r"=\s*[^\w\s]?\s*$", text[:match.start()])
            jump |= value not in known and not shown
            known.add(value)
        result.append(jump)
    return result


def mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs)


def statistics(pieces: list[str], surprise: list[float]) -> dict | None:
    parts = sentences(pieces)
    if not parts:
        return None
    kept = [i for s in parts for i in s]
    windows = [kept[i:i + 16] for i in range(0, len(kept), 16)]
    if len(windows) > 1 and len(windows[-1]) < 16:
        windows.pop()
    return {"tokens": len(surprise), "share": mean(surprise[i] > THRESHOLD for i in kept),
            "sentence_max": mean(max(surprise[i] for i in s) for s in parts),
            "window_max": mean(max(surprise[i] for i in w) for w in windows),
            "sentence_tokens": mean(len(s) for s in parts)}


def separation(left: dict, right: dict) -> dict:
    ids = [i for i in left if i in right and left[i] and right[i]]
    near = [i for i in ids if abs(left[i]["tokens"] - right[i]["tokens"]) <= .1 * left[i]["tokens"]]
    keys = ("share", "sentence_max", "window_max", "sentence_tokens")
    rate = lambda rows, k: mean(left[i][k] > right[i][k] for i in rows) if rows else None
    return {"questions": len(ids), "left_larger": {k: rate(ids, k) for k in keys},
            "similar_length_questions": len(near), "left_larger_at_similar_length": {k: rate(near, k) for k in keys}}


def skipped(rows: list[tuple[str, list[str], list[float]]]) -> dict:
    cells, first_two, common = {True: [0, 0, 0], False: [0, 0, 0]}, [0, 0], Counter()
    for question, pieces, surprise in rows:
        parts = sentences(pieces)
        flags = jumps(question, ["".join(pieces[i] for i in s) for s in parts])
        for part, flag in zip(parts, flags, strict=True):
            high = [i for i in part if surprise[i] > THRESHOLD]
            for k, n in enumerate((1, len(part), len(high))):
                cells[flag][k] += n
            first_two[0] += len(part[:2])
            first_two[1] += len(set(high) & set(part[:2]))
            common.update(pieces[i].strip() for i in high)
    total = cells[True][2] + cells[False][2]
    share = {k: c[2] / c[1] if c[1] else None for k, c in cells.items()}
    tokens = cells[True][1] + cells[False][1]
    return {"jump_sentences": cells[True][0], "other_sentences": cells[False][0],
            "surprising_share_with_jump": share[True], "surprising_share_without": share[False],
            "ratio": share[True] / share[False] if share[True] is not None and share[False] else None,
            "surprising_tokens_in_jump_sentences": cells[True][2] / total,
            "all_tokens_in_jump_sentences": cells[True][1] / tokens,
            "surprising_tokens_in_first_two": first_two[1] / total, "all_tokens_in_first_two": first_two[0] / tokens,
            "most_common": common.most_common(40)}


def slope(xs, ys) -> float:
    mx, my = mean(xs), mean(ys)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)


def log_odds_slope(xs, ys) -> float:
    """Slope of a one-variable logistic regression, by Newton's method."""
    from math import exp
    a = b = 0.
    for _ in range(25):
        g0 = g1 = h00 = h01 = h11 = 0.
        for x, (n, right) in xs_table(xs, ys).items():
            p = 1 / (1 + exp(-(a + b * x)))
            w = n * p * (1 - p)
            g0, g1 = g0 + right - n * p, g1 + x * (right - n * p)
            h00, h01, h11 = h00 + w, h01 + w * x, h11 + w * x * x
        d = h00 * h11 - h01 * h01
        a, b = a + (h11 * g0 - h01 * g1) / d, b + (h00 * g1 - h01 * g0) / d
    return b


def xs_table(xs, ys) -> dict:
    table = {}
    for x, y in zip(xs, ys):
        cell = table.setdefault(x, [0, 0])
        cell[0] += 1
        cell[1] += y
    return table


def interval(n: int, measure, draws: int = 2000, seed: int = 0) -> dict:
    rng = random.Random(seed)
    found = sorted(measure(rng.choices(range(n), k=n)) for _ in range(draws))
    return {"value": measure(range(n)), "ci95": [found[int(.025 * draws)], found[int(.975 * draws) - 1]]}


def building_up(steps: list[int], before: list[int], after: list[int]) -> dict:
    """The change from `before` to `after` by number of steps, paired by question."""
    n = len(steps)
    pick = lambda xs, rows: [xs[i] for i in rows]
    loss = [b - a for b, a in zip(before, after, strict=True)]
    table = {}
    for k in sorted({min(s, 7) for s in steps}):
        rows = [i for i in range(n) if min(steps[i], 7) == k]
        right = [i for i in rows if before[i]]
        table[f"{k}+" if k == 7 else str(k)] = {
            "questions": len(rows), "before": mean(pick(before, rows)), "after": mean(pick(after, rows)),
            "kept_when_before_right": mean(pick(after, right)) if right else None}
    return {"by_steps": table,
            "loss_slope_per_step": interval(n, lambda r: slope(pick(steps, r), pick(loss, r))),
            "log_odds_interaction": interval(n, lambda r: log_odds_slope(pick(steps, r), pick(after, r))
                                             - log_odds_slope(pick(steps, r), pick(before, r)))}


def step_count(answer: str) -> int:
    return answer.count("<<")


def test_scores(name: str) -> dict:
    from .extract import numeric_equal
    from .recipe_sft import clear_candidate
    rows = {}
    for path in (ROOT / f"results/final_eval/{name}--gsm8k/raw").glob("*.json"):
        d = json.loads(path.read_text(encoding="utf-8"))
        g, p = d["generation"], d["problem"]
        candidate = clear_candidate(g["text"], g["finish_reason"] != "length")[0]
        rows[p["id"]] = (step_count(p["answer"]), int(numeric_equal(candidate, p["gold"])))
    return rows


def on_test() -> dict:
    runs = {n: test_scores(n) for n in ("base", "sft", "ablation", "grpo")}
    ids = sorted(i for i, x in runs["base"].items() if x[0])
    steps = [runs["base"][i][0] for i in ids]
    right = {n: [rows[i][1] for i in ids] for n, rows in runs.items()}
    return {"questions": len(ids), "without_marked_steps": len(runs["base"]) - len(ids),
            "base_to_sft": building_up(steps, right["base"], right["sft"]),
            "direct_to_staged": building_up(steps, right["ablation"], right["grpo"])}


def on_dev(round35: Path) -> dict:
    from .data import load_items
    from .recipe_controls import read_dev
    selected = load_config(round35 / "results/recipe_sft/comparison.json")["selected"]
    folder = round35 / "results/followup/work/recipe_sft/dev"
    runs = {n: {x["id"]: int(x["clear"]) for x in read_dev(folder / f"{f}.json")}
            for n, f in (("base", "base"), ("A", selected["A"]), ("C", selected["C"]))}
    marked = {x["id"]: step_count(x["answer"]) for x in load_items("gsm8k", "dev")}
    ids = sorted(i for i in runs["base"] if marked[i])
    steps = [marked[i] for i in ids]
    right = {n: [rows[i] for i in ids] for n, rows in runs.items()}
    gap = [c - a for c, a in zip(right["C"], right["A"], strict=True)]
    return {"questions": len(ids), "base_to_A": building_up(steps, right["base"], right["A"]),
            "base_to_C": building_up(steps, right["base"], right["C"]),
            "A_slope_minus_C_slope": interval(len(ids), lambda r: slope([steps[i] for i in r], [gap[i] for i in r]))}


def on_tokens(round35: Path, round36: Path, scored: Path) -> dict:
    from transformers import AutoTokenizer
    from .training import memory_decision, pinned_local_model
    decision = memory_decision()
    tokenizer = AutoTokenizer.from_pretrained(pinned_local_model(decision["model_id"], decision["revision"]),
                                              local_files_only=True)
    sources = load_sources(round35, round36)
    table, rows = {}, {}
    for name in sources:
        saved = load_config(scored / f"{name}.json")
        flat = tokenizer.batch_decode([[t] for x in saved.values() for t in x["tokens"]])
        table[name], rows[name], start = {}, [], 0
        for i, x in saved.items():
            pieces = flat[start:start + len(x["tokens"])]
            start += len(pieces)
            table[name][i] = statistics(pieces, x["surprise"])
            rows[name].append((sources[name][i][0], pieces, x["surprise"]))
    return {"worst_token": {
                "means": {n: {k: mean(x[k] for x in t.values() if x) for k in
                              ("share", "sentence_max", "window_max", "sentence_tokens")} for n, t in table.items()},
                "human_vs_own": separation(table["human"], table["own"]),
                "human_vs_own_brief": separation(table["human"], table["own_brief"])},
            "skipped_steps": {n: skipped(r) for n, r in rows.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=("test", "dev", "tokens"))
    parser.add_argument("--round35", type=Path)
    parser.add_argument("--round36", type=Path)
    parser.add_argument("--scored", type=Path, default=WORK, help="folder with the per-token surprise files")
    args = parser.parse_args()
    result = {"test": on_test, "dev": lambda: on_dev(args.round35),
              "tokens": lambda: on_tokens(args.round35, args.round36, args.scored)}[args.part]()
    write_json(REPORT / f"{args.part}.json", result)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
