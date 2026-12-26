"""Check one simple regularity on every round 35 dev answer: a correct solution
uses every number in the question.

Prediction recorded before any arm was scored: arms that recover accuracy also
mention every question number more often than arm A. Recovery without that change
rejects dropped numbers as the explanation. Descriptive; reads saved answers only.
"""
import json
import re

from src.common import load_config, write_json
from src.math_sft import paired
from src.recipe_sft import CFG, REPORT, WORK, names

NUMBER = re.compile(r"\d[\d,]*\.?\d*")


def numbers(text: str) -> set[str]:
    return {x.replace(",", "").rstrip(".") for x in NUMBER.findall(text)}


def used(question: str, text: str) -> tuple[float, float]:
    """Share of question numbers found anywhere, and only on lines with an equation."""
    wanted = numbers(question)
    if not wanted:
        return 1.0, 1.0
    equations = "\n".join(line for line in text.splitlines() if "=" in line)
    return tuple(len(wanted & numbers(part)) / len(wanted) for part in (text, equations))


def summarize(rows: list[dict]) -> dict:
    full = [r["correct"] for r in rows if r["any"] == 1]
    partial = [r["correct"] for r in rows if r["any"] < 1]
    rate = lambda x: sum(x) / len(x) if x else None
    return {"all_numbers_used": len(full), "all_used_in_equations": sum(r["equation"] == 1 for r in rows),
            "accuracy_all_used": rate(full), "accuracy_some_missing": rate(partial)}


def decompose(left: list[dict], right: list[dict]) -> dict:
    """Split right's net gain over left by which answer mentions more question numbers."""
    groups = {"right_uses_more": lambda a, b: b > a, "left_uses_more": lambda a, b: a > b,
              "same": lambda a, b: a == b}
    return {key: {"questions": len(pairs), "net_gain": sum(b["correct"] - a["correct"] for a, b in pairs)}
            for key, test in groups.items()
            for pairs in [[(a, b) for a, b in zip(left, right, strict=True) if test(a["any"], b["any"])]]}


def main():
    inference, trained = names(load_config(CFG))
    comparison = load_config(REPORT / "comparison.json")
    manual = REPORT / "manual_answers.json"
    overrides = load_config(manual) if manual.exists() else {}
    from src.extract import numeric_equal
    runs = {}
    for name in inference + trained:
        questions = {}
        for path in (WORK / "dev" / f"{name}_raw" / "raw").glob("*.json"):
            problem = json.loads(path.read_text(encoding="utf-8"))["problem"]
            questions[problem["id"]] = problem["question"]
        runs[name] = []
        for r in load_config(WORK / "dev" / f"{name}.json")["rows"]:
            anywhere, equation = used(questions[r["id"]], r["text"])
            answer = overrides.get(r["text_sha256"], r["candidate"])
            runs[name].append({"any": anywhere, "equation": equation,
                               "correct": int(numeric_equal(answer, r["gold"]))})
    a = runs[comparison["selected"]["A"]]
    result = {"n": 500, "runs": {name: summarize(rows) for name, rows in runs.items()}, "versus_A": {}}
    for label, name in {"base": "base", **comparison["selected"]}.items():
        if label != "A":
            result["versus_A"][label] = {
                "all_numbers_used": paired([r["any"] == 1 for r in a], [r["any"] == 1 for r in runs[name]]),
                "gain_by_number_use": decompose(a, runs[name])}
    write_json(REPORT / "number_use.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
