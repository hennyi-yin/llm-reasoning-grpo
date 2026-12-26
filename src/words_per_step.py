"""How many words does a model write per calculation, and how often is one false?

Reads saved dev answers only. `equations` comes from the project's height check, whose
predictions were written before these answers were looked at. Usage:
python -m src.words_per_step NAME=dev/file.json ...
"""
from __future__ import annotations

import json
import re
import sys
import warnings
from statistics import median

from .common import load_config


def evaluate(s):
    s = re.sub(r"\\text\{[^{}]*\}|\\,|\\!|\\ ", " ", s)
    s = re.sub(r"\\d?frac\{([^{}]*)\}\{([^{}]*)\}", r"((\1)/(\2))", s)
    s = re.sub(r"\\times|\\cdot|×|(?<=[\d) ])x(?=[\d( ])", "*", s)
    s = re.sub(r"\\div|÷", "/", s).replace("−", "-")
    s = re.sub(r"(?<=\d),(?=\d{3})", "", s)
    s = re.sub(r"(\d(?:[\d.]*))\s*\\?%", r"(\1/100)", s)
    s = re.sub(r"\\[()\[\]]|[$*]{2}|\\?\$|\\left|\\right|[{}]", " ", s)
    s = re.sub(r"[A-Za-z\\][A-Za-z\\/' ]*", " ", s).strip(" .,:;\n-*")
    if not re.search(r"\d", s) or not re.fullmatch(r"[\d.+\-*/() ]+", s) or re.search(r"[\d.)]\s+[\d(]", s) or len(s) > 120:
        return None
    try:
        return float(eval(s, {"__builtins__": {}}))
    except Exception:
        return None


def equations(text):
    """(line, has an operation, true?, value) for each adjacent pair of readable sides."""
    out = []
    for line in text.split("\n"):
        line = re.sub(r"\\boxed\{([^{}]*)\}", r"\1", line)
        sides = re.split(r"=|≈|\\approx", line)
        if len(sides) < 2:
            continue
        # keep only the arithmetic tail / head next to the equals sign
        got = []
        for i, s in enumerate(sides):
            if i == 0:
                s = re.split(r"[:]|\\\(|\\\[|(?<=[a-z])\s(?=[\d$(\\])", s)[-1]
            if i == len(sides) - 1:
                s = re.split(r"\\\)|\\\]|(?<=\d)\s+(?=[A-Za-z])|\. |, ", s)[0]
            got.append((evaluate(s), bool(re.search(r"\d.*(?:[+*/×÷]|\\times|\\div|\\frac|\s-\s|\dx\d|\d-\d).*\d|\\frac", s))))
        for (a, opa), (b, _) in zip(got, got[1:]):
            if a is not None and b is not None and opa:
                out.append((abs(a - b) <= max(.011 * abs(a), .06), b))
    return out


def words(text: str) -> int:
    """Words of two or more letters outside inline and display math."""
    plain = re.sub(r"\\\(.*?\\\)|\\\[.*?\\\]", " ", text, flags=re.S)
    return len(re.findall(r"[A-Za-z]{2,}", plain))


def describe(texts: list[str], tokens: list[int]) -> dict:
    found = [ok for t in texts for ok, _ in equations(t)]
    signs = sum(t.count("=") for t in texts)
    return {"answers": len(texts), "words_per_equals_sign": sum(map(words, texts)) / signs,
            "equals_signs_per_answer": signs / len(texts), "median_tokens": median(tokens),
            "readable_equations": len(found), "false_equation_share": found.count(False) / len(found)}


def main():
    warnings.filterwarnings("ignore")  # odd text read as arithmetic
    result = {}
    for item in sys.argv[1:]:
        name, path = item.split("=", 1)
        rows = load_config(path)["rows"]
        result[name] = describe([x["text"] for x in rows], [x["n_tokens"] for x in rows])
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
