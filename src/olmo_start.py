"""How often is the untrained OLMo-2-1B right in the answer format of arXiv 2611.26756?

That paper gives 21.99% for the untrained model and 22.0% for GRPO alone. If the true start is
near zero, GRPO alone may have lacked anything to learn from; if it is 22%, it did not.
Rule, set before the measurement: under 2% keeps that explanation plausible, 5% or more counts
against it, anything between is unclear. Inference only.

It uses our 500 dev questions. The paper scored the GSM8K test set, which this project opens only
for its final models. Dev comes from the training file, so if a model has seen that file, its start
here would be too high, not too low.
"""
from __future__ import annotations

import argparse
import json
import re
from math import comb

from . import recipe_olmo as r40
from .common import ROOT, load_config, sha256_file, write_json
from .extract import numeric_equal

WORK = ROOT / "results/followup/work/olmo_start"
REPORT = ROOT / "results/olmo_start"
SAMPLES, SHARD, KS = 32, 200, (1, 2, 4, 8, 16, 32)
PAPER_GRPO_ONLY = (22.0, 35.0, 49.9, 63.4, 73.5, 80.1)
STOP = "<question>"  # the model going on to the next example
MARK = re.compile(r"####[ \t]*([^\n]*)")


def prompt(question: str) -> str:
    return f"<question>\n{question}\n</question>\n<think>\n"


def example(row: dict) -> str:
    """An original GSM8K solution in the paper's format, which keeps the calculator marks."""
    steps = row["answer"].rsplit("####", 1)[0].strip()
    return f"{prompt(row['question'])}{steps}\n</think>\n#### {row['gold']}\n\n"


def answers(text: str) -> dict:
    found = MARK.findall(text)
    return {"last": found[-1].strip() if found else None, "first": found[0].strip() if found else None}


def pass_at(right: int, total: int, k: int) -> float:
    """Chance that k of the samples, drawn without replacement, include a right one."""
    return 1 - comb(total - right, k) / comb(total, k)


def summarize(rows: list[dict]) -> dict:
    result = {"questions": len(rows), "samples": SAMPLES,
              "has_marker": sum(s["last"] is not None for x in rows for s in x["samples"]) / len(rows) / SAMPLES,
              "hit_limit": sum(s["finish_reason"] == "length" for x in rows for s in x["samples"]) / len(rows) / SAMPLES}
    for which in ("last", "first"):
        right = [sum(numeric_equal(s[which], x["gold"]) for s in x["samples"]) for x in rows]
        result[which] = {f"pass@{k}": 100 * sum(pass_at(c, SAMPLES, k) for c in right) / len(rows) for k in KS}
        result[which]["mixed_groups_of_8"] = sum(
            1 - (comb(c, 8) + comb(SAMPLES - c, 8)) / comb(SAMPLES, 8) for c in right) / len(rows)
    return result


def main():
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from .data import load_items

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=int, help="only the first N questions, for a trial")
    args = parser.parse_args()
    items = load_items("gsm8k", "dev")[:args.questions]
    chosen = {x["id"]: x for x in load_items("gsm8k", "train")}
    shown = "".join(example(chosen[x["id"]]) for x in load_config(r40.WORK / "prepared.json")["examples"])
    model = str(ROOT / r40.STARTS["Z"])
    tokenizer = AutoTokenizer.from_pretrained(model)
    llm = LLM(model=model, dtype="bfloat16", seed=0, max_model_len=2048, gpu_memory_utilization=0.65)
    result = {"model": load_config(r40.CFG)["start"], "paper_grpo_only": dict(zip(map(str, KS), PAPER_GRPO_ONLY)),
              "examples": shown, "dev_questions": len(items)}
    for name, start in (("no_examples", ""), ("three_examples", shown)):
        rows = []
        for first in range(0, len(items), SHARD):
            path, batch = WORK / f"{name}-{first:04}-{len(items)}.json", items[first:first + SHARD]
            if not path.exists():
                params = [SamplingParams(n=SAMPLES, temperature=1.0, max_tokens=512, stop=[STOP],
                                         seed=500_000 + (first + i) * SAMPLES) for i in range(len(batch))]
                ids = [{"prompt_token_ids": tokenizer.encode(start + prompt(x["question"]), add_special_tokens=False)}
                       for x in batch]
                outputs = llm.generate(ids, params)
                write_json(path, {"rows": [{"id": x["id"], "gold": x["gold"], "samples": [
                    {"text": s.text, "finish_reason": s.finish_reason, **answers(s.text)} for s in o.outputs]}
                    for x, o in zip(batch, outputs, strict=True)]})
            rows += load_config(path)["rows"]
        result[name] = {**summarize(rows), "sha256": {p.name: sha256_file(p) for p in sorted(
            WORK.glob(f"{name}-*-{len(items)}.json"))}}
    start = result["no_examples"]["last"]["pass@1"]
    result["reading"] = ("lack of signal stays plausible" if start < 2 else
                         "lack of signal is unlikely" if start >= 5 else "unclear")
    write_json(REPORT / ("trial.json" if args.questions else "summary.json"), result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
