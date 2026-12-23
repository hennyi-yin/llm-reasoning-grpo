"""How surprising is each training solution to the base model, token by token?

The regularity being checked: almost every token of a solution the base model wrote
itself is unsurprising to that model, while human solutions contain many surprising
tokens. Surprise is the base model's negative log-probability of the token in
context. The 2.5-nat threshold is the one used by arXiv 2501.14315, not tuned here.
Reads saved solutions only and trains nothing.
"""
from __future__ import annotations

import argparse
import json
import re

from .common import ROOT, load_config, sha256_file, write_json
from .prompts import build_messages

THRESHOLD = 2.5
WORK = ROOT / "results/followup/work/token_surprise"
REPORT = ROOT / "results/token_surprise"


def encode(tokenizer, question: str, reply: str) -> tuple[list[int], int]:
    """Token ids exactly as in SFT, and where the trained reply starts."""
    prompt = build_messages(question)
    prefix = tokenizer.apply_chat_template(prompt, tokenize=True, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(prompt + [{"role": "assistant", "content": reply}], tokenize=True)
    if hasattr(prefix, "keys"):
        prefix, full = prefix["input_ids"], full["input_ids"]
    if list(full[:len(prefix)]) != list(prefix):
        raise ValueError("Reply did not keep the prompt tokens")
    return list(full), len(prefix)


def surprises(model, encoded: list[tuple[list[int], int]], max_tokens: int) -> list[list[float]]:
    """Negative log-probability of each reply token; batches hold similar lengths."""
    import torch
    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i][0]))
    result, start = [None] * len(encoded), 0
    while start < len(order):
        end = start + 1
        while end < len(order) and len(encoded[order[end]][0]) * (end + 1 - start) <= max_tokens:
            end += 1
        batch = order[start:end]
        width = max(len(encoded[i][0]) for i in batch)
        ids = torch.zeros((len(batch), width), dtype=torch.long)
        mask = torch.zeros_like(ids)
        for row, i in enumerate(batch):  # right padding: positions stay as in training
            tokens = encoded[i][0]
            ids[row, :len(tokens)] = torch.tensor(tokens)
            mask[row, :len(tokens)] = 1
        ids, mask = ids.to(model.device), mask.to(model.device)
        with torch.inference_mode():
            logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits[:, :-1]
            for row, i in enumerate(batch):
                tokens, first = encoded[i]
                part = torch.log_softmax(logits[row, first - 1:len(tokens) - 1].float(), dim=-1)
                nll = -part.gather(1, ids[row, first:len(tokens)].unsqueeze(1)).squeeze(1)
                result[i] = [round(x, 4) for x in nll.tolist()]
        start = end
        print(f"scored {end}/{len(order)}", flush=True)
    return result


def kind(token: str) -> str:
    text = token.strip()
    if "\n" in token:
        return "line break"
    if re.fullmatch(r"\d", text):
        return "digit"
    if text and not re.search(r"\w", text):
        return "symbol"
    return "word"


def describe(values: list[list[float]]) -> dict:
    flat = [x for row in values for x in row]
    share = [sum(x > THRESHOLD for x in row) / len(row) for row in values]
    ordered = sorted(share)
    return {"solutions": len(values), "tokens": len(flat), "mean_surprise": sum(flat) / len(flat),
            "surprising_token_share": sum(x > THRESHOLD for x in flat) / len(flat),
            "surprising_tokens_per_solution": sum(x > THRESHOLD for x in flat) / len(values),
            "share_of_total_surprise_in_surprising_tokens": sum(x for x in flat if x > THRESHOLD) / sum(flat),
            "solution_share_quartiles": [ordered[int(q * (len(ordered) - 1))] for q in (.25, .5, .75)],
            "solutions_below_5_percent": sum(x < .05 for x in share) / len(share)}


def compare(left: dict, right: dict) -> dict:
    """Paired by question: how often is left's surprising share the larger one?"""
    ids = sorted(left.keys() & right.keys())
    share = lambda row: sum(x > THRESHOLD for x in row) / len(row)
    pairs = [(share(left[i]), share(right[i]), len(left[i]), len(right[i])) for i in ids]
    near = [p for p in pairs if abs(p[2] - p[3]) <= .1 * p[2]]
    rate = lambda rows: sum(a > b for a, b, *_ in rows) / len(rows) if rows else None
    return {"questions": len(pairs), "left_larger": rate(pairs),
            "similar_length_questions": len(near), "left_larger_at_similar_length": rate(near)}


def load_sources(round35, round36) -> dict:
    """Solutions by source: name -> {question id: (question, solution)}."""
    rows = load_config(round35 / "results/followup/work/recipe_sft/train.json")["rows"]
    arms = load_config(round36 / "results/followup/work/recipe_controls/train.json")
    return {"human": {x["id"]: (x["question"], x["human"]) for x in rows},
            "own": {x["id"]: (x["question"], x["self"]) for x in rows},
            "own_brief": {x[0]: (x[1], x[2]) for x in arms["F"]}}


def main():
    import torch
    from pathlib import Path
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from .training import memory_decision, pinned_local_model

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round35", type=Path, required=True)
    parser.add_argument("--round36", type=Path, required=True)
    parser.add_argument("--max-tokens", type=int, default=8192, help="padded tokens per batch")
    args = parser.parse_args()
    decision = memory_decision()
    path = pinned_local_model(decision["model_id"], decision["revision"])
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    sources, scored = load_sources(args.round35, args.round36), {}
    model = None
    for name, rows in sources.items():
        output = WORK / f"{name}.json"
        ids = list(rows)
        if output.exists():
            scored[name] = load_config(output)
        else:
            if model is None:
                model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda",
                                                             attn_implementation="sdpa").eval()
            encoded = [encode(tokenizer, *rows[i]) for i in ids]
            values = surprises(model, encoded, args.max_tokens)
            scored[name] = {i: {"tokens": e[0][e[1]:], "surprise": v}
                            for i, e, v in zip(ids, encoded, values, strict=True)}
            write_json(output, scored[name])
    values = {n: {i: x["surprise"] for i, x in rows.items()} for n, rows in scored.items()}
    kinds = {}
    for name, rows in scored.items():
        table = {}
        for x in rows.values():
            for token, value in zip(tokenizer.batch_decode([[t] for t in x["tokens"]]), x["surprise"], strict=True):
                cell = table.setdefault(kind(token), [0, 0])
                cell[0] += 1
                cell[1] += value > THRESHOLD
        kinds[name] = {k: {"tokens": n, "surprising_share": s / n} for k, (n, s) in table.items()}
    result = {"threshold_nats": THRESHOLD, "model": decision["model_id"], "revision": decision["revision"],
              "sources": {n: describe(list(rows.values())) for n, rows in values.items()},
              "human_vs_own": compare(values["human"], values["own"]),
              "human_vs_own_brief": compare(values["human"], values["own_brief"]),
              "own_brief_vs_own": compare(values["own_brief"], values["own"]),
              "by_token_kind": kinds, "scored_sha256": {n: sha256_file(WORK / f"{n}.json") for n in sources}}
    write_json(REPORT / "summary.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
