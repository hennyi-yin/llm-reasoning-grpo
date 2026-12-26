"""Round 35: solution source x learning rate for the GSM8K SFT stage.

Four adapters are trained on the same questions and compared on the fixed dev
split. Test data is never read here. Dev answers use the frozen evaluator; a
second score also accepts clear unboxed final answers.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
import shutil

from .common import ROOT, load_config, sha256_file, write_json
from .extract import BOXED, last_boxed, numeric_equal
from .followup_answers import final_candidate
from .prompts import build_messages

CFG = ROOT / "configs/recipe_sft.yaml"
WORK = ROOT / "results/followup/work/recipe_sft"
REPORT = ROOT / "results/recipe_sft"
RELEASED = ROOT / "checkpoints/sft/checkpoint-436"
CLOSING = "The final answer is \\boxed{{{}}}."
ANSWER_LINE = re.compile(r"(?i)^\W*(?:the\s+)?(?:final\s+)?answer\s*(?:is)?\W*([\d.,]*\d)\W*$")


LAST_LINE_NUMBER = re.compile(r"(?<![\w.])[-−]?\d[\d,]*(?:\.\d+)?")


def clear_candidate(text: str, finished: bool) -> tuple[str | None, str]:
    """Shared final-answer rule plus the last-line fallback used in rounds 22 and 28.

    The fallback applies only to a completed, unresolved answer without any box whose
    last line has no equals sign and exactly one number. It never sees the reference.
    """
    candidate, source = final_candidate(text, numeric=True)
    if source != "review" or not finished or BOXED in text:
        return candidate, source
    last = next((line for line in reversed(text.splitlines()) if re.search(r"\w", line)), "")
    numbers = LAST_LINE_NUMBER.findall(last)
    if "=" in last or len(numbers) != 1:
        return None, "review"
    return numbers[0].rstrip(","), "last_line"


def unbox(text: str) -> str | None:
    """Replace each complete box by its content; None if any box never closes."""
    while (start := text.rfind(BOXED)) >= 0:
        content = last_boxed(text)
        if content is None:
            return None
        text = text[:start] + content + text[start + len(BOXED) + len(content) + 1:]
    return text


def self_target(text: str, gold: str) -> str | None:
    """Keep a correct sampled solution verbatim, but close it like the human targets."""
    candidate, _ = clear_candidate(text, True)
    if not numeric_equal(candidate, gold):
        return None
    body = unbox(text)
    if body is None:
        return None
    lines = body.rstrip().splitlines()
    match = ANSWER_LINE.match(lines[-1])
    if match and numeric_equal(match[1], gold):
        lines.pop()
    body = "\n".join(lines).strip()
    return f"{body}\n{CLOSING.format(gold.strip())}" if body else None


def shard_paths(total: int, size: int) -> list:
    return [(start, WORK / "samples" / f"{start:05}.json") for start in range(0, total, size)]


def sample():
    from vllm import LLM, SamplingParams
    from .data import load_items
    from .training import memory_decision, pinned_local_model

    config = load_config(CFG)
    c = config["sampling"]
    items = load_items("gsm8k", "train")
    decision = memory_decision()
    pending = [(s, p) for s, p in shard_paths(len(items), c["shard"]) if not p.exists()]
    if pending:
        llm = LLM(model=pinned_local_model(decision["model_id"], decision["revision"]),
                  dtype="bfloat16", seed=config["seed"], max_model_len=1536,
                  max_num_seqs=c["max_num_seqs"], gpu_memory_utilization=c["gpu_memory_utilization"])
        for start, path in pending:
            batch = items[start:start + c["shard"]]
            # Every question owns a disjoint range of child seeds.
            params = [SamplingParams(n=c["n"], temperature=c["temperature"], top_p=1.0, top_k=-1,
                                     max_tokens=c["max_tokens"], seed=350_000 + (start + i) * c["n"])
                      for i in range(len(batch))]
            outputs = llm.chat([build_messages(x["question"]) for x in batch], params)
            if len(outputs) != len(batch) or any(len(o.outputs) != c["n"] for o in outputs):
                raise RuntimeError("Incomplete self-generation shard")
            write_json(path, {"sampling": c, "rows": [
                {"id": x["id"], "samples": [{"text": s.text, "finish_reason": s.finish_reason}
                                            for s in o.outputs]}
                for x, o in zip(batch, outputs, strict=True)]})
            print(f"sampled {start + len(batch)}/{len(items)}", flush=True)
    write_json(WORK / "samples.json", {"questions": len(items), "sha256": {
        p.name: sha256_file(p) for _, p in shard_paths(len(items), c["shard"])}})


def choose(items: list[dict], samples: dict, human: dict, length, config: dict) -> tuple[list, dict]:
    """One random usable solution per question; the same questions serve every arm."""
    c, rng = config["data"], random.Random(config["seed"])
    rows, dropped, correct = [], {"no_usable_solution": 0, "human_too_long": 0}, 0
    for item in items:
        usable = []
        for s in samples[item["id"]]:
            target = self_target(s["text"], item["gold"]) if s["finish_reason"] == "stop" else None
            if target is None:
                continue
            correct += 1
            total, reply = length(item["question"], target)
            if total <= c["max_sequence_tokens"] and reply >= c["min_self_tokens"]:
                usable.append((target, reply))
        total, reply = length(item["question"], human[item["id"]])
        if not usable:
            dropped["no_usable_solution"] += 1
        elif total > c["max_sequence_tokens"]:
            dropped["human_too_long"] += 1
        else:
            target, self_tokens = rng.choice(usable)
            rows.append({"id": item["id"], "question": item["question"], "gold": item["gold"],
                         "human": human[item["id"]], "human_tokens": reply,
                         "self": target, "self_tokens": self_tokens})
    return rows, {"questions": len(items), "kept": len(rows), "dropped": dropped,
                  "correct_complete_samples": correct,
                  "target_tokens": {k: sum(r[f"{k}_tokens"] for r in rows) for k in ("human", "self")}}


def build():
    from transformers import AutoTokenizer
    from .data import load_items
    from .math_sft import chat_lengths
    from .train_sft import to_sft
    from .training import memory_decision, pinned_local_model

    config = load_config(CFG)
    items = load_items("gsm8k", "train")
    index = load_config(WORK / "samples.json")
    samples = {}
    for _, path in shard_paths(len(items), config["sampling"]["shard"]):
        shard = load_config(path)
        if sha256_file(path) != index["sha256"][path.name] or shard["sampling"] != config["sampling"]:
            raise ValueError(f"Self-generation shard changed: {path.name}")
        samples.update({r["id"]: r["samples"] for r in shard["rows"]})
    decision = memory_decision()
    tokenizer = AutoTokenizer.from_pretrained(
        pinned_local_model(decision["model_id"], decision["revision"]), local_files_only=True)
    human = {x["id"]: to_sft(x)["completion"][0]["content"] for x in items}
    rows, stats = choose(items, samples, human, lambda q, r: chat_lengths(tokenizer, q, r), config)
    write_json(WORK / "train.json", {"rows": rows})
    audit = random.Random(config["seed"] + 1).sample(rows, min(config["data"]["audit_size"], len(rows)))
    write_json(REPORT / "audit_sample.json", {"instructions":
               "Mark solutions whose reasoning is wrong although the final answer is right.",
               "rows": [{k: r[k] for k in ("id", "question", "gold", "self")} for r in audit]})
    write_json(REPORT / "data.json", {"config": config, **stats, "ids": [r["id"] for r in rows],
                                      "train_sha256": sha256_file(WORK / "train.json")})
    print(json.dumps(stats, indent=2), flush=True)


def expected_steps(n: int, trainer: dict) -> int:
    batch = trainer["per_device_train_batch_size"] * trainer["gradient_accumulation_steps"]
    return math.ceil(n / batch) * trainer["num_train_epochs"]


def train(arm: str):
    config, data = load_config(CFG), load_config(REPORT / "data.json")
    if data["config"] != config or data["train_sha256"] != sha256_file(WORK / "train.json"):
        raise ValueError("Training data or config changed since build")
    spec = config["arms"][arm]
    rows = load_config(WORK / "train.json")["rows"]
    fit(arm, [(r["question"], r[spec["target"]]) for r in rows], spec["learning_rate"], config["seed"], WORK,
        {**spec, "train_sha256": data["train_sha256"],
         "target_tokens_per_epoch": sum(r[f"{spec['target']}_tokens"] for r in rows)})


def fit(arm: str, pairs: list, learning_rate: float, seed: int, work, details: dict):
    """The original SFT recipe, resumable after an interruption.

    Each item is a (question, reply) pair, or a dict of token ids and labels for arms
    that choose which reply tokens carry loss.
    """
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import set_seed
    from trl import SFTConfig, SFTTrainer
    from .training import (logging_callbacks, memory_decision, package_versions,
                           prepare_trainer_kwargs, validate_lora)

    decision = memory_decision()
    template = load_config("configs/sft.yaml")
    validate_lora(template["lora"])
    template["output_dir"] = str(work / "adapters" / arm)
    template["trainer"].update(learning_rate=learning_rate, seed=seed, data_seed=seed)
    template["replication_seed"] = seed
    kwargs = prepare_trainer_kwargs(template, decision["revision"])
    receipt = {"arm": arm, "questions": len(pairs), **details,
               "model": decision["model_id"], "revision": decision["revision"],
               "versions": package_versions(), "trainer": template["trainer"]}
    plan = work / f"train_{arm}_plan.json"
    if plan.exists() and load_config(plan) != receipt:
        raise ValueError("Arm inputs changed since it first started")
    write_json(plan, receipt)
    set_seed(seed)
    dataset = Dataset.from_list(pairs if isinstance(pairs[0], dict) else [
        {"prompt": build_messages(question),
         "completion": [{"role": "assistant", "content": reply}]} for question, reply in pairs])
    callback = logging_callbacks(str(work / "logs" / arm))
    trainer = SFTTrainer(model=decision["model_id"], args=SFTConfig(**kwargs), train_dataset=dataset,
                         peft_config=LoraConfig(**template["lora"]), callbacks=[callback])
    labels = next(iter(trainer.get_train_dataloader()))["labels"]
    if not (labels == -100).any() or not (labels != -100).any():
        raise RuntimeError("Prompt/completion masking is missing")
    resume = last_complete(checkpoints(arm, work))
    trainer.train(resume_from_checkpoint=str(resume) if resume else None)
    steps = expected_steps(len(pairs), template["trainer"])
    if trainer.state.global_step != steps or len(checkpoints(arm, work)) != 2:
        raise RuntimeError("Unexpected optimizer steps or saved epochs")
    write_json(work / f"train_{arm}.json", {**receipt, "steps": steps, "adapter_sha256": {
        p.name: sha256_file(p / "adapter_model.safetensors") for p in checkpoints(arm, work)}})


def last_complete(paths: list):
    needed = ("trainer_state.json", "optimizer.pt", "scheduler.pt", "rng_state.pth", "adapter_model.safetensors")
    return next((p for p in reversed(paths) if all((p / f).is_file() for f in needed)), None)


def checkpoints(arm: str, work=None) -> list:
    return sorted(((work or WORK) / "adapters" / arm).glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))


def scaled_adapter(source, target, scale: float):
    """Multiply a LoRA update by editing lora_alpha; the weights are copied unchanged."""
    target.mkdir(parents=True, exist_ok=True)
    adapter = load_config(source / "adapter_config.json")
    if adapter.get("alpha_pattern") or adapter.get("use_rslora"):
        raise ValueError("Scaling lora_alpha is only valid for a plain LoRA adapter")
    adapter["lora_alpha"] = adapter["lora_alpha"] * scale
    if adapter["lora_alpha"] == int(adapter["lora_alpha"]):
        adapter["lora_alpha"] = int(adapter["lora_alpha"])
    write_json(target / "adapter_config.json", adapter)
    shutil.copyfile(source / "adapter_model.safetensors", target / "adapter_model.safetensors")
    return target


def adapter_for(name: str):
    if name == "base":
        return None
    if name.startswith("scale-"):
        recorded = load_config("results/selected_sft.json")["artifact_sha256"]
        if any(sha256_file(RELEASED / f) != digest for f, digest in recorded.items()):
            raise ValueError("Released SFT adapter differs from the recorded selection")
        return scaled_adapter(RELEASED, WORK / "adapters" / name, float(name.removeprefix("scale-")))
    arm, epoch = name.split("-")
    path = checkpoints(arm)[int(epoch) - 1]
    if sha256_file(path / "adapter_model.safetensors") != load_config(
            WORK / f"train_{arm}.json")["adapter_sha256"][path.name]:
        raise ValueError("Trained adapter changed")
    return path


def evaluate(name: str):
    score_dev(name, adapter_for(name), WORK)


def score_dev(name: str, adapter, work):
    from .evaluate import run_dev
    from .training import memory_decision

    decision = memory_decision()
    output, raw = work / "dev" / f"{name}.csv", work / "dev" / f"{name}_raw"
    if raw.exists() and not output.exists():
        # Dev may be repeated. Keep an interrupted attempt aside, never mix it in.
        n = len(list(raw.parent.glob(f"{name}_interrupted*")))
        raw.rename(raw.parent / f"{name}_interrupted{n}")
    rows = run_dev(decision["model_id"], revision=decision["revision"],
                   adapter_path=str(adapter) if adapter else None, output_path=str(output))
    results = []
    for row in rows:
        generation = json.loads((ROOT / row["raw_output_path"]).read_text(encoding="utf-8"))
        text = generation["generation"]["text"]
        candidate, source = clear_candidate(text, not row["truncated"])
        results.append({"id": row["id"], "gold": generation["problem"]["gold"],
                        "strict": bool(row["correct"]), "candidate": candidate, "source": source,
                        "truncated": bool(row["truncated"]), "n_tokens": row["n_tokens"],
                        "text_sha256": hashlib.sha256(text.encode()).hexdigest(), "text": text})
    write_json(work / "dev" / f"{name}.json", {"name": name, "rows": results})


def names(config: dict) -> tuple[list[str], list[str]]:
    return (["base"] + [f"scale-{s:.2f}" for s in config["adapter_scales"]],
            [f"{arm}-{epoch}" for arm in config["arms"] for epoch in (1, 2)])


def decide(counts: dict, selected: dict, gate: dict) -> dict:
    """Apply the preset gate relative to arm A."""
    base, a = counts["base"], counts[selected["A"]]
    loss = base["clear"] - a["clear"]
    # Harder variant: suppose every unresolved base answer was in fact correct.
    hard = loss + base["unresolved"]
    arms = {}
    for arm, name in selected.items():
        if arm == "A":
            continue
        gain = counts[name]["clear"] - a["clear"]
        arms[arm] = {"recovered_fraction": gain / loss if loss > 0 else None,
                     "recovered_fraction_if_unresolved_base_correct": gain / hard if hard > 0 else None,
                     "beats_A_strict": counts[name]["strict"] > a["strict"]}
        arms[arm]["passes"] = bool(loss > 0 and gain / loss >= gate["min_recovered_fraction"]
                                   and arms[arm]["beats_A_strict"])
    ranked = sorted((x for x in arms if arms[x]["passes"]),
                    key=lambda x: (-counts[selected[x]]["clear"], -counts[selected[x]]["strict"], x))
    return {"base_minus_A_clear": loss, "loss_reproduced": loss > 0, "arms": arms,
            "advance_to_grpo": ranked[:gate["max_advancing"]]}


def report():
    from .math_sft import paired

    config = load_config(CFG)
    inference, trained = names(config)
    override_path = REPORT / "manual_answers.json"
    overrides = load_config(override_path) if override_path.exists() else {}
    runs, queue, used = {}, {}, set()
    for name in inference + trained:
        rows = load_config(WORK / "dev" / f"{name}.json")["rows"]
        for r in rows:
            key = r["text_sha256"]
            if key in overrides:
                used.add(key)
                r["candidate"] = overrides[key]
                r["source"] = "manual" if overrides[key] is not None else "manual_none"
            elif r["source"] == "review":
                queue[key] = r["text"]
            r["clear"] = numeric_equal(r["candidate"], r["gold"])
        runs[name] = rows
    if used != set(overrides):
        raise ValueError("Stale manual answers")
    ids = [r["id"] for r in runs["base"]]
    if len(ids) != 500 or any([r["id"] for r in rows] != ids for rows in runs.values()):
        raise ValueError("Dev rows are not paired")
    counts = {name: {**{k: sum(r[k] for r in rows) for k in ("strict", "clear", "truncated")},
                     "unresolved": sum(r["source"] == "review" for r in rows),
                     "mean_tokens": sum(r["n_tokens"] for r in rows) / 500} for name, rows in runs.items()}
    # Same checkpoint rule as the original SFT: most strict-correct, then earliest.
    selected = {arm: max((f"{arm}-1", f"{arm}-2"), key=lambda n: (counts[n]["strict"], -int(n[-1])))
                for arm in config["arms"]}
    def compare(left, right):
        return {k: paired([r[k] for r in runs[left]], [r[k] for r in runs[right]]) for k in ("strict", "clear")}
    result = {"n": 500, "split": "dev", "test_used": False, "counts": counts, "selected": selected,
              "versus_A": {arm: compare(selected["A"], n) for arm, n in selected.items() if arm != "A"},
              "versus_base": {arm: compare("base", n) for arm, n in selected.items()},
              "gate": decide(counts, selected, config["gate"]),
              "pending_manual_reviews": len(queue)}
    write_json(WORK / "review_queue.json", dict(sorted(queue.items())))
    write_json(REPORT / "comparison.json", result)
    write_json(REPORT / "training.json", {a: load_config(WORK / f"train_{a}.json") for a in config["arms"]})
    with (REPORT / "dev_per_problem.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["run", "id", "strict", "clear", "source", "truncated", "n_tokens", "text_sha256"])
        for name, rows in runs.items():
            writer.writerows([name, r["id"], int(r["strict"]), int(r["clear"]), r["source"],
                              int(r["truncated"]), r["n_tokens"], r["text_sha256"]] for r in rows)
    print(json.dumps({"counts": counts, "selected": selected, "gate": result["gate"],
                      "pending_manual_reviews": len(queue)}, indent=2), flush=True)


def stages(mode: str) -> list:
    config, module = load_config(CFG), "src.recipe_sft"
    inference, _ = names(config)
    jobs = [(f"dev_{n}", module, ["eval", "--name", n], WORK / "dev" / f"{n}.json", True) for n in inference]
    jobs += [("sample", module, ["sample"], WORK / "samples.json", True),
             ("build", module, ["build"], REPORT / "data.json", False)]
    if mode == "all":
        for arm in config["arms"]:
            jobs.append((f"train_{arm}", module, ["train", "--arm", arm], WORK / f"train_{arm}.json", True))
            jobs += [(f"dev_{arm}-{e}", module, ["eval", "--name", f"{arm}-{e}"],
                      WORK / "dev" / f"{arm}-{e}.json", True) for e in (1, 2)]
        jobs.append(("report", module, ["report"], REPORT / "comparison.json", False))
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("sample", "build", "train", "eval", "report"))
    parser.add_argument("--arm", choices=("A", "B", "C", "D"))
    parser.add_argument("--name")
    args = parser.parse_args()
    if args.stage == "train":
        train(args.arm or parser.error("train needs --arm"))
    elif args.stage == "eval":
        evaluate(args.name or parser.error("eval needs --name"))
    else:
        {"sample": sample, "build": build, "report": report}[args.stage]()


if __name__ == "__main__":
    main()
