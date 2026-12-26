"""Round 36: length controls for round 35, then GRPO on its best SFT arm.

Arm E keeps round 35's own solutions but only as many answer tokens as arm A.
Arm F uses the model's own solutions written about as briefly as the human ones.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess

from . import recipe_sft as r35
from .common import ROOT, load_config, sha256_file, write_json
from .extract import last_boxed, numeric_equal
from .recipe_sft import clear_candidate, self_target

CFG = ROOT / "configs/recipe_controls.yaml"
GRPO = "configs/grpo_self_sft.yaml"
WORK = ROOT / "results/followup/work/recipe_controls"
REPORT = ROOT / "results/recipe_controls"
DIRECT = ROOT / "checkpoints/grpo_no_sft/checkpoint-400"
MERGED = "checkpoints/self_sft_merged"
ARMS = ("E", "F")


def round35_rows() -> list[dict]:
    path = r35.WORK / "train.json"
    if sha256_file(path) != load_config(r35.REPORT / "data.json")["train_sha256"]:
        raise ValueError("Round 35 training data changed")
    return load_config(path)["rows"]


def token_budget(rows: list[dict], budget: int, seed: int) -> list[dict]:
    """A random subset of questions whose own solutions total about the human token count."""
    order, chosen, total = random.Random(seed).sample(range(len(rows)), len(rows)), set(), 0
    for i in order:
        if total + rows[i]["self_tokens"] > budget:
            break
        chosen.add(i)
        total += rows[i]["self_tokens"]
    return [row for i, row in enumerate(rows) if i in chosen]


def closest_brief(rows: list[dict], samples: dict, length, config: dict) -> list[dict]:
    """The correct brief solution whose length is nearest the human one for that question."""
    c, result = config["data"], []
    for row in rows:
        usable = []
        for s in samples[row["id"]]:
            target = self_target(s["text"], row["gold"]) if s["finish_reason"] == "stop" else None
            if target is None:
                continue
            total, reply = length(row["question"], target)
            if total <= c["max_sequence_tokens"] and reply >= c["min_brief_tokens"]:
                usable.append((abs(reply - row["human_tokens"]), len(usable), target, reply))
        if usable:
            _, _, target, reply = min(usable)
            result.append({**row, "brief": target, "brief_tokens": reply})
    return result


def shards(total: int, size: int) -> list:
    return [(start, WORK / "samples" / f"{start:05}.json") for start in range(0, total, size)]


def sample():
    from vllm import LLM, SamplingParams
    from .training import memory_decision, pinned_local_model

    config, rows, decision = load_config(CFG), round35_rows(), memory_decision()
    c = config["sampling"]
    pending = [(s, p) for s, p in shards(len(rows), c["shard"]) if not p.exists()]
    if pending:
        llm = LLM(model=pinned_local_model(decision["model_id"], decision["revision"]),
                  dtype="bfloat16", seed=config["seed"], max_model_len=1536,
                  max_num_seqs=c["max_num_seqs"], gpu_memory_utilization=c["gpu_memory_utilization"])
        for start, path in pending:
            batch = rows[start:start + c["shard"]]
            params = [SamplingParams(n=c["n"], temperature=c["temperature"], top_p=1.0, top_k=-1,
                                     max_tokens=c["max_tokens"], seed=450_000 + (start + i) * c["n"])
                      for i in range(len(batch))]
            outputs = llm.chat([[{"role": "user", "content": f"{x['question']}\n\n{c['instruction']}"}]
                                for x in batch], params)
            if len(outputs) != len(batch) or any(len(o.outputs) != c["n"] for o in outputs):
                raise RuntimeError("Incomplete brief-solution shard")
            write_json(path, {"sampling": c, "rows": [
                {"id": x["id"], "samples": [{"text": s.text, "finish_reason": s.finish_reason}
                                            for s in o.outputs]}
                for x, o in zip(batch, outputs, strict=True)]})
            print(f"sampled {start + len(batch)}/{len(rows)}", flush=True)
    write_json(WORK / "samples.json", {"sha256": {
        p.name: sha256_file(p) for _, p in shards(len(rows), c["shard"])}})


def build():
    from transformers import AutoTokenizer
    from .math_sft import chat_lengths
    from .training import memory_decision, pinned_local_model

    config, rows, decision = load_config(CFG), round35_rows(), memory_decision()
    index, samples = load_config(WORK / "samples.json")["sha256"], {}
    for _, path in shards(len(rows), config["sampling"]["shard"]):
        shard = load_config(path)
        if sha256_file(path) != index[path.name] or shard["sampling"] != config["sampling"]:
            raise ValueError(f"Brief-solution shard changed: {path.name}")
        samples.update({x["id"]: x["samples"] for x in shard["rows"]})
    tokenizer = AutoTokenizer.from_pretrained(
        pinned_local_model(decision["model_id"], decision["revision"]), local_files_only=True)
    human = sum(x["human_tokens"] for x in rows)
    data = {"E": [(x["id"], x["question"], x["self"], x["self_tokens"])
                  for x in token_budget(rows, human, config["seed"])]}
    brief = closest_brief(rows, samples, lambda q, a: chat_lengths(tokenizer, q, a), config)
    data["F"] = [(x["id"], x["question"], x["brief"], x["brief_tokens"]) for x in brief]
    write_json(WORK / "train.json", data)
    ratio = (sum(x["brief_tokens"] for x in brief) / sum(x["human_tokens"] for x in brief))
    summary = {"config": config, "round35_questions": len(rows), "human_tokens": human,
               "arms": {a: {"questions": len(d), "target_tokens": sum(x[3] for x in d),
                            "ids": [x[0] for x in d]} for a, d in data.items()},
               "brief_to_human_length_ratio": ratio,
               "brief_length_matched": abs(ratio - 1) <= config["data"]["length_match_tolerance"],
               "train_sha256": sha256_file(WORK / "train.json")}
    write_json(REPORT / "data.json", summary)
    write_json(REPORT / "brief_examples.json", {"rows": [
        {k: x[k] for k in ("id", "question", "human", "brief")}
        for x in random.Random(config["seed"]).sample(brief, min(30, len(brief)))]})
    print(json.dumps({**summary, "arms": {a: {k: v for k, v in d.items() if k != "ids"}
                                          for a, d in summary["arms"].items()}}, indent=2), flush=True)


def train(arm: str):
    config, data = load_config(CFG), load_config(REPORT / "data.json")
    if data["config"] != config or data["train_sha256"] != sha256_file(WORK / "train.json"):
        raise ValueError("Control data or config changed since build")
    rows = load_config(WORK / "train.json")[arm]
    r35.fit(arm, [(x[1], x[2]) for x in rows], config["learning_rate"], config["seed"], WORK,
            {"learning_rate": config["learning_rate"], "train_sha256": data["train_sha256"],
             "target_tokens_per_epoch": sum(x[3] for x in rows)})


def best_c():
    """Round 35's selected arm C checkpoint, checked against its training receipt."""
    name = load_config(r35.REPORT / "comparison.json")["selected"]["C"]
    return r35.adapter_for(name)


def direct():
    recorded = load_config("results/selected_ablation.json")["artifact_sha256"]
    if any(sha256_file(DIRECT / f) != digest for f, digest in recorded.items()):
        raise ValueError("Released direct GRPO adapter differs from its record")
    return DIRECT


def evaluate(name: str):
    if name in ("base", "C", "direct"):
        adapter = {"base": lambda: None, "C": best_c, "direct": direct}[name]()
    else:
        arm, epoch = name.split("-")
        adapter = r35.checkpoints(arm, WORK)[int(epoch) - 1]
    r35.score_dev(name, adapter, WORK)


def merge_c():
    from .merge import merge
    from .select_checkpoint import artifact_fingerprint, relative_path
    from .training import memory_decision, project_path

    decision, adapter = memory_decision(), best_c()
    if not (project_path(MERGED) / "merge_manifest.json").is_file():
        shutil.rmtree(project_path(MERGED), ignore_errors=True)  # only ever a partial merge of ours
        merge(decision["model_id"], str(adapter), MERGED, decision["revision"],
              {"split": "dev", "checkpoint": relative_path(adapter),
               "artifact_sha256": artifact_fingerprint(adapter), "source": "round 35 arm C"})
    write_json(WORK / "merged.json", load_config(project_path(MERGED) / "merge_manifest.json"))


def grpo():
    run_grpo(GRPO, WORK / "grpo.json")


def run_grpo(config_path: str, receipt):
    """The original GRPO trainer, continued from its last complete checkpoint if there is one."""
    from .select_checkpoint import checkpoint_step
    from .train_grpo import train as train_grpo
    from .training import project_path

    config = load_config(config_path)
    paths = sorted(project_path(config["output_dir"]).glob("checkpoint-*"), key=checkpoint_step)
    resume = r35.last_complete(paths)
    if paths and not resume:  # preempted while writing the first checkpoint
        shutil.rmtree(project_path(config["output_dir"]))
    train_grpo(config_path, str(resume) if resume else None)
    write_json(receipt, {"config": config, "resumed_from": resume and resume.name})


def select():
    run_selection(GRPO)


def run_selection(config_path: str):
    from .select_checkpoint import select as select_checkpoint
    directory = ROOT / load_config(config_path)["selection"]["result_dir"]
    for raw in directory.glob("checkpoint-*_raw"):
        if not (directory / f"{raw.name.removesuffix('_raw')}.json").exists():
            raw.rename(directory / f"interrupted-{len(list(directory.glob('interrupted-*')))}-{raw.name}")
    select_checkpoint(config_path, reuse=True)


def final_items(config: dict) -> list[dict]:
    text = subprocess.check_output(["git", "show", config["final"]["source"]], cwd=ROOT, text=True)
    rows = [{"id": f"gsm1k-{x['ID']}", "question": x["Question"], "gold": str(x["Answer"])}
            for x in json.loads(text)]
    if len(rows) != config["final"]["count"] or len({x["id"] for x in rows}) != len(rows):
        raise ValueError("GSM1k rows differ from the deduplicated set")
    return rows


def final(name: str):
    from .training import memory_decision, project_path

    config, decision = load_config(CFG), memory_decision()
    model, revision = decision["model_id"], decision["revision"]
    if name == "C-GRPO":
        adapter = project_path(load_config(REPORT / "selected_grpo.json")["checkpoint"])
        model, revision = str(project_path(MERGED)), None
    else:
        adapter = {"base": lambda: None, "C": best_c, "direct": direct}[name]()
    score_final(WORK / "final" / f"{name}.json", model, revision, adapter, final_items(config))


def score_final(output, model: str, revision: str | None, adapter, items: list[dict]):
    from .evaluate import _make_generator

    settings = load_config("configs/eval.yaml")
    generate = _make_generator(model, revision, str(adapter) if adapter else None, settings, "gsm8k")
    rows = []
    for start in range(0, len(items), settings["batch_size"]):
        batch = items[start:start + settings["batch_size"]]
        for item, out in zip(batch, generate(batch), strict=True):
            truncated = out["finish_reason"] == "length"
            candidate, source = clear_candidate(out["text"], not truncated)
            rows.append({"id": item["id"], "gold": item["gold"], "text": out["text"], "source": source,
                         "strict": numeric_equal(last_boxed(out["text"]), item["gold"]),
                         "clear": numeric_equal(candidate, item["gold"]),
                         "truncated": truncated, "n_tokens": len(out["token_ids"])})
    write_json(output, {"rows": rows})


def counts(rows: list[dict]) -> dict:
    return {"n": len(rows), **{k: sum(x[k] for x in rows) for k in ("strict", "clear", "truncated")},
            "unresolved": sum(x["source"] == "review" for x in rows),
            "mean_tokens": sum(x["n_tokens"] for x in rows) / len(rows)}


def compare(left: list[dict], right: list[dict]) -> dict:
    from .math_sft import paired
    if [x["id"] for x in left] != [x["id"] for x in right]:
        raise ValueError("Rows are not paired")
    return {k: paired([x[k] for x in left], [x[k] for x in right]) for k in ("strict", "clear")}


def read_dev(path) -> list[dict]:
    rows = load_config(path)["rows"]
    for x in rows:
        x["clear"] = numeric_equal(x["candidate"], x["gold"])
    return rows


def number_use(runs: dict, questions: dict) -> dict:
    """The round 35 regularity: does the answer use every number in the question?"""
    from scripts.analyze_number_use import summarize, used
    result = {}
    for name, rows in runs.items():
        shares = [used(questions[x["id"]], x["text"]) for x in rows]
        result[name] = summarize([{"any": a, "equation": e, "correct": int(x["clear"])}
                                  for x, (a, e) in zip(rows, shares, strict=True)])
    return result


def dev_questions() -> dict:
    raw = WORK / "dev/base_raw/raw"
    return {p["id"]: p["question"] for p in (load_config(f)["problem"] for f in raw.glob("*.json"))}


def report_controls():
    config = load_config(CFG)
    selected35 = load_config(r35.REPORT / "comparison.json")["selected"]
    runs = {n: read_dev(WORK / "dev" / f"{n}.json") for n in
            ("base", "C", "direct", *(f"{a}-{e}" for a in ARMS for e in (1, 2)))}
    runs["A"] = read_dev(r35.WORK / "dev" / f"{selected35['A']}.json")
    totals = {n: counts(rows) for n, rows in runs.items()}
    best = {a: max((f"{a}-1", f"{a}-2"), key=lambda n: (totals[n]["strict"], -int(n[-1]))) for a in ARMS}
    loss = totals["base"]["clear"] - totals["A"]["clear"]
    recovered = {a: (totals[n]["clear"] - totals["A"]["clear"]) / loss if loss > 0 else None
                 for a, n in best.items()}
    result = {"split": "dev", "counts": totals, "selected": best, "recovered_fraction": recovered,
              "recovers": {a: v is not None and v >= config["gate"]["min_recovered_fraction"]
                           for a, v in recovered.items()},
              "versus": {a: {ref: compare(runs[ref], runs[n]) for ref in ("base", "A", "C")}
                         for a, n in best.items()},
              "number_use": number_use(runs, dev_questions()),
              "training": {a: load_config(WORK / f"train_{a}.json") for a in ARMS}}
    write_json(REPORT / "controls.json", result)
    print(json.dumps({k: result[k] for k in ("counts", "selected", "recovered_fraction")}, indent=2), flush=True)


def verdict(delta: dict, margin: float) -> str:
    low, high = delta["ci_pp"]
    return "better" if low > 0 else "worse" if high < 0 else \
        "matches within margin" if low > -margin else "inconclusive"


def report_final():
    config = load_config(CFG)
    runs = {n: load_config(WORK / "final" / f"{n}.json")["rows"] for n in ("base", "C", "direct", "C-GRPO")}
    versus = {n: compare(runs[n], runs["C-GRPO"]) for n in ("base", "C", "direct")}
    selected = load_config(REPORT / "selected_grpo.json")
    result = {"dataset": "GSM1k, deduplicated against GSM8K", "primary": "C-GRPO minus direct, strict",
              "verdict": verdict(versus["direct"]["strict"], config["final"]["noninferiority_margin_pp"]),
              "counts": {n: counts(rows) for n, rows in runs.items()}, "C-GRPO_minus": versus,
              "number_use": number_use(runs, {x["id"]: x["question"] for x in final_items(config)}),
              "grpo_selected_step": selected["step"], "grpo_dev_correct": selected["correct"]}
    write_json(REPORT / "final.json", result)
    print(json.dumps(result, indent=2), flush=True)


def stages() -> list:
    module, jobs = "src.recipe_controls", []

    def add(name, args, output, gpu=True):
        jobs.append((name, module, args, output, gpu))
    for n in ("base", "C", "direct"):
        add(f"dev_{n}", ["eval", "--name", n], WORK / "dev" / f"{n}.json")
    add("sample", ["sample"], WORK / "samples.json")
    add("build", ["build"], REPORT / "data.json", False)
    for a in ARMS:
        add(f"train_{a}", ["train", "--name", a], WORK / f"train_{a}.json")
        for e in (1, 2):
            add(f"dev_{a}-{e}", ["eval", "--name", f"{a}-{e}"], WORK / "dev" / f"{a}-{e}.json")
    add("report_controls", ["report_controls"], REPORT / "controls.json", False)
    add("merge_c", ["merge_c"], WORK / "merged.json", False)
    add("grpo", ["grpo"], WORK / "grpo.json")
    add("select", ["select"], REPORT / "selected_grpo.json")
    for n in ("base", "C", "direct", "C-GRPO"):
        add(f"final_{n}", ["final", "--name", n], WORK / "final" / f"{n}.json")
    add("report_final", ["report_final"], REPORT / "final.json", False)
    return jobs


def main():
    simple = {"sample": sample, "build": build, "report_controls": report_controls, "merge_c": merge_c,
              "grpo": grpo, "select": select, "report_final": report_final}
    named = {"train": train, "eval": evaluate, "final": final}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=(*simple, *named))
    parser.add_argument("--name")
    args = parser.parse_args()
    if args.stage in named:
        named[args.stage](args.name or parser.error("this stage needs --name"))
    else:
        simple[args.stage]()


if __name__ == "__main__":
    main()
