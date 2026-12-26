"""Round 39: does the starting model decide whether SFT before GRPO helps?

Earlier rounds started from Qwen2.5-1.5B-Instruct. This one starts from Qwen2.5-1.5B,
which has no instruction tuning, and compares three routes with the same GRPO recipe:
GRPO alone, after SFT on human solutions (H), and after SFT on eight sums that teach only
the answer format (F). Predictions are in docs/recipe-base.md.
"""
from __future__ import annotations

import argparse
import json
import shutil

from . import recipe_controls as r36
from . import recipe_seeds as r37
from . import recipe_sft as r35
from .common import ROOT, load_config, sha256_file, write_json
from .extract import last_boxed

CFG = ROOT / "configs/recipe_base.yaml"
WORK = ROOT / "results/followup/work/recipe_base"
REPORT = ROOT / "results/recipe_base"
START = "checkpoints/recipe_base/start"
TEMPLATE = "configs/grpo_self_sft.yaml"
ARMS = ("H", "F")
ROUTES = ("H", "direct", "F")  # the run order: the main pair first
END = "<|endoftext|>"
# The Instruct model's prompt, but answers end with END. The untrained weights give
# <|im_end|> the same output row as unused tokens, and LoRA leaves that row frozen, so a
# model trained to end with <|im_end|> can never stop.
CHAT_TEMPLATE = (
    "{%- if messages[0]['role'] != 'system' %}"
    "{{- '<|im_start|>system\\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\\n' }}"
    "{%- endif %}"
    "{%- for m in messages %}"
    "{{- '<|im_start|>' + m['role'] + '\\n' + m['content'] }}"
    "{{- '<|endoftext|>' if m['role'] == 'assistant' else '<|im_end|>\\n' }}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- endif %}")
SUMS = ((3, 4), (12, 5), (20, 9), (7, 8), (15, 15), (31, 6), (9, 2), (40, 13))


def decision() -> dict:
    """The recorded decision with only the starting model replaced."""
    from . import protocol
    return {**protocol.require_memory_decision(), "model_id": str(ROOT / START), "revision": None}


def use_start_model():
    """Point the shared SFT, merge and GRPO code of this process at the round 39 model."""
    from . import merge, train_grpo, training
    for module in (training, merge, train_grpo):
        module.memory_decision = decision


def prepare():
    from huggingface_hub import snapshot_download
    spec, target = load_config(CFG)["start"], ROOT / START
    weights = ROOT / snapshot_download(spec["weights"], revision=spec["weights_revision"],
                                       allow_patterns=["*.json", "*.safetensors"])
    chat = ROOT / snapshot_download(spec["chat"], revision=spec["chat_revision"],
                                    allow_patterns=["*.json", "merges.txt"])
    if sha256_file(weights / "tokenizer.json") != sha256_file(chat / "tokenizer.json"):
        raise ValueError("The two models do not share a vocabulary")
    shutil.rmtree(target, ignore_errors=True)
    target.mkdir(parents=True)
    shutil.copyfile(weights / "model.safetensors", target / "model.safetensors")
    shutil.copyfile(weights / "config.json", target / "config.json")
    for name in ("tokenizer.json", "vocab.json", "merges.txt", "generation_config.json"):
        shutil.copyfile(chat / name, target / name)
    write_json(target / "tokenizer_config.json", {**load_config(chat / "tokenizer_config.json"),
                                                  "eos_token": END, "chat_template": CHAT_TEMPLATE})
    # The merge and GRPO code accept a local starting model only with a lineage record.
    write_json(target / "merge_manifest.json", {"selected_model_id": str(target), "selected_revision": None, **spec})
    write_json(WORK / "prepared.json", {**spec, "sha256": {p.name: sha256_file(p) for p in sorted(target.iterdir())}})


def format_pairs(repeats: int) -> list[tuple[str, str]]:
    pairs = [(f"What is {a} + {b}?", f"{a} + {b} = {a + b}\n{r35.CLOSING.format(a + b)}") for a, b in SUMS]
    return pairs * repeats


def train(arm: str):
    config = load_config(CFG)
    if arm == "H":
        pairs = [(x["question"], x["human"]) for x in r36.round35_rows()]
        details = {"train_sha256": sha256_file(r35.WORK / "train.json")}
    else:
        pairs = format_pairs(config["format_sft"]["repeats"])
        details = {"sums": [list(x) for x in SUMS]}
    r35.fit(arm, pairs, config["learning_rate"], config["seed"], WORK, details)


def boxed(rows: list[dict]) -> float:
    return sum(last_boxed(x["text"]) is not None for x in rows) / len(rows)


def epoch(arm: str) -> int:
    """H: best strict dev score, as before. F: the first epoch that boxes enough answers."""
    if arm == "H":
        return r37.better_epoch(WORK, arm)
    first = load_config(WORK / "dev/F-1.json")["rows"]
    return 1 if boxed(first) >= load_config(CFG)["format_sft"]["boxed_target"] else 2


def merged(arm: str) -> str:
    return f"checkpoints/recipe_base/{arm}-merged"


def merge_arm(arm: str):
    from .merge import merge
    from .select_checkpoint import artifact_fingerprint, relative_path
    adapter, target = r35.checkpoints(arm, WORK)[epoch(arm) - 1], ROOT / merged(arm)
    if not (target / "merge_manifest.json").is_file():
        shutil.rmtree(target, ignore_errors=True)  # only ever a partial merge of ours
        merge(decision()["model_id"], str(adapter), merged(arm), None,
              {"split": "dev", "checkpoint": relative_path(adapter), "epoch": epoch(arm),
               "artifact_sha256": artifact_fingerprint(adapter), "source": f"round 39 arm {arm}"})
    write_json(WORK / f"merged_{arm}.json", load_config(target / "merge_manifest.json"))


def grpo_config(route: str) -> dict:
    """The original GRPO recipe, shortened, with only the starting model and paths changed."""
    ours, config = load_config(CFG), load_config(TEMPLATE)
    config.update(model="base" if route == "direct" else merged(route),
                  output_dir=f"checkpoints/recipe_base/grpo-{route}",
                  log_dir=f"results/followup/work/recipe_base/logs/grpo-{route}")
    config["trainer"]["max_steps"] = ours["grpo_steps"]
    return config


def config_path(route: str) -> str:
    path, config = WORK / "configs" / f"{route}.json", grpo_config(route)
    if path.exists() and load_config(path) != config:
        raise ValueError(f"{path.name} changed since the run started")
    if not path.exists():
        write_json(path, config)
    return path.relative_to(ROOT).as_posix()


def final(name: str):
    """GSM1k answers of `start`, `sft_ARM` or `grpo_ROUTE`; GRPO is scored at its last step."""
    model, adapter = decision()["model_id"], None
    phase, _, key = name.partition("_")
    if phase == "sft":
        adapter = r35.checkpoints(key, WORK)[epoch(key) - 1]
    elif phase == "grpo":
        config = grpo_config(key)
        adapter = ROOT / config["output_dir"] / f"checkpoint-{config['trainer']['max_steps']}"
        if key != "direct":
            model = str(ROOT / merged(key))
    r36.score_final(WORK / "final" / f"{name}.json", model, None, adapter, r36.final_items(load_config(CFG)))


def readings(counts: dict, compared: dict, config: dict) -> dict:
    """Predictions P1 to P3 and the account's own failure rule, all on the strict score."""
    margin, result = config["margin_pp"], {}
    gap = counts["start"]["boxed"] < config["boxed_gap"]
    result["format_gap_at_start"] = gap
    if "sft_H_minus_start" in compared:
        result["P1_human_sft_helps"] = compared["sft_H_minus_start"]["strict"]["ci_pp"][0] > 0
    if "grpo_H_minus_grpo_direct" in compared:
        lead = compared["grpo_H_minus_grpo_direct"]["strict"]
        solved = counts["grpo_direct"]["boxed"]
        wins = lead["ci_pp"][0] > 0
        result["human_then_grpo_beats_direct"] = wins
        result["P3_wins_only_without_format"] = not (wins and solved >= config["boxed_gap"])
        result["account_fails_on_direct"] = wins and solved >= config["boxed_solved"]
    if "grpo_F_minus_grpo_H" in compared:
        lead = compared["grpo_F_minus_grpo_H"]["strict"]
        result["P2_format_matches_human"] = lead["ci_pp"][0] > -margin
        result["account_fails_on_format"] = lead["delta_pp"] < -margin
    return result


def report(output, required: bool = True):
    names = ["start", *(f"sft_{a}" for a in ARMS), *(f"grpo_{x}" for x in ROUTES)]
    runs = {n: load_config(WORK / "final" / f"{n}.json")["rows"] for n in names
            if required or (WORK / "final" / f"{n}.json").is_file()}
    config = load_config(CFG)
    counts = {n: {**r36.counts(rows), "boxed": boxed(rows)} for n, rows in runs.items()}
    pairs = [("start", n) for n in names[1:]] + [("grpo_direct", "grpo_H"), ("grpo_direct", "grpo_F"),
                                                 ("grpo_H", "grpo_F"), ("sft_H", "grpo_H"), ("sft_F", "grpo_F")]
    compared = {f"{b}_minus_{a}": r36.compare(runs[a], runs[b]) for a, b in pairs if a in runs and b in runs}
    dev = {}
    for path in sorted((WORK / "dev").glob("*.json")):
        rows = r36.read_dev(path)
        dev[path.stem] = {**r36.counts(rows), "boxed": boxed(rows)}
    result = {"dataset": "GSM1k, deduplicated against GSM8K", "complete": len(runs) == len(names),
              "start": config["start"], "grpo_steps": config["grpo_steps"], "seed": config["seed"],
              "counts": counts, "comparisons": compared, "dev": dev,
              "epochs": {a: epoch(a) for a in ARMS if (WORK / f"dev/{a}-2.json").is_file()},
              "readings": readings(counts, compared, config) if "start" in counts else None}
    write_json(output, result)
    print(json.dumps(result, indent=2), flush=True)


def stages() -> list:
    jobs, module = [], "src.recipe_base"

    def add(name, args, output, gpu=True):
        jobs.append((name, module, [str(a) for a in args], output, gpu))

    def add_final(name):
        add(f"final_{name}", ["final", "--name", name], WORK / "final" / f"{name}.json")
    add("prepare", ["prepare"], WORK / "prepared.json", False)
    add("dev_start", ["dev", "--name", "start"], WORK / "dev/start.json")
    for arm in ARMS:
        add(f"train_{arm}", ["train", "--name", arm], WORK / f"train_{arm}.json")
        for e in (1, 2):
            add(f"dev_{arm}-{e}", ["dev", "--name", f"{arm}-{e}"], WORK / "dev" / f"{arm}-{e}.json")
        add(f"merge_{arm}", ["merge", "--name", arm], WORK / f"merged_{arm}.json", False)
    for name in ("start", *(f"sft_{a}" for a in ARMS)):
        add_final(name)
    add("report_sft", ["report", "--partial"], REPORT / "partial.json", False)
    for route in ROUTES:
        add(f"grpo_{route}", ["grpo", "--name", route], WORK / f"grpo_{route}.json")
        add_final(f"grpo_{route}")
    add("report", ["report"], REPORT / "summary.json", False)
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "dev", "train", "merge", "grpo", "final", "report"))
    parser.add_argument("--name")
    parser.add_argument("--partial", action="store_true", help="report whatever has finished")
    args = parser.parse_args()
    if args.stage == "prepare":
        return prepare()
    if args.stage == "report":
        return report(REPORT / ("partial.json" if args.partial else "summary.json"), not args.partial)
    if not args.name:
        parser.error("this stage needs --name")
    use_start_model()
    if args.stage == "dev":
        arm, _, e = args.name.partition("-")
        r35.score_dev(args.name, r35.checkpoints(arm, WORK)[int(e) - 1] if e else None, WORK)
    elif args.stage == "train":
        train(args.name)
    elif args.stage == "merge":
        merge_arm(args.name)
    elif args.stage == "grpo":
        r36.run_grpo(config_path(args.name), WORK / f"grpo_{args.name}.json")
    else:
        final(args.name)


if __name__ == "__main__":
    main()
