"""Generate and score matched free proofs, first-rule choices and forced continuations."""
import argparse
from collections import defaultdict
from itertools import product
import json
from pathlib import Path
import random
from statistics import mean

from pilot import HEADER, TEST, puzzle
from .io import digest, parse_proof, read_rows, write_json, write_rows
from .order import variant
from .prepare import solve
from .report import interval
from .run import load_config

STAGE = "experiment03"
TASKS = ("free", "choice", "forced")
CHOICE_HEADER = HEADER.split("Return only")[0] + (
    "Return only the first rule number of that chain as a JSON array containing "
    "exactly one integer, without any explanation.")
FLAGS = (False, True)


def prefix_for(task, gold):
    return f"[{gold[0]}," if task == "forced" else ""


def generate(seed):
    rng = random.Random(seed)
    batches = []
    previous = {p["prompt"].split("\n\n")[-1] for p in read_rows("pilot_data/prompts.jsonl")}
    for pair, item in enumerate(TEST):
        base_seed = rng.getrandbits(64)
        # Reverse the pilot depth assignment. Both depths retain 24 base graphs.
        depth = 6 if pair % 2 == 0 else 4
        for aligned in FLAGS:
            graphs = []
            for neutral in FLAGS:
                target, gold, cue, other = puzzle(base_seed, item, depth, aligned, neutral)
                start, branches, proof, _ = solve(target)
                if (target in previous or proof != gold or len(gold) != depth or
                        set(branches) != {cue, other} or branches[cue] != item[1] or
                        (dict(TEST)[start] in branches.values()) == neutral):
                    raise ValueError(f"Unexpected graph for {item}")
                key = dict(pair=pair, base_word=item[0], category=item[1], depth=depth,
                           aligned=aligned, neutral=neutral, cue=cue, other=other,
                           gold=gold, graph_seed=base_seed)
                graphs.append((target, key))
            for first, low in product(FLAGS, repeat=2):
                # The order experiment's independent solver maps printed IDs back to graph edges.
                layouts = [variant(text, key, first, low) for text, key in graphs]
                if layouts[0][1]["gold"] != layouts[1][1]["gold"]:
                    raise ValueError("A control changed the solution")
                for task in TASKS:
                    batch = []
                    header = CHOICE_HEADER if task == "choice" else HEADER
                    for target, key in layouts:
                        prompt = dict(prompt=header + "\n\n" + target,
                                      prefix=prefix_for(task, key["gold"]))
                        batch.append((prompt, dict(key, task=task)))
                    rng.shuffle(batch)
                    batches.append(batch)
    rng.shuffle(batches)
    prompts, keys = [], []
    for batch in batches:
        for prompt, key in batch:
            ident = f"e3_{len(prompts):04d}"
            prompts.append(dict(id=ident, **prompt))
            keys.append(dict(id=ident, **key))
    if len(prompts) != 2304 or len({(p["prompt"], p["prefix"]) for p in prompts}) != len(prompts):
        raise ValueError("Expected 2,304 distinct model inputs")
    return prompts, keys


def prepare(folder, seed):
    prompts, keys = generate(seed)
    folder.mkdir(parents=True, exist_ok=True)
    write_rows(folder / "prompts.jsonl", prompts)
    write_rows(folder / "key.jsonl", keys)
    write_json(folder / "dataset.json", dict(stage=STAGE, graph_seed=seed, size=len(keys),
               prompts=digest(folder / "prompts.jsonl"), key=digest(folder / "key.jsonl")))
    print(f"Verified {len(keys)} inputs, 768 per task, in {folder}")


def score(key, reply):
    task, gold = key["task"], key["gold"]
    prefix = prefix_for(task, gold)
    if reply.get("prefix") != prefix or reply["id"] != key["id"]:
        raise ValueError(f"Wrong reply or assistant prefix for {key['id']}")
    seq = parse_proof(prefix + reply["response"])
    invalid = seq is None or (task == "choice" and len(seq) != 1)
    target = gold[:1] if task == "choice" else gold
    correct = seq == target
    # The supplied rule is never counted as a model choice.
    start = seq[0] if not invalid and task != "forced" else None
    if invalid:
        error = "format"
    elif correct:
        error = "ok"
    elif task == "forced":
        error = "continuation"
    elif start not in (key["cue"], key["other"]):
        error = "illegal_start"
    elif start != gold[0]:
        error = "wrong_branch"
    else:
        error = "later_step"
    return dict(key, response=reply["response"], prefix=prefix, sequence=seq,
                correct=correct, invalid=invalid, error=error, hit_limit=reply["hit_limit"],
                first_ok=None if task == "forced" else start == gold[0],
                first_cue=None if task == "forced" else start == key["cue"],
                next_ok=None if task != "forced" else bool(seq and seq[1:2] == gold[1:2]))


def load_scored(folder, out):
    sig = json.loads((out / "manifest.json").read_text())["signature"]
    meta = sig["dataset"]
    if (meta["stage"] != STAGE or meta["graph_seed"] != sig["config"]["graph_seed"]
            or meta["prompts"] != digest(folder / "prompts.jsonl")
            or meta["key"] != digest(folder / "key.jsonl")):
        raise ValueError("Experiment 03 data do not match the run manifest")
    keys = read_rows(folder / "key.jsonl")
    replies = {r["id"]: r for r in read_rows(out / "replies.jsonl")}
    if len(keys) != meta["size"] or set(replies) != {k["id"] for k in keys}:
        raise ValueError("Incomplete run or mismatched reply IDs")
    return [score(k, replies[k["id"]]) for k in keys]


def summarize(rows):
    index = {}
    for r in rows:
        k = (r["pair"], r["aligned"], r["cue_first"], r["cue_low"], r["task"], r["neutral"])
        if k in index:
            raise ValueError("Repeated design cell")
        index[k] = r
    design = set(product(range(len(TEST)), FLAGS, FLAGS, FLAGS, TASKS, FLAGS))
    if set(index) != design:
        raise ValueError("Incomplete experiment 03 design")
    cells, effects, contrasts = [], [], []
    for task in TASKS:
        for neutral in FLAGS:
            group = [r for r in rows if r["task"] == task and r["neutral"] == neutral]
            both = sum(index[i, True, f, l, task, neutral]["correct"] and
                       index[i, False, f, l, task, neutral]["correct"]
                       for i, f, l in product(range(len(TEST)), FLAGS, FLAGS))
            cells.append(dict(task=task, condition="control" if neutral else "semantic",
                              n=len(group), both=both,
                              cue=None if task == "forced" else sum(r["first_cue"] for r in group),
                              **{m: sum(r[m] for r in group) for m in
                                 ("correct", "invalid", "hit_limit",
                                  "next_ok" if task == "forced" else "first_ok")}))
        pairs = [(index[i, a, f, l, task, False], index[i, a, f, l, task, True])
                 for i, a, f, l in product(range(len(TEST)), FLAGS, FLAGS, FLAGS)]
        for s, c in pairs:
            if s["gold"] != c["gold"] or s["category"] != c["category"]:
                raise ValueError("Unmatched semantic and control cases")
        for subset, keep in (
                ("All", lambda s: True),
                ("Aligned", lambda s: s["aligned"]),
                ("Exception", lambda s: not s["aligned"]),
                ("Aligned, cue second", lambda s: s["aligned"] and not s["cue_first"])):
            group = [(s, c) for s, c in pairs if keep(s)]
            categories = defaultdict(list)
            for s, c in group:
                categories[s["category"]].append(int(s["correct"]) - int(c["correct"]))
            deltas = [mean(categories[k]) for k in sorted(categories)]
            effects.append(dict(task=task, subset=subset, n=len(group),
                                semantic=sum(s["correct"] for s, _ in group),
                                control=sum(c["correct"] for _, c in group),
                                difference=mean(deltas), interval95=interval(deltas)))
            if task == "free":
                # Contrast the two semantic effects within graph and layout before resampling.
                differences = defaultdict(list)
                for s, c in group:
                    k = s["pair"], s["aligned"], s["cue_first"], s["cue_low"], "forced"
                    forced = index[k + (False,)]["correct"] - index[k + (True,)]["correct"]
                    differences[s["category"]].append(s["correct"] - c["correct"] - forced)
                values = [mean(differences[k]) for k in sorted(differences)]
                contrasts.append(dict(subset=subset, difference=mean(values), interval95=interval(values)))
    return dict(cells=cells, effects=effects, contrasts=contrasts)


def render(summary):
    lines = ["# Experiment 03 · Selection and continuation", "",
             "Free requires a full proof. Choice requires exactly one correct ID. Forced requires the exact remaining proof.",
             "First generated step is the second rule for forced trials. Both counts success on both downstream swaps at fixed layout.",
             "Cue is the designated branch, inherited from the semantic puzzle in controls. Forced trials have no model choice.",
             "", "| Task | Content | N | Exact | First generated step correct | Cue chosen | Both | Format errors | Capped |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for c in summary["cells"]:
        n = c["n"]
        step = c.get("first_ok", c.get("next_ok"))
        cue = "—" if c["cue"] is None else f"{c['cue']/n:.1%}"
        lines.append(f"| {c['task']} | {c['condition']} | {n} | {c['correct']}/{n} ({c['correct']/n:.1%}) "
                     f"| {step/n:.1%} | {cue} | {c['both']}/{n//2} | {c['invalid']} | {c['hit_limit']} |")
    lines += ["", "## Semantic minus control", "",
              "Exploratory percentage-point differences in task accuracy. Resample 16 base categories in 5,000 paired draws.",
              "The last subset includes both ID assignments when the familiar rule is correct and displayed second.", "",
              "| Task | Subset | Semantic | Control | Difference | 95% interval |",
              "|---|---|---:|---:|---:|---:|"]
    for e in summary["effects"]:
        lo, hi = e["interval95"]
        lines.append(f"| {e['task']} | {e['subset']} | {e['semantic']}/{e['n']} | "
                     f"{e['control']}/{e['n']} | {100*e['difference']:+.1f} pp | [{100*lo:+.1f}, {100*hi:+.1f}] |")
    lines += ["", "## Change in the semantic advantage", "",
              "Free minus forced, paired within the same graph and layout. A positive value means the semantic advantage",
              "was smaller after supplying the first step. This also shortens the required completion.", "",
              "| Subset | Difference of differences | 95% interval |", "|---|---:|---:|"]
    for e in summary["contrasts"]:
        lo, hi = e["interval95"]
        lines.append(f"| {e['subset']} | {100*e['difference']:+.1f} pp | [{100*lo:+.1f}, {100*hi:+.1f}] |")
    return "\n".join(lines) + "\n"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/qwen35_4b_exp03.yaml"))
    cli.add_argument("--data", type=Path, default=Path("build/experiment03"))
    cli.add_argument("--report", type=Path, help="Score this completed run instead of generating prompts")
    args = cli.parse_args()
    if args.report is None:
        prepare(args.data, load_config(args.config)["graph_seed"])
        return
    rows = load_scored(args.data, args.report)
    summary = summarize(rows)
    report = render(summary)
    write_rows(args.report / "scored.jsonl", rows)
    write_json(args.report / "summary.json", summary)
    (args.report / "report.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
