"""Test competing rules at fixed positions around an already supplied first rule."""
import argparse
from collections import defaultdict
from itertools import product
import json
from pathlib import Path
import random
import re
from statistics import mean

from pilot import HEADER, TEST, puzzle
from .experiment03 import prefix_for, score as score_proof
from .io import digest, read_rows, write_json, write_rows
from .report import interval
from .run import load_config

STAGE = "experiment04"
DISTANCES = {"near": 1, "far": 4}
FLAGS = (False, True)
CONDITIONS = ["baseline", "removed", "unrelated", "swap_near", "swap_far"] + [
    f"{kind}_{side}_{distance}"
    for kind, side, distance in product(("rival", "unrelated"), ("before", "after"), DISTANCES)
]


def parse_graph(text):
    """Use printed IDs, including out-of-order IDs and the gap in the deletion arm."""
    head, *lines, end = text.splitlines()
    start, goal = re.fullmatch(r"Start: (.+)\. Goal: (.+)\.", head).groups()
    edges = {}
    for line in lines:
        if not line:
            continue
        i, a, b = re.fullmatch(r"(\d+)\. Anything labeled (.+) also has the label (.+)\.", line).groups()
        if int(i) in edges:
            raise ValueError("Duplicate rule ID")
        edges[int(i)] = (a, b)
    if end != "Proof:":
        raise ValueError("Unexpected answer marker")
    return start, goal, edges


def chain(edges, first):
    """Follow a starting edge through this template's deterministic continuation."""
    path = [first]
    while True:
        node = edges[path[-1]][1]
        following = [i for i, (src, _) in edges.items() if src == node]
        if not following:
            return path
        if len(following) != 1 or following[0] in path:
            raise ValueError("Unexpected branch or cycle after the first step")
        path.append(following[0])


def numbering(edges, cue, other, depth, seed, cue_lower):
    """Reserve off-path slots on either side of BOTH possible correct starts."""
    rng = random.Random(seed)
    n = 4 * depth
    left = rng.randint(5, n - 7)
    right = left + 3
    starts = (cue, other) if cue_lower else (other, cue)
    layout = {left: starts[0], right: starts[1]}
    reserved = sorted({i + sign*d for i in (left, right)
                       for sign in (-1, 1) for d in DISTANCES.values()})
    paths = set(chain(edges, cue) + chain(edges, other))
    distractors = sorted(set(edges) - paths)
    layout.update(zip(reserved, rng.sample(distractors, len(reserved))))
    rest = sorted(set(edges) - set(layout.values()))
    rng.shuffle(rest)
    layout.update(zip(sorted(set(edges) - set(layout)), rest))
    return {old: new for new, old in layout.items()}


def layouts(edges, correct, rival, replacement):
    """Swap whole printed rules. All other IDs stay attached to their original edges."""
    original = list(range(1, len(edges)+1))
    for name in CONDITIONS:
        order = original.copy()
        changed = edges.copy()
        if name == "removed":
            order[rival-1] = None  # preserve the physical line of every other rule
            del changed[rival]
        if name.startswith("unrelated"):
            changed[rival] = (replacement, edges[rival][1])
        if name.startswith("swap_"):
            d = DISTANCES[name.split("_")[1]]
            a, b = correct - d, correct + d
        elif name.count("_") == 2:
            _, side, distance = name.split("_")
            a, b = rival, correct + (-1 if side == "before" else 1) * DISTANCES[distance]
        else:
            yield name, order, changed
            continue
        order[a-1], order[b-1] = order[b-1], order[a-1]
        yield name, order, changed


def build_trials(pair, item, depth, seed, aligned, neutral):
    question, original_gold, cue, other = puzzle(seed, item, depth, aligned, neutral)
    start, goal, original = parse_graph(question)
    mapping = numbering(original, cue, other, depth, seed, pair % 4 < 2)
    edges = {mapping[i]: edge for i, edge in original.items()}
    gold = [mapping[i] for i in original_gold]
    rival = mapping[other if aligned else cue]
    rival_path = chain(edges, rival)
    if len(rival_path) != depth or edges[rival_path[-1]][1] == goal:
        raise ValueError("Expected one competing path to a different endpoint")
    # Use the same unrelated label in both members of a content comparison.
    replacement = ("lanterns", "pillows", "notebooks", "umbrellas")[pair % 4]
    trials = {}
    for name, order, changed in layouts(edges, gold[0], rival, replacement):
        lines = ["" if i is None else f"{i}. Anything labeled {changed[i][0]} also has the label {changed[i][1]}."
                 for i in order]
        target = "\n".join([f"Start: {start}. Goal: {goal}.", *lines, "Proof:"])
        src, dest, rendered = parse_graph(target)
        starts = {i for i, (a, _) in rendered.items() if a == src}
        paths = [chain(rendered, i) for i in starts]
        live = name != "removed" and not name.startswith("unrelated")
        if (rendered != changed or starts != ({gold[0], rival} if live else {gold[0]})
                or [p for p in paths if rendered[p[-1]][1] == dest] != [gold]
                or any(order[i-1] != i for i in gold + rival_path[1:])):
            raise ValueError(f"Invalid intervention for {pair}, {name}")
        key = dict(pair=pair, category=item[1], base_word=item[0], depth=depth, graph_seed=seed,
                   aligned=aligned, neutral=neutral, task="forced", condition=name,
                   cue=mapping[cue], other=mapping[other], gold=gold, rival=rival,
                   rival_path=rival_path, live=live,
                   offset=None if name == "removed" else order.index(rival)+1-gold[0])
        trials[name] = (dict(prompt=HEADER + "\n\n" + target, prefix=prefix_for("forced", gold)), key)
    return trials


def generate(seed):
    rng = random.Random(seed)
    batches = []
    for pair, item in enumerate(TEST):
        base_seed = rng.getrandbits(64)
        depth = 4 if pair % 2 == 0 else 6
        for aligned in FLAGS:
            content = [build_trials(pair, item, depth, base_seed, aligned, neutral) for neutral in FLAGS]
            for name in CONDITIONS:
                batch = [trials[name] for trials in content]
                if batch[0][1]["gold"] != batch[1][1]["gold"]:
                    raise ValueError("Content control changed the answer")
                rng.shuffle(batch)
                batches.append(batch)
    rng.shuffle(batches)
    prompts, keys = [], []
    for batch in batches:
        for prompt, key in batch:
            ident = f"e4_{len(prompts):04d}"
            prompts.append(dict(id=ident, **prompt))
            keys.append(dict(id=ident, **key))
    if len(prompts) != 2496 or len({p["prompt"] for p in prompts}) != len(prompts):
        raise ValueError("Expected 2,496 distinct puzzles")
    return prompts, keys


def prepare(folder, seed):
    prompts, keys = generate(seed)
    folder.mkdir(parents=True, exist_ok=True)
    write_rows(folder / "prompts.jsonl", prompts)
    write_rows(folder / "key.jsonl", keys)
    write_json(folder / "dataset.json", dict(stage=STAGE, graph_seed=seed, size=len(keys),
               prompts=digest(folder / "prompts.jsonl"), key=digest(folder / "key.jsonl")))
    print(f"Verified {len(keys)} inputs, {len(CONDITIONS)} conditions, in {folder}")


def score(key, reply):
    row = score_proof(key, reply)
    seq = row["sequence"] or []
    row["target_next"] = seq[1:2] == [key["rival"]]
    row["switch"] = key["live"] and row["target_next"]
    row["follow"] = row["switch"] and seq[2:3] == key["rival_path"][1:2]
    row["full_rival"] = row["switch"] and seq[1:1+key["depth"]] == key["rival_path"]
    return row


def load_scored(folder, out):
    sig = json.loads((out / "manifest.json").read_text())["signature"]
    meta = sig["dataset"]
    if (meta["stage"] != STAGE or meta["graph_seed"] != sig["config"]["graph_seed"]
            or meta["prompts"] != digest(folder / "prompts.jsonl")
            or meta["key"] != digest(folder / "key.jsonl")):
        raise ValueError("Experiment 04 data do not match the run manifest")
    keys = read_rows(folder / "key.jsonl")
    replies = {r["id"]: r for r in read_rows(out / "replies.jsonl")}
    if len(keys) != meta["size"] or set(replies) != {k["id"] for k in keys}:
        raise ValueError("Incomplete run or mismatched reply IDs")
    return [score(k, replies[k["id"]]) for k in keys]


def estimate(by_category):
    values = [mean(by_category[k]) for k in sorted(by_category)]
    if len(values) != 16 or len({len(v) for v in by_category.values()}) != 1:
        raise ValueError("Expected 16 balanced base categories")
    return dict(estimate=mean(values), interval95=interval(values))


def summarize(rows):
    groups = defaultdict(dict)
    for r in rows:
        key = r["pair"], r["aligned"], r["neutral"]
        if r["condition"] in groups[key]:
            raise ValueError("Duplicate design cell")
        groups[key][r["condition"]] = r
    if (set(groups) != set(product(range(len(TEST)), FLAGS, FLAGS))
            or any(set(g) != set(CONDITIONS) for g in groups.values())):
        raise ValueError("Incomplete experiment 04 design")
    for (pair, aligned, _), group in groups.items():
        ref = groups[pair, aligned, False]["baseline"]
        if any(any(r[k] != ref[k] for k in ("category", "gold", "rival_path", "prefix"))
               for r in group.values()):
            raise ValueError("Mismatched graph or prefix")

    cells = []
    metrics = ("correct", "next_ok", "target_next", "switch", "follow", "full_rival", "invalid", "hit_limit")
    for name in CONDITIONS:
        cell = [g[name] for g in groups.values()]
        cells.append(dict(condition=name, n=len(cell), live=cell[0]["live"],
                          **{k: sum(int(r[k]) for r in cell) for k in metrics}))

    def movement(g, metric, kind, distance):
        return (int(g[f"{kind}_after_{distance}"][metric]) -
                int(g[f"{kind}_before_{distance}"][metric]))

    def average_move(g, metric, kind):
        return mean(movement(g, metric, kind, d) for d in DISTANCES)

    def paired(label, fn):
        effects = {}
        for metric in ("target_next", "correct"):
            cats = defaultdict(list)
            for g in groups.values():
                cats[g["baseline"]["category"]].append(fn(g, metric))
            effects[metric] = estimate(cats)
        return dict(label=label, **effects)

    effects = [
        paired("Rival after minus before", lambda g, m: average_move(g, m, "rival")),
        paired("Unrelated after minus before", lambda g, m: average_move(g, m, "unrelated")),
        paired("Rival movement minus unrelated movement", lambda g, m:
               average_move(g, m, "rival") - average_move(g, m, "unrelated")),
        paired("Rival after minus before, near", lambda g, m: movement(g, m, "rival", "near")),
        paired("Rival after minus before, far", lambda g, m: movement(g, m, "rival", "far")),
        paired("Rival movement, far minus near", lambda g, m:
               movement(g, m, "rival", "far") - movement(g, m, "rival", "near")),
        paired("Removed minus baseline", lambda g, m: g["removed"][m] - g["baseline"][m]),
        paired("Unrelated minus baseline", lambda g, m: g["unrelated"][m] - g["baseline"][m]),
        paired("Unrelated swaps minus baseline", lambda g, m:
               mean(g["swap_" + d][m] for d in DISTANCES) - g["baseline"][m]),
    ]
    content = []
    for aligned in FLAGS:
        for side in ("before", "after"):
            entry = dict(aligned=aligned, side=side)
            for metric in ("switch", "correct"):
                cats = defaultdict(list)
                for pair, (word, category) in enumerate(TEST):
                    semantic, control = [groups[pair, aligned, neutral] for neutral in FLAGS]
                    names = [f"rival_{side}_{d}" for d in DISTANCES]
                    cats[category].append(mean(semantic[n][metric] - control[n][metric] for n in names))
                entry[metric] = estimate(cats)
            content.append(entry)
    return dict(cells=cells, effects=effects, content=content)


def render(summary):
    def pp(effect):
        low, high = effect["interval95"]
        return f"{100*effect['estimate']:+.1f} [{100*low:+.1f}, {100*high:+.1f}]"

    lines = ["# Experiment 04 · Moving the competing rule", "",
             "All trials start with the correct ID supplied. Near and far mean one and four rule slots away.",
             "Target is the original competing ID. On unrelated trials it starts elsewhere. On removed trials it is absent.",
             "Follow counts immediate switches followed by the next rule of that branch. A dash means no live competitor.", "",
             "| Condition | N | Exact | Correct next | Target next | Follow / switches | Full rival chain | Format errors | Capped |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for c in summary["cells"]:
        n = c["n"]
        rates = " | ".join(f"{c[k]}/{n} ({c[k]/n:.1%})" for k in ("correct", "next_ok", "target_next"))
        follow = f"{c['follow']}/{c['switch']}" if c["switch"] else "—"
        full = c["full_rival"] if c["live"] else "—"
        lines.append(f"| {c['condition']} | {n} | {rates} | {follow} | {full} | {c['invalid']} | {c['hit_limit']} |")
    lines += ["", "## Matched contrasts", "",
              "Percentage points with exploratory 95% intervals from 5,000 category bootstrap draws.",
              "Movement means after minus before the fixed correct rule, averaged over both distances unless specified.", "",
              "| Contrast | Target next | Exact proof |", "|---|---:|---:|"]
    for e in summary["effects"]:
        lines.append(f"| {e['label']} | {pp(e['target_next'])} | {pp(e['correct'])} |")
    lines += ["", "## Semantic minus control with a live competitor", "",
              "Both distances pooled. Aligned means the supplied rule leads to the familiar category.", "",
              "| Familiar path | Rival position | Switch | Exact proof |", "|---|---|---:|---:|"]
    for e in summary["content"]:
        label = "Aligned" if e["aligned"] else "Exception"
        lines.append(f"| {label} | {e['side']} | {pp(e['switch'])} | {pp(e['correct'])} |")
    return "\n".join(lines) + "\n"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/qwen35_4b_exp04.yaml"))
    cli.add_argument("--data", type=Path, default=Path("build/experiment04"))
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
