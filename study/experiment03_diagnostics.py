"""Post-hoc order contrasts and competing-start checks on experiment 03 replies."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re
from statistics import mean

from .experiment03 import TASKS, load_scored, summarize
from .io import parse_proof, read_rows
from .report import interval, load


def contrast(group, metric, semantic_interaction=False):
    """Second minus first within graph and ID assignment, clustered by base category."""
    layouts = defaultdict(dict)
    for r in group:
        cell = (r["pair"], r["cue_low"], r["aligned"], r["task"])
        correct_early = r["cue_first"] == r["aligned"]
        values = layouts[cell]
        if (correct_early, r["neutral"]) in values:
            raise ValueError(f"Duplicate layout for {cell}")
        values[correct_early, r["neutral"]] = int(r[metric])
    categories = {}
    for r in group:
        categories[r["pair"]] = r["category"]
    clusters = defaultdict(list)
    for cell, values in layouts.items():
        if len(values) != 4:
            raise ValueError(f"Missing layout for {cell}")
        semantic = values[False, False] - values[True, False]
        control = values[False, True] - values[True, True]
        change = semantic - control if semantic_interaction else (semantic + control) / 2
        clusters[categories[cell[0]]].append(change)
    means = [mean(clusters[c]) for c in sorted(clusters)]
    lo, hi = interval(means)
    return f"{100*mean(means):+.1f} [{100*lo:+.1f}, {100*hi:+.1f}]"


def annotate(r):
    # A parsed forced sequence contains the supplied first rule in slot zero.
    seq = r["sequence"]
    rival = r["other"] if r["aligned"] else r["cue"]
    restart = bool(seq and seq[:2] == [r["gold"][0], rival])
    return dict(r, restart=restart, extra_then_gold=seq == [rival, *r["gold"]])


def paired_results(rows):
    lines = ["## Matched order changes", "",
             "First and second refer to the displayed position of the correct starting rule among the two starts.",
             "Both content conditions, swap directions and ID assignments are included.", "",
             "| Outcome | First | Second | Change and 95% interval |",
             "|---|---:|---:|---:|"]
    for task, metric, name in (
            ("choice", "correct", "Choose the correct start"),
            ("free", "correct", "Generate an exact proof"),
            ("forced", "correct", "Complete an exact proof"),
            ("forced", "next_ok", "Generate the correct rule after the supplied start"),
            ("forced", "restart", "Generate the competing start immediately")):
        group = [r for r in rows if r["task"] == task]
        cells = [sum(r[metric] for r in group if (r["aligned"] == r["cue_first"]) == early)
                 for early in (True, False)]
        n = len(group) // 2
        lines.append(f"| {name} | {cells[0]}/{n} ({cells[0]/n:.1%}) | {cells[1]}/{n} ({cells[1]/n:.1%}) "
                     f"| {contrast(group, metric)} |")

    forced = [r for r in rows if r["task"] == "forced"]
    by_layout = defaultdict(dict)
    for r in forced:
        key = r["pair"], r["aligned"], r["cue_low"], r["neutral"]
        by_layout[key][r["aligned"] == r["cue_first"]] = r
    transitions = Counter()
    graph_change = Counter()
    for layouts in by_layout.values():
        a, b = layouts[True], layouts[False]
        if a["gold"] != b["gold"] or a["prefix"] != b["prefix"]:
            raise ValueError("A display swap changed the forced answer or prefix")
        graph_change[a["pair"]] += int(b["correct"]) - int(a["correct"])
        def outcome(r):
            return "exact" if r["correct"] else "rival" if r["restart"] else "other"
        transitions[outcome(a), outcome(b)] += 1
    lines += ["", "### Same graph, same numeric IDs, same assistant prefix", "",
              "Each cell counts paired forced continuations. Rows give the result with the correct rule earlier,",
              "columns give the result with it later. Rival means the competing starting rule was emitted immediately.", "",
              "| Earlier layout | Later exact | Later rival | Later other failure |", "|---|---:|---:|---:|"]
    for status in ("exact", "rival", "other"):
        counts = [str(transitions[status, b]) for b in ("exact", "rival", "other")]
        lines.append(f"| {status.capitalize()} | " + " | ".join(counts) + " |")
    changes = list(graph_change.values())
    lines += ["", f"Across {len(changes)} base graphs, moving the correct start later improved the number of exact "
              f"continuations on {sum(v>0 for v in changes)}, left {changes.count(0)} tied and reduced it on "
              f"{sum(v<0 for v in changes)}. These are exploratory repeated comparisons.", "",
              "### Does familiarity reduce immediate switches after a supplied start?", "",
              "Differences below are semantic minus control in percentage points.", "",
              "| Subset | Semantic | Control | Difference and 95% interval |", "|---|---:|---:|---:|"]
    for label, aligned in (("All", None), ("Aligned", True), ("Exception", False)):
        group = [r for r in forced if aligned is None or r["aligned"] == aligned]
        cats = defaultdict(list)
        for r in group:
            cats[r["category"]].append((-2 if r["neutral"] else 2) * r["restart"])
        values = [mean(cats[k]) for k in sorted(cats)]
        lo, hi = interval(values)
        n = len(group) // 2
        s, c = [sum(r["restart"] for r in group if r["neutral"] == neutral) for neutral in (False, True)]
        lines.append(f"| {label} | {s}/{n} | {c}/{n} | {100*mean(values):+.1f} [{100*lo:+.1f}, {100*hi:+.1f}] |")
    return lines


def trace_second_start(prompt, r):
    """Count connected rules from the second starting ID, even if extra IDs follow."""
    seq = parse_proof(r.get("prefix", "") + r["response"]) or []
    if set(seq[:2]) != {r["cue"], r["other"]}:
        return None
    target = prompt.split("\n\n")[-1]
    edges = {int(i): (a, b) for i, a, b in re.findall(
        r"^(\d+)\. Anything labeled (.+) also has the label (.+)\.$", target, re.M)}
    if len(edges) != 4*r["depth"] or edges[seq[0]][0] != edges[seq[1]][0]:
        raise ValueError(f"Unexpected graph at {r['id']}")
    connected = 1
    for i, j in zip(seq[1:], seq[2:]):
        if j not in edges or edges[i][1] != edges[j][0]:
            break
        connected += 1
    return connected, len(seq) - 1


def trace_report(data, run, rows):
    lines = ["## What follows two competing starts?", "",
             "For a response beginning with both legal starts, trace the chain from the second ID through the printed rules.",
             "A full chain may reach the wrong endpoint. An invalid jump between the two starts always fails strict scoring.",
             "Earlier experiments reuse prompts or graphs and are shown separately.", "",
             "| Run | Responses | Both starts | Next ID follows second | Full chain from second | Full chain and stops |",
             "|---|---:|---:|---:|---:|---:|"]
    groups = []
    for stage in ("zero", "pilot", "order"):
        folder, out = data.parent / stage, run.parent / stage
        if (folder / "key.jsonl").exists() and (out / "replies.jsonl").exists():
            groups.append((stage, folder, load(folder, out)[1]))
    for task in ("free", "forced"):
        groups.append((f"Experiment 03 {task}", data, [r for r in rows if r["task"] == task]))
    for label, folder, group in groups:
        prompts = {p["id"]: p["prompt"] for p in read_rows(folder / "prompts.jsonl")}
        counts = Counter()
        for r in group:
            result = trace_second_start(prompts[r["id"]], r)
            if result is None:
                continue
            connected, length = result
            counts["both"] += 1
            counts["follows"] += connected >= 2
            counts["full"] += connected == r["depth"]
            counts["stops"] += connected == r["depth"] == length
        lines.append(f"| {label} | {len(group)} | {counts['both']} | {counts['follows']} | "
                     f"{counts['full']} | {counts['stops']} |")
    return "\n".join(lines)


def render(rows):
    summarize(rows)  # Reject missing cells, duplicates or mismatched solutions.
    rows = [annotate(r) for r in rows]
    lines = ["# Experiment 03 · Position of the correct rule", "",
             "Exploratory analysis after viewing aggregate results. Order refers to the correct rule among the two legal starts.",
             "Order changes are second minus first in percentage points, paired within the same graph and numeric assignment.",
             "Intervals use 5,000 draws over 16 categories. The main rates keep malformed and capped replies in the denominator.", "",
             *paired_results(rows), "", "## Results by alignment", "",
             "| Familiar path | Task | First, semantic | First, control | Second, semantic | Second, control | Pooled change | Change in semantic advantage |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for aligned, label in ((True, "Aligned"), (False, "Exception")):
        for task in TASKS:
            group = [r for r in rows if r["task"] == task and r["aligned"] == aligned]
            cells = []
            for early in (True, False):
                for neutral in (False, True):
                    cell = [r for r in group if (r["cue_first"] == aligned) == early and r["neutral"] == neutral]
                    cells.append(f"{sum(r['correct'] for r in cell)}/{len(cell)}")
            lines.append(f"| {label} | {task} | " + " | ".join(cells) +
                         f" | {contrast(group, 'correct')} | {contrast(group, 'correct', True)} |")

    lines += ["", "## What follows the supplied rule?", "",
              "Each row pools semantic and control trials. The competing rule starts at the original node, so emitting it immediately",
              "after the supplied rule breaks the chain. Other failures at this step include unparseable replies.", "",
              "| Familiar path | Correct rule | N | Exact | Correct next ID | Competing ID next | Other next-step failures | Malformed | Capped |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for aligned, label in ((True, "Aligned"), (False, "Exception")):
        forced = [r for r in rows if r["task"] == "forced" and r["aligned"] == aligned]
        for early in (True, False):
            cell = [r for r in forced if (r["cue_first"] == aligned) == early]
            exact, right, rival, bad, capped = (sum(r[k] for r in cell)
                                               for k in ("correct", "next_ok", "restart", "invalid", "hit_limit"))
            lines.append(f"| {label} | {'First' if early else 'Second'} | {len(cell)} | {exact} | {right} | "
                         f"{rival} | {len(cell)-right-rival} | {bad} | {capped} |")
    lines += ["", "## Competing ID immediately after the supplied rule", "",
              "Second minus first, split by the numeric ID of the correct start. A negative change means more restarts when the correct rule appeared first.", ""]
    for aligned, label in ((True, "Aligned"), (False, "Exception")):
        for lower in (True, False):
            cell = [r for r in rows if r["task"] == "forced" and r["aligned"] == aligned
                    and (r["cue_low"] == aligned) == lower]
            lines.append(f"- {label}, correct ID {'lower' if lower else 'higher'} — {contrast(cell, 'restart')}")
    lines += ["", "## Free proofs with one extra starting rule", "",
              "These are strict failures. The output is the competing start followed by the entire gold sequence.", ""]
    for neutral in (False, True):
        group = [r for r in rows if r["task"] == "free" and r["neutral"] == neutral]
        lines.append(f"- {'Control' if neutral else 'Semantic'} — {sum(r['extra_then_gold'] for r in group)}/{len(group)}")
    return "\n".join(lines)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("build/experiment03"))
    cli.add_argument("--run", type=Path, default=Path("runs/qwen35_4b/experiment03"))
    args = cli.parse_args()
    rows = load_scored(args.data, args.run)
    print(render(rows))
    print()
    print(trace_report(args.data, args.run, rows))
