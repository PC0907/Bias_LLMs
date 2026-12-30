"""Reproduce the tracked Experiment 04 run and summarize paired layout changes."""
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean
import tempfile

from . import experiment04 as exp
from .io import digest, read_rows


def verified_rows(data, out):
    rows = exp.load_scored(data, out)
    summary = exp.summarize(rows)
    if (rows != read_rows(out / "scored.jsonl") or
            summary != json.loads((out / "summary.json").read_text()) or
            exp.render(summary) != (out / "report.md").read_text()):
        raise ValueError("Saved scores or primary report differ from re-scored replies")
    prompts = {p["id"]: p for p in read_rows(data / "prompts.jsonl")}
    for r in rows:
        p = prompts[r["id"]]
        text = p["prompt"].split("\n\n", 1)[1]
        _, goal, edges = exp.parse_graph(text)
        positions = {int(line.split(".", 1)[0]): pos
                     for pos, line in enumerate(text.splitlines()[1:-1], 1) if line}
        first, second = r["gold"][:2]
        if (p["prefix"] != r["prefix"] or exp.chain(edges, first) != r["gold"]
                or edges[r["gold"][-1]][1] != goal):
            raise ValueError(f"Bad proof or prefix for {r['id']}")
        r["next_later"] = positions[second] > positions[first]
        if positions[second] != second or positions[first] != first:
            raise ValueError("Unexpected change to correct rule positions")
        if r["switch"] and exp.chain(edges, r["rival"]) != r["rival_path"]:
            raise ValueError(f"Rival chain mismatch for {r['id']}")
    return rows


def match(rows):
    groups = defaultdict(dict)
    for r in rows:
        if r["condition"].startswith("rival_"):
            _, side, distance = r["condition"].split("_")
            unit = r["pair"], r["aligned"], r["neutral"]
            if (side, distance) in groups[unit]:
                raise ValueError("Duplicate intervention")
            groups[unit][side, distance] = r
    if len(groups) != 192 or any(len(g) != 4 for g in groups.values()):
        raise ValueError("Incomplete intervention grid")
    pairs = [(g["before", d], g["after", d]) for g in groups.values() for d in exp.DISTANCES]
    for a, b in pairs:
        if a["offset"] != -b["offset"] or any(a[k] != b[k] for k in
                ("gold", "rival_path", "prefix", "next_later")):
            raise ValueError("Unmatched order change")
    return pairs, [(g["after", "near"], g["after", "far"]) for g in groups.values()]


def outcome(row):
    if row["correct"]:
        return "Exact"
    if row["switch"]:
        return "Switch"
    return "Other"


def counts(pairs, metric):
    return [sum(r[metric] for r in col) for col in zip(*pairs)]


def rate(n, total):
    return f"{n}/{total} ({n/total:.1%})"


def paired_line(label, pairs):
    values = [rate(n, len(pairs)) for metric in ("switch", "correct") for n in counts(pairs, metric)]
    return "| " + " | ".join([label, *values]) + " |"


def render(rows):
    pairs, distances = match(rows)
    table = Counter((outcome(a), outcome(b)) for a, b in pairs)
    lines = ["# Experiment 04 · Matched reply analysis", "",
             "Exploratory analysis of Qwen3.5-4B. Each row pair fixes the graph, downstream swap, starting word,",
             "numeric IDs, supplied prefix and distance. Moving the rival exchanges its position with an off-path rule.",
             "The 384 comparisons reuse 48 graphs and 16 categories. All outcomes retain malformed or capped replies.", "",
             "## Moving the competitor from before to after the supplied rule", "",
             "| Subset | Switch before | Switch after | Exact before | Exact after |",
             "|---|---:|---:|---:|---:|", paired_line("All", pairs)]
    for label, test in (
            ("Four steps", lambda r: r["depth"] == 4),
            ("Six steps", lambda r: r["depth"] == 6),
            ("Semantic", lambda r: not r["neutral"]),
            ("Control", lambda r: r["neutral"]),
            ("Smaller rival ID", lambda r: r["rival"] < r["gold"][0]),
            ("Larger rival ID", lambda r: r["rival"] > r["gold"][0]),
            ("Correct next rule earlier", lambda r: not r["next_later"]),
            ("Correct next rule later", lambda r: r["next_later"])):
        lines.append(paired_line(label, [(a, b) for a, b in pairs if test(a)]))
    clean = [(a, b) for a, b in pairs if not any(r["hit_limit"] or r["invalid"] for r in (a, b))]
    lines.append(paired_line("Neither capped nor malformed", clean))
    lines += ["", "### Paired transitions", "",
              "Switch means the first generated ID after the supplied prefix is the competing start.",
              "Other includes all remaining failures. Rows are before outcomes and columns are after outcomes.", "",
              "| Before | After exact | After switch | After other |", "|---|---:|---:|---:|"]
    states = ("Exact", "Switch", "Other")
    for a in states:
        lines.append(f"| {a} | " + " | ".join(str(table[a, b]) for b in states) + " |")
    lines += ["", "### Consistency across graphs and categories", ""]
    for key in ("pair", "category"):
        for metric in ("switch", "correct"):
            change = Counter()
            for a, b in pairs:
                change[a[key]] += int(b[metric]) - int(a[metric])
            values = list(change.values())
            label = "Switching" if metric == "switch" else "Exact accuracy"
            unit = "graphs" if key == "pair" else "categories"
            lines.append(f"- {label} across {len(values)} {unit} — {sum(v>0 for v in values)} increased, "
                         f"{values.count(0)} tied, {sum(v<0 for v in values)} decreased.")
    lines += ["", "| Category | Switch before | Switch after | Exact before | Exact after |",
              "|---|---:|---:|---:|---:|"]
    for cat in sorted({a["category"] for a, b in pairs}):
        lines.append(paired_line(cat, [(a, b) for a, b in pairs if a["category"] == cat]))

    repeat = Counter((a["switch"], b["switch"]) for a, b in distances)
    lines += ["", "## Repeatability at one versus four slots", "",
              f"With the competitor after the supplied rule, {repeat[True, True]} cases switched at both distances, "
              f"{repeat[True, False]} only near, {repeat[False, True]} only far and {repeat[False, False]} at neither distance. "
              "Each case fixes graph, alignment and content. These are measurements on the same puzzles.", "",
              "## Where the sequence breaks", ""]
    for label, group in zip(("Before", "After"), zip(*pairs)):
        valid = [r for r in group if r["next_ok"]]
        lines.append(f"- {label} — {rate(sum(r['correct'] for r in valid), len(valid))} completed among responses "
                     "with the correct next ID." if valid else f"- {label} — No correct next IDs.")
    switched = [r for r in rows if r["switch"]]
    full = [r for r in switched if r["full_rival"]]
    stops = sum(len(r["sequence"]) == 1 + r["depth"] for r in full)
    lines += ["", "These conditional rates select different outputs and cannot establish mediation.", "",
              f"Across all live-competitor layouts, {sum(r['follow'] for r in switched)} of {len(switched)} immediate "
              f"switches then followed the competing branch. {len(full)} traversed that full chain and {stops} stopped "
              "there. A full chain can be followed by extra IDs. The initial jump invalidates the proof.", "",
              "## Exploratory next-rule comparison", ""]
    change = defaultdict(lambda: defaultdict(list))
    for a, b in pairs:
        change[a["pair"]][a["next_later"]].append(int(b["switch"]) - int(a["switch"]))
    mixed = [mean(g[True]) - mean(g[False]) for g in change.values() if len(g) == 2]
    lines += [f"On {len(mixed)} graphs the next rule appeared on different sides of the supplied start across downstream variants. "
              f"The movement effect on switching was larger with a later next rule on {sum(v>0 for v in mixed)} graphs, "
              f"tied on {mixed.count(0)} and smaller on {sum(v<0 for v in mixed)}.", "",
              "The next rule stayed on the line equal to its ID. Its position and number are therefore confounded, "
              "and changing downstream variants also changes the correct branch. A new randomized layout test is needed."]
    return "\n".join(lines) + "\n"


def main():
    out = Path("runs/qwen35_4b/experiment04")
    sig = json.loads((out / "manifest.json").read_text())["signature"]
    if sig["runner"] != digest(Path(__file__).with_name("run.py")):
        raise ValueError("Run this audit with the inference runner revision recorded in the manifest")
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        # Rebuild in isolation to keep existing model inputs unchanged.
        exp.prepare(folder, sig["config"]["graph_seed"])
        report = render(verified_rows(folder, out))
    Path("docs/experiment_04_results.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
