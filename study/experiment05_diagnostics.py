"""Re-score Experiment 05 in isolation and audit paired layout and word effects."""
import argparse
from collections import Counter, defaultdict
import contextlib
import io
import json
from pathlib import Path
import shutil
from statistics import mean
import tempfile

from . import experiment05 as exp
from .io import digest, read_rows


def difference(a, b):
    """Allow only tiny floating-point differences between scoring platforms."""
    if type(a) is type(b):
        if isinstance(a, dict) and a.keys() == b.keys():
            return max((difference(a[k], b[k]) for k in a), default=0.)
        if isinstance(a, list) and len(a) == len(b):
            return max((difference(x, y) for x, y in zip(a, b)), default=0.)
        if isinstance(a, float) and abs(a - b) <= 1e-12:
            return abs(a - b)
        if a == b:
            return 0.
    raise ValueError("Recomputed results disagree with stored results")


def verified_rows(out):
    sig = json.loads((out / "manifest.json").read_text())["signature"]
    for field, name in (("runner", "next_rule.py"), ("generation", "run.py")):
        if digest(Path(__file__).with_name(name)) != sig[field]:
            raise ValueError(f"{name} differs from the inference revision")
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for name in ("manifest.json", "replies.jsonl"):
            shutil.copyfile(out / name, folder / name)
        exp.prepare(folder, sig["config"]["graph_seed"])
        with contextlib.redirect_stdout(io.StringIO()):
            exp.report(folder, folder)
        if (folder / "report.md").read_bytes() != (out / "report.md").read_bytes():
            raise ValueError("Primary report differs")
        rows = read_rows(folder / "scored.jsonl")
        err = max(difference(rows, read_rows(out / "scored.jsonl")),
                  difference(*(json.loads((d / "summary.json").read_text()) for d in (folder, out))))
        print(f"Primary report matched exactly. Maximum absolute numeric difference {err:.3g}")
        replies = read_rows(folder / "replies.jsonl")
        prompts = read_rows(folder / "prompts.jsonl")
        for i, (row, reply, prompt) in enumerate(zip(rows, replies, prompts, strict=True)):
            if row["prefix"] != prompt["prefix"] or row["id"] != prompt["id"]:
                raise ValueError("Assistant prefix or ID mismatch")
            row["tokens"] = reply["input_tokens"]
            row["part"] = i // (len(rows) // sig["parts"])
    return rows


def matched_words(rows):
    groups = defaultdict(dict)
    for r in rows:
        key = tuple(r[k] for k in ("pair", "aligned", "live", "dr", "dn"))
        if r["neutral"] in groups[key]:
            raise ValueError("Duplicate word condition")
        groups[key][r["neutral"]] = r
    pairs = []
    for g in groups.values():
        if len(g) != 2:
            raise ValueError("Missing word condition")
        a, b = g[False], g[True]
        if any(a[k] != b[k] for k in ("gold", "rival_path", "prefix", "center", "category", "part")):
            raise ValueError("Unmatched semantic and permuted replies")
        pairs.append((a, b))
    return pairs


def quartets(rows):
    """Group live replies by graph, variant, wording and distance assignment."""
    blocks = defaultdict(dict)
    for r in rows:
        if r["live"]:
            key = r["pair"], r["aligned"], r["neutral"], abs(r["dr"])
            side = r["dr"] > 0, r["dn"] > 0
            if side in blocks[key]:
                raise ValueError("Duplicate placement")
            blocks[key][side] = r
    if not blocks or any(len(b) != 4 for b in blocks.values()):
        raise ValueError("Missing placement")
    return list(blocks.values())


def interaction(q, metric):
    return ((q[True, True][metric] - q[False, True][metric])
            - (q[True, False][metric] - q[False, False][metric]))


def word_effect(pairs, metric, *contrasts):
    """Compute signed factorial contrasts inside each category before resampling."""
    cats = defaultdict(list)
    balance = defaultdict(Counter)
    for a, b in pairs:
        levels = tuple(a["dn"] < 0 if factor == "earlier" else a[factor] for factor in contrasts)
        balance[a["category"]][levels] += 1
        sign = (-1)**levels.count(False)
        cats[a["category"]].append(sign * (a[metric] - b[metric]) * 2**len(contrasts))
    if any(len(counts) != 2**len(contrasts) or len(set(counts.values())) != 1
           for counts in balance.values()):
        raise ValueError("Unbalanced contrast within a category")
    return exp.estimate(cats)


def split(pairs, **conditions):
    return [(a, b) for a, b in pairs if all(
        (a["dn"] < 0 if key == "earlier" else a[key]) == val for key, val in conditions.items())]


def pp(x):
    return f"{100*x:+.2f}" if abs(x) > 1e-12 else "0.00"


def interval(e):
    lo, hi = e["interval95"]
    return f"{pp(e['estimate'])} [{pp(lo)}, {pp(hi)}]"


def semantic_contrasts(pairs):
    live = split(pairs, live=True)
    early, late = (split(live, earlier=v) for v in (True, False))
    return [
        ("All live", live, ()),
        ("N before S", early, ()),
        ("N after S", late, ()),
        ("Before minus after", live, ("earlier",)),
        ("Aligned minus exception, all", live, ("aligned",)),
        ("Aligned minus exception, N before S", early, ("aligned",)),
        ("Aligned minus exception, N after S", late, ("aligned",)),
        ("Alignment difference before minus after", live, ("aligned", "earlier")),
        ("Unrelated, before minus after", split(pairs, live=False), ("earlier",)),
        ("Live minus unrelated, before minus after", pairs, ("live", "earlier")),
    ]


def render(rows):
    blocks = quartets(rows)
    pairs = matched_words(rows)
    live = split(pairs, live=True)
    lines = ["# Experiment 05 · Matched reply analysis", "",
             "Qwen3.5-4B received the first correct rule S. N continues the proof. R starts another path "
             "from the original source. Before and after refer to printed positions relative to S.", "",
             "The [primary report](../runs/qwen35_4b/experiment05/report.md) was regenerated from 3,072 raw replies. "
             "These reuse 48 graphs across 16 base categories. The additional comparisons below are exploratory. "
             "All rates include capped and malformed replies unless specified.", "",
             "## Does the planned order interaction replicate across subsets?", "",
             "Each quartet fixes the graph, downstream variant, wording, numeric IDs and absolute distances. "
             "Subtract the effect of moving R after S with N earlier from its effect with N later. "
             "Positive switching values indicate greater disruption when N appears later. All differences are percentage points.", "",
             "| Live subset | Quartets | Switch | P(R) | Exact |",
             "|---|---:|---:|---:|---:|"]

    def add_group(label, group):
        vals = [pp(mean(interaction(q, m) for q in group)) for m in ("switch", "p_rival", "correct")]
        lines.append(f"| {label} | {len(group)} | " + " | ".join(vals) + " |")

    add_group("All", blocks)
    for key, labels in (("depth", {4: "Four steps", 6: "Six steps"}),
                        ("digits", {1: "One-digit IDs", 2: "Two-digit IDs"}),
                        ("numeric_order", {v: f"Ascending IDs {v}" for v in exp.ORDERS})):
        for v, label in labels.items():
            add_group(label, [q for q in blocks if q[True, True][key] == v])
    for d in (1, 4):
        add_group(f"Distance in slots, R = {d} and N = {5-d}", [q for q in blocks if q[True, True]["dr"] == d])
    add_group("No invalid or capped replies", [q for q in blocks if not any(
        r["invalid"] or r["hit_limit"] for r in q.values())])
    add_group("Excluding part 0", [q for q in blocks if all(r["part"] != 0 for r in q.values())])
    lines += ["", "The last check removes entire quartets touching the first array part, completed before later GPU errors. "
              "It preserves matching but reduces coverage. Subsets overlap. Numeric rankings vary across blocks. "
              "Moving R closer also moves N farther away.", "",
              "| Unit | Measure | Positive | Zero | Negative |", "|---|---|---:|---:|---:|"]
    for key, unit in (("pair", "Graph"), ("category", "Category")):
        for metric, label in (("switch","Switch"), ("p_rival","P(R)"), ("correct","Exact")):
            grouped = defaultdict(list)
            for q in blocks:
                grouped[q[True, True][key]].append(interaction(q, metric))
            vals = [mean(g) for g in grouped.values()]
            lines.append(f"| {unit} | {label} | {sum(v>0 for v in vals)} | {vals.count(0)} | {sum(v<0 for v in vals)} |")

    lines += ["", "## What changes with the starting word?", "",
              "Each pair changes the starting word while keeping the proof, prefix, IDs and layout fixed. "
              "Aligned means the familiar association supports S. In exceptions it supports R. "
              "Rows pool both distances. The six display orders have different numbers of placements.", "",
              "| Live subset | Pairs | Switch semantic | Switch control | Exact semantic | Exact control | Exact gains | Exact losses |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]

    def add_pair(label, group):
        rates = [f"{sum(r[m] for r in col)/len(group):.1%}" for m in ("switch","correct") for col in zip(*group)]
        gains = sum(a["correct"] and not b["correct"] for a,b in group)
        losses = sum(b["correct"] and not a["correct"] for a,b in group)
        lines.append(" | ".join([f"| {label}", str(len(group)), *rates, str(gains), f"{losses} |"]))

    add_pair("All", live)
    for side, label in ((True, "N before S"), (False, "N after S")):
        sub = split(live, earlier=side)
        add_pair(label, sub)
        for v, name in ((True, "aligned"), (False, "exception")):
            add_pair(f"{label}, {name}", split(sub, aligned=v))
        for d in (4, 6):
            add_pair(f"{label}, {d} steps", split(sub, depth=d))
        for lower, rank in ((True, "lower"), (False, "higher")):
            add_pair(f"{label}, N ID {rank} than S", [(a,b) for a,b in sub
                                                     if (a["gold"][1] < a["gold"][0]) == lower])
        add_pair(f"{label}, equal input tokens", [(a,b) for a,b in sub if a["tokens"] == b["tokens"]])
    for order in exp.ORDERS:
        add_pair(order, split(live, order=order))
    lines += ["", "Gains count pairs solved only with the semantic word and losses count the reverse. "
              "Matching input lengths restricts the vocabulary and leaves other word properties uncontrolled.", "",
              "### Direct paired comparisons", "",
              "Each cell reports semantic minus permuted control or a difference of those effects, in percentage points. "
              "Intervals use 5,000 paired bootstrap draws over 16 categories, without multiplicity adjustment. "
              "R denotes the first generated ID matching R, including unrelated trials where it cannot start a valid path. "
              "P(R) normalizes over the listed ID strings.", "",
              "| Subset or contrast | R | P(R) | Exact |", "|---|---:|---:|---:|"]
    for label, group, factors in semantic_contrasts(pairs):
        vals = [interval(word_effect(group, m, *factors)) for m in ("target_next", "p_rival", "correct")]
        lines.append(f"| {label} | " + " | ".join(vals) + " |")
    lines += ["", "Alignment changes the downstream graph and the assigned layout block. "
              "The unrelated manipulation changes source matching and logical applicability together.", "",
              "### Semantic effects by category", "",
              "| Base category | Switch, N before | Switch, N after | Exact, N before | Exact, N after |",
              "|---|---:|---:|---:|---:|"]
    for cat in sorted({a["category"] for a,b in live}):
        vals = [pp(mean(a[m]-b[m] for a,b in split(live, category=cat, earlier=side)))
                for m in ("switch", "correct") for side in (True, False)]
        lines.append(f"| {cat} | " + " | ".join(vals) + " |")
    lines += ["", "## What follows the first generated ID?", ""]
    for flag, label in ((True, "Live"), (False, "Unrelated")):
        chosen = [r for r in rows if r["live"] == flag and r["next_ok"]]
        n = sum(r["correct"] for r in chosen)
        lines.append(f"- {label} — {n}/{len(chosen)} ({n/len(chosen):.1%}) completed exactly among replies starting with N.")
    switched = [r for r in rows if r["switch"]]
    full = [r for r in switched if r["full_rival"]]
    stops = sum(len(r["sequence"]) == 1+r["depth"] for r in full)
    lines += ["", f"Of {len(switched)} live switches, {sum(r['follow'] for r in switched)} continued one step along "
              f"the rival path, {len(full)} traversed that full path and {stops} stopped there. "
              "The initial jump invalidates the proof. Conditioning on the generated ID selects different replies "
              "and cannot establish a causal mechanism.", ""]
    return "\n".join(lines)


def previous_check():
    """Descriptive check on the four movement conditions from Experiment 04."""
    earlier = read_rows(exp.OUT.parent / "experiment04/scored.jsonl")
    lines = ["", "## Retrospective check on Experiment 04", "",
             "The four live rival movements in the [previous audit](experiment_04_results.md) "
             "kept S and N at positions equal to their numeric IDs. N position therefore varies "
             "between puzzle variants and cannot be separated from ID order. These data offer "
             "a check on generality under another layout design.", "",
             "| Position | Word condition | Switches | Exact |",
             "|---|---|---:|---:|"]
    for before, side in ((True, "N before S"), (False, "N after S")):
        for neutral, word in ((False, "Semantic"), (True, "Control")):
            g = [r for r in earlier if r["condition"].startswith("rival_") and r["neutral"] == neutral
                 and (r["gold"][1] < r["gold"][0]) == before]
            counts = [f"{sum(r[m] for r in g)}/{len(g)}" for m in ("switch", "correct")]
            lines.append(f"| {side} | {word} | {counts[0]} | {counts[1]} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures", action="store_true", help="Also render figures with Matplotlib")
    args = parser.parse_args()
    rows = verified_rows(exp.OUT)
    path = Path("docs/experiment_05_results.md")
    path.write_text(render(rows) + previous_check())
    print(f"Wrote {path}")
    if args.figures:
        from .experiment05_figures import draw
        draw(rows, Path("output/experiment05"))


if __name__ == "__main__":
    main()
