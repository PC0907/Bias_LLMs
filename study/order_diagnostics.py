"""Post-hoc paired diagnostics for the completed order run. No model or GPU required."""
import argparse
from collections import defaultdict
from pathlib import Path
import random
from statistics import mean

from .io import parse_proof
from .order import measure
from .report import interval, load


def match(rows):
    groups = defaultdict(dict)
    for r in rows:
        key = (r["pair"], r["aligned"], r["cue_first"], r["cue_low"])
        if r["neutral"] in groups[key]:
            raise ValueError(f"Duplicate row for {key}")
        item = measure(r)
        wrong = r["other"] if r["aligned"] else r["cue"]
        item["extra_start"] = parse_proof(r["response"]) == [wrong, *r["gold"]]
        item["sensitivity"] = item["correct"] or item["extra_start"]
        groups[key][r["neutral"]] = item
    if len(groups) != 384 or any(set(g) != {False, True} for g in groups.values()):
        raise ValueError("Expected 384 matched semantic and control comparisons")
    pairs = [(g[False], g[True]) for _, g in sorted(groups.items())]
    for s, c in pairs:
        if any(s[k] != c[k] for k in ("category", "cue", "other", "gold", "depth")):
            raise ValueError(f"Unmatched keys for {s['id']} and {c['id']}")
    return pairs


def effect(pairs, metric):
    categories = defaultdict(list)
    for s, c in pairs:
        categories[s["category"]].append(int(s[metric]) - int(c[metric]))
    values = [mean(categories[k]) for k in sorted(categories)]
    if len(values) != 16 or len({len(v) for v in categories.values()}) != 1:
        raise ValueError("Expected 16 balanced base categories")
    lo, hi = interval(values)
    return f"{100 * mean(values):+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]"


def split_wins(pairs):
    """Classify discordant successes by whether the losing response started correctly."""
    counts = defaultdict(int)
    for s, c in pairs:
        if s["correct"] != c["correct"]:
            winner, loser = (s, c) if s["correct"] else (c, s)
            counts[winner["neutral"], loser["first_ok"]] += 1
    return [counts[winner_control, same] for same in (False, True)
            for winner_control in (False, True)]


def subset_effect(pairs, include):
    """Keep the original category clusters and pool the qualifying pairs per draw."""
    clusters = defaultdict(list)
    for s, c in pairs:
        group = clusters[s["category"]]
        if include(s, c):
            group.append(int(s["correct"]) - int(c["correct"]))
    totals = [(sum(clusters[k]), len(clusters[k])) for k in sorted(clusters)]
    if not any(n for _, n in totals):
        return "—"
    rng = random.Random(417)
    draws = []
    for _ in range(5000):
        sample = rng.choices(totals, k=len(totals))
        n = sum(count for _, count in sample)
        if n:
            draws.append(100 * sum(value for value, _ in sample) / n)
    draws.sort()
    estimate = 100 * sum(v for v, _ in totals) / sum(n for _, n in totals)
    return f"{estimate:+.1f} [{draws[len(draws)//40]:+.1f}, {draws[-1-len(draws)//40]:+.1f}]"


def accuracy(group, metric="correct"):
    if not group:
        return "— | —"
    return " | ".join(f"{sum(r[metric] for r in col)}/{len(group)} ({mean(r[metric] for r in col):.1%})"
                      for col in zip(*group))


def render(rows):
    pairs = match(rows)
    aligned = [(s, c) for s, c in pairs if s["aligned"]]
    exceptions = [(s, c) for s, c in pairs if not s["aligned"]]
    lines = ["# Experiment 02 · Matched semantic and control replies", "",
             "All effects are semantic minus control in percentage points. Exploratory 95% intervals",
             "resample 16 base categories 5,000 times, preserving all matched variants.", "",
             "| Where the familiar branch leads | N per condition | Exact semantic | Exact control | Exact difference | Correct start difference | Both starts difference |",
             "|---|---:|---:|---:|---|---|---|"]
    subsets = [("All", pairs), ("Goal", aligned), ("Wrong endpoint", exceptions)]
    for name, group in subsets:
        lines.append(f"| {name} | {len(group)} | {sum(s['correct'] for s,c in group)} | "
                     f"{sum(c['correct'] for s,c in group)} | {effect(group, 'correct')} | "
                     f"{effect(group, 'first_ok')} | {effect(group, 'both_starts')} |")
    lines += ["", "## Where exact proof outcomes differed", "",
              "Each entry counts matched targets where only one condition solved the proof.",
              "A failed start includes malformed responses. These groups describe outputs and cannot identify a causal mechanism.", "",
              "| Branch leads to | Only semantic started correctly and solved | Only control started correctly and solved | Both started correctly, only semantic solved | Both started correctly, only control solved |",
              "|---|---:|---:|---:|---:|"]
    for name, group in subsets:
        lines.append(f"| {name} | " + " | ".join(map(str, split_wins(group))) + " |")
    lines += ["", "## Proof completion and output limits", "",
              "Subsets are selected from model outputs. The estimates pool eligible comparisons within each bootstrap draw.",
              "Conditioning on two correct starts cannot establish the effect of supplying the correct start.", "",
              "| Matched subset | Semantic exact | Control exact | Difference |",
              "|---|---:|---:|---|"]
    for name, include in (
            ("Two correct starts", lambda s, c: s["first_ok"] and c["first_ok"]),
            ("Neither capped", lambda s, c: not s["hit_limit"] and not c["hit_limit"])):
        group = [(s, c) for s, c in pairs if include(s, c)]
        lines.append(f"| {name} | {accuracy(group)} | {subset_effect(pairs, include)} |")
    lines += ["", "## Position of the correct first rule", "",
              "Position refers to the order of the two legal starts. Each row pools both assignments of numeric IDs.", "",
              "| Familiar branch | Correct rule shown | Semantic exact | Control exact | Difference |",
              "|---|---|---:|---:|---|"]
    for name, group in subsets[1:]:
        for earlier in (True, False):
            part = [(s, c) for s, c in group if (s["aligned"] == s["cue_first"]) == earlier]
            lines.append(f"| {name} | {'First' if earlier else 'Second'} | {accuracy(part)} | "
                         f"{effect(part, 'correct')} |")
    lines += ["", "## Sensitivity to an extra starting rule", "",
              "The primary score requires the exact proof. For this diagnostic only, also count the wrong legal",
              "starting rule followed by the entire gold proof and nothing else. That sequence is invalid under the task rules.",
              "It cannot establish that the model recognized or corrected its mistake.", "",
              "| Scoring rule | Semantic | Control | Difference |", "|---|---:|---:|---|"]
    for name, metric in (("Exact", "correct"), ("Extra start then exact only", "extra_start"),
                         ("Either pattern", "sensitivity")):
        lines.append(f"| {name} | {accuracy(pairs, metric)} | {effect(pairs, metric)} |")
    lines += ["", "## Response checks", "",
              "| Condition | Capped | Malformed | Illegal start | Both counterfactual proofs correct |",
              "|---|---:|---:|---:|---:|"]
    for control, name in enumerate(("Semantic", "Control")):
        selected = [p[control] for p in pairs]
        twins = defaultdict(list)
        for r in selected:
            twins[r["pair"], r["cue_first"], r["cue_low"]].append(r)
        if len(twins) != 192 or any(len(g) != 2 for g in twins.values()):
            raise ValueError("Missing counterfactual")
        both = [g for g in twins.values() if all(r["correct"] for r in g)]
        lines.append(f"| {name} | {sum(bool(r['hit_limit']) for r in selected)} | "
                     f"{sum(r['invalid'] for r in selected)} | "
                     f"{sum(r['error']=='illegal_start' for r in selected)} | {len(both)}/192 |")
    lines += ["", "Counterfactual success requires both proofs after the downstream rule swap for a fixed layout.",
              "Layouts repeat the same 48 base graphs. All comparisons are exploratory and unadjusted for multiple testing."]
    return "\n".join(lines)


def repeat_check(rows, baseline):
    original = {(r["pair"], r["neutral"], r["aligned"]): r for r in baseline}
    repeats = []
    for r in rows:
        z = original[r["pair"], r["neutral"], r["aligned"]]
        earlier = z["cue"] < z["other"]
        if r["cue_first"] == r["cue_low"] == earlier:
            repeats.append((r, z))
    if len(repeats) != 192:
        raise ValueError("Expected 192 repeats of the original layout")
    same = sum(parse_proof(r["response"]) is not None and
               parse_proof(r["response"]) == parse_proof(z["response"]) for r, z in repeats)
    changed = sum(r["correct"] != z["correct"] for r, z in repeats)
    return f"Original layout repeats · {same}/192 identical parsed proofs, {changed}/192 changed exact outcomes."


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/qwen35_4b"))
    args = parser.parse_args()
    sig, rows = load(Path("build/order"), args.root / "order")
    if sig["dataset"]["stage"] != "order":
        raise ValueError("Expected an order run")
    print(render(rows))
    if (args.root / "zero/manifest.json").exists() and Path("build/zero/key.jsonl").exists():
        other, baseline = load(Path("build/zero"), args.root / "zero")
        if sig["config"] == other["config"]:
            print("\n" + repeat_check(rows, baseline))


if __name__ == "__main__":
    main()
