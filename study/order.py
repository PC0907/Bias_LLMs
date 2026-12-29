"""Cross presentation order and numeric IDs of the two legal starting rules."""
import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path
import random
from statistics import mean

from .io import digest, parse_proof, write_json, write_rows
from .prepare import audit, solve
from .report import interval, load


def variant(target, key, cue_first, cue_low):
    """Move only the two first-step rules. Solve by line position, then recover IDs."""
    head, *lines, end = target.splitlines()
    lo, hi = sorted((key["cue"], key["other"]))
    cue, other = (lo, hi) if cue_low else (hi, lo)
    new = {cue: lines[key["cue"] - 1].split(". ", 1)[1],
           other: lines[key["other"] - 1].split(". ", 1)[1]}
    for pos, number in zip((lo, hi), (cue, other) if cue_first else (other, cue)):
        lines[pos - 1] = f"{number}. {new[number]}"

    ids = [int(line.split(".", 1)[0]) for line in lines]
    normalized = [f"{i}. {line.split('. ', 1)[1]}" for i, line in enumerate(lines, 1)]
    _, branches, path, _ = solve("\n".join([head, *normalized, end]))
    gold = [ids[pos - 1] for pos in path]
    if (sorted(ids) != list(range(1, len(ids)+1)) or
            branches[ids.index(cue)+1] != key["category"] or
            gold != [cue if key["aligned"] else other, *key["gold"][1:]]):
        raise ValueError(f"Rule edit changed the underlying graph at {key['id']}")
    return "\n".join([head, *lines, end]), dict(
        key, count=0, cue=cue, other=other, gold=gold, cue_first=cue_first, cue_low=cue_low)


def prepare(folder):
    prompts, keys = audit(Path("pilot_data"))
    examples = []
    for p in prompts:
        k = keys[p["id"]]
        if k["count"] != 4:  # one copy of every target, with the entire history removed
            continue
        header, *_, target = p["prompt"].split("\n\n")
        for first, low in product((False, True), repeat=2):
            question, label = variant(target, k, first, low)
            examples.append((header + "\n\n" + question, label))
    random.Random(417).shuffle(examples)
    if len(examples) != 768 or len({p for p, _ in examples}) != 768:
        raise ValueError("Expected 768 distinct prompts")
    folder.mkdir(parents=True, exist_ok=True)
    prompts, labels = [], []
    for i, (prompt, label) in enumerate(examples):
        ident = f"o{i:04}"
        prompts.append(dict(id=ident, prompt=prompt))
        labels.append(dict(label, id=ident))
    write_rows(folder / "prompts.jsonl", prompts)
    write_rows(folder / "key.jsonl", labels)
    write_json(folder / "dataset.json", dict(stage="order", size=len(labels),
               prompts=digest(folder / "prompts.jsonl"), key=digest(folder / "key.jsonl")))
    print(f"Verified {len(labels)} order and ID variants in {folder}")


def measure(row):
    seq = parse_proof(row["response"]) or []
    cue, other = row["cue"], row["other"]
    early = cue if row["cue_first"] else other
    return dict(row, early=seq[:1] == [early], low=seq[:1] == [min(cue, other)],
                both_starts=set(seq[:2]) == {cue, other},
                unusable=not seq or seq[0] not in (cue, other))


def render(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["pair"], r["neutral"], r["aligned"]].append(r)
    if len(groups) != 192 or any(len(g) != 4 or len({
            (r["cue_first"], r["cue_low"]) for r in g}) != 4 for g in groups.values()):
        raise ValueError("Incomplete order experiment")
    lines = ["# Experiment 02 · Rule order and number", "",
             "All rates include malformed replies. The cue in controls is inherited from the semantic puzzle.",
             "", "| Content | Cue shown | Cue ID | N | Cue chosen | Earlier chosen | Lower chosen | Both starts | Correct start | Exact | Unusable start |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for control, first, low in product((False, True), repeat=3):
        cell = [r for r in rows if (r["neutral"], r["cue_first"], r["cue_low"]) == (control, first, low)]
        rates = " | ".join(f"{mean(r[k] for r in cell):.1%}" for k in (
            "first_cue", "early", "low", "both_starts", "first_ok", "correct", "unusable"))
        lines.append(f"| {'Control' if control else 'Semantic'} | {'First' if first else 'Second'} "
                     f"| {'Lower' if low else 'Higher'} | {len(cell)} | {rates} |")
    conflict = [r for r in rows if r["cue_first"] != r["cue_low"] and r["both_starts"]]
    lines += ["", "When order and number conflicted, "
              f"{len(conflict)} replies began with both starts. "
              f"{sum(r['early'] for r in conflict)} listed the earlier one first and "
              f"{sum(r['low'] for r in conflict)} listed the lower ID first.",
              "", "## Within-puzzle differences", "",
              "Percentage points with exploratory 95% intervals from 5,000 draws over 16 categories.", ""]
    for label, field, metric in (
            ("Cue chosen when printed first minus second", "cue_first", "first_cue"),
            ("Cue chosen when lower minus higher numbered", "cue_low", "first_cue"),
            ("Cue chosen in semantic minus control", "semantic", "first_cue"),
            ("Exact proof in semantic minus control", "semantic", "correct"),
            ("Both starts when ID order conflicts with display minus agrees", "conflict", "both_starts")):
        by_category = defaultdict(list)
        for (_, control, _), group in groups.items():
            for r in group:
                if field == "semantic":
                    positive = not control
                elif field == "conflict":
                    positive = r["cue_first"] != r["cue_low"]
                else:
                    positive = r[field]
                # Every matched factor has equal numbers of positive and negative rows.
                by_category[r["category"]].append((2 if positive else -2) * r[metric])
        values = [mean(v) for v in by_category.values()]
        lo, hi = interval(values)
        lines.append(f"- {label} — {100*mean(values):+.1f} pp [{100*lo:+.1f}, {100*hi:+.1f}]")
    pairs = defaultdict(list)
    for r in rows:
        pairs[r["pair"], r["neutral"], r["cue_first"], r["cue_low"]].append(r)
    lines += ["", f"Both counterfactual proofs correct in {sum(all(r['correct'] for r in g) for g in pairs.values())}/{len(pairs)} pairs.",
              f"Output limit reached in {sum(bool(r['hit_limit']) for r in rows)}/{len(rows)} replies."]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("build/order"))
    parser.add_argument("--report", type=Path, help="Score this completed run instead of preparing data")
    args = parser.parse_args()
    if args.report is None:
        prepare(args.data)
        return
    sig, rows = load(args.data, args.report)
    if sig["dataset"]["stage"] != "order":
        raise ValueError("Expected the order experiment")
    rows = [measure(r) for r in rows]
    report = render(rows)
    write_rows(args.report / "scored.jsonl", rows)
    (args.report / "report.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
