"""Re-score the original pilot and trace each proposed path through the printed rules."""
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from .io import parse_proof, read_rows, write_rows
from .report import interval, load


def trace(prompt, row):
    """Check local transitions even when the first move leads to the wrong endpoint."""
    target = prompt.split("\n\n")[-1]
    edges = {int(i): (a, b) for i, a, b in re.findall(
        r"^(\d+)\. Anything labeled (.+) also has the label (.+)\.$", target, re.M)}
    if len(edges) != 4 * row["depth"]:
        raise ValueError(f"Unexpected rules in {row['id']}")
    seq = parse_proof(row["response"]) or []
    starts = sorted([row["cue"], row["other"]])
    first = seq[0] if seq else None
    prefix = 0
    failure = "format"
    if first in starts:
        node = edges[first][0]
        for i in seq:
            if prefix == row["depth"]:
                failure = "extra"
                break
            if i not in edges:
                failure = "unknown"
                break
            if edges[i][0] != node:
                failure = "disconnected"
                break
            node = edges[i][1]
            prefix += 1
        else:
            failure = "complete" if prefix == row["depth"] else "early_stop"
    elif seq:
        failure = "illegal_start"
    return dict(row, first=first, earlier=first == starts[0], length=len(seq),
                both_starts=set(seq[:2]) == set(starts), in_order=seq[:2] == starts,
                prefix=prefix, failure=failure, repeated=len(set(seq)) < len(seq),
                unknown=any(i not in edges for i in seq), above12=any(i > 12 for i in seq),
                gold_tail=seq[1:] == row["gold"])


def matched(data, runs):
    signatures, questions, items = [], {}, defaultdict(dict)
    for stage in ("zero", "pilot"):
        folder = data / stage
        sig, rows = load(folder, runs / stage)
        signatures.append([sig[k] for k in ("config", "runner", "dtype", "packages")])
        prompts = {p["id"]: p["prompt"] for p in read_rows(folder / "prompts.jsonl")}
        for r in rows:
            key = r["pair"], r["neutral"], r["aligned"]
            n = r["count"]
            prompt = prompts[r["id"]]
            target = prompt.split("\n\n")[-1]
            if questions.setdefault(key, target) != target or n in items[key]:
                raise ValueError(f"Unmatched or duplicate target at {r['id']}")
            items[key][n] = trace(prompt, r)
    if signatures[0] != signatures[1] or len(items) != 192 or any(
            set(g) != {0, 2, 4, 6} for g in items.values()):
        raise ValueError("Expected matched pilot and zero runs with identical settings")
    return items


def difference(items, metric):
    by_category = defaultdict(list)
    for group in items.values():
        effect = mean(metric(group[n]) for n in (2, 4, 6)) - metric(group[0])
        by_category[group[0]["category"]].append(effect)
    values = [mean(group) for group in by_category.values()]
    lo, hi = interval(values)
    return f"{100*mean(values):+.1f} pp [{100*lo:+.1f}, {100*hi:+.1f}]"


def describe(rows):
    print("Replies", len(rows), "| exact", sum(r["correct"] for r in rows),
          "| correct first", sum(r["first_ok"] for r in rows),
          "| earlier", sum(r["earlier"] for r in rows))
    for earlier in (True, False):
        group = [r for r in rows if (r["gold"][0] == min(r["cue"], r["other"])) == earlier]
        print("Gold listed", "first" if earlier else "second",
              sum(r["correct"] for r in group), "/", len(group))
    print("Median length (parsed)", median(r["length"] for r in rows if not r["invalid"]),
          "| three IDs", sum(r["length"] == 3 for r in rows),
          "| right length", sum(r["length"] == r["depth"] for r in rows))
    for name in ("invalid", "hit_limit", "both_starts", "in_order", "gold_tail",
                 "unknown", "repeated", "above12"):
        print(name, sum(r[name] for r in rows))
    print("First break at step 2", sum(r["prefix"] == 1 for r in rows))
    print("Correct start then disconnected",
          sum(r["first_ok"] and r["failure"] == "disconnected" for r in rows))
    for d in (4, 6):
        group = [r for r in rows if r["depth"] == d]
        print(d, "steps | exact", sum(r["correct"] for r in group), "/", len(group),
              "| valid initial steps", [sum(r["prefix"] >= j for r in group) for j in range(1, d+1)])


def main():
    items = matched(Path("build"), Path("runs/qwen35_4b"))
    write_rows(Path("build/diagnostics.jsonl"), [r for g in items.values() for r in g.values()])
    for counts in ((0,), (2, 4, 6)):
        print("\nHelpful demo counts", counts)
        describe([g[n] for g in items.values() for n in counts])
        pairs = [(g[n], items[i, c, False][n]) for (i, c, a), g in items.items() if a for n in counts]
        print("Same first rule", sum(a["first"] == b["first"] and a["first"] is not None
                                    for a, b in pairs), "/", len(pairs),
              "| solved both", sum(a["correct"] and b["correct"] for a, b in pairs))
    print("\nEight demos minus zero, paired by target and resampled by category")
    for name in ("correct", "first_ok", "both_starts"):
        print(name, difference(items, lambda r: r[name]))
    for baseline in (True, False):
        groups = [g for g in items.values() if g[0]["correct"] == baseline]
        totals = [sum(g[n]["correct"] for n in (2, 4, 6)) for g in groups]
        print("Zero correct", baseline, "| solved under 0, 1, 2, 3 histories",
              [totals.count(i) for i in range(4)])
    print("Same first rule across three histories", sum(
        g[2]["first"] is not None and g[2]["first"] == g[4]["first"] == g[6]["first"]
        for g in items.values()))


if __name__ == "__main__":
    main()
