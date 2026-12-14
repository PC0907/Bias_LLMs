"""Score complete runs and estimate paired effects at the category level."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
from statistics import mean

from .io import digest, read_rows, write_json, write_rows


def evaluate(keys, replies):
    by_id = {r["id"]: r for r in replies}
    if (len(by_id) != len(replies) or len(keys) != len(replies)
            or set(by_id) != {k["id"] for k in keys}):
        raise ValueError("Expected one unique response per key, with no extra IDs")
    results = []
    for k in keys:
        r = by_id[k["id"]]
        seq = r["response"]
        if isinstance(seq, str):
            try:
                seq = json.loads(seq)
            except ValueError:
                seq = None
        valid = type(seq) is list and bool(seq) and all(type(x) is int for x in seq)
        first = seq[0] if valid else None
        correct = valid and seq == k["gold"]
        if not valid:
            error = "format"
        elif first not in (k["cue"], k["other"]):
            error = "illegal_start"
        elif first != k["gold"][0]:
            error = "wrong_branch"
        elif not correct:
            error = "later_step"
        else:
            error = "ok"
        results.append(dict(**k, error=error, correct=correct, first_cue=first == k["cue"],
                            first_ok=first == k["gold"][0], invalid=not valid,
                            hit_limit=r.get("hit_limit"), response=r["response"]))
    return results


def pair_scores(rows):
    groups = defaultdict(dict)
    for r in rows:
        idx = r["pair"], r["count"], r["neutral"]
        if r["aligned"] in groups[idx]:
            raise ValueError("Repeated pair member")
        groups[idx][r["aligned"]] = r
    pairs = {}
    for idx, g in groups.items():
        if set(g) != {True, False}:
            raise ValueError("Missing pair member")
        a, b = g[True], g[False]
        pairs[idx] = dict(category=a["category"], depth=a["depth"],
                          plus=int(a["correct"]), minus=int(b["correct"]),
                          both=int(a["correct"] and b["correct"]),
                          balanced=(a["correct"]+b["correct"])/2,
                          **{f: (a[f]+b[f])/2 for f in ("first_cue","first_ok","invalid")})
    return pairs


def interval(values):
    # One effect per category, with all comparisons made before resampling.
    values = list(values)
    if len(values) < 3:
        return None
    rng = random.Random(417)
    draws = sorted(sum(rng.choices(values,k=len(values)))/len(values) for _ in range(5000))
    return [draws[125], draws[4874]]


def summarize(rows):
    pairs = pair_scores(rows)
    base = sorted({i for i,n,c in pairs})
    counts = sorted({n for i,n,c in pairs})
    if len(pairs) != len(base)*len(counts)*2:
        raise ValueError("Incomplete design")
    effects = {}
    def contrast(label, metric, terms):
        categories = defaultdict(list)
        for i in base:
            value = sum(sign*pairs[i,n,c][metric] for sign,n,c in terms)
            categories[pairs[i,counts[0],False]["category"]].append(value)
        if len(categories) != 16 or len(base) != 48:
            return  # Smoke sets are diagnostics only.
        vals = [mean(v) for v in categories.values()]
        effects[label] = dict(estimate=mean(vals), interval95=interval(vals))
    if 6 in counts and 2 in counts:
        contrast("Change in branch preference, 6 vs 2, adjusted for control", "first_cue",
                 [(1,6,False),(-1,2,False),(-1,6,True),(1,2,True)])
        contrast("Change in paired success, 6 vs 4, adjusted for control", "both",
                 [(1,6,False),(-1,4,False),(-1,6,True),(1,4,True)])
    for n in counts:
        for metric in ("both","balanced","minus"):
            contrast(f"{metric}, semantic minus control, {n} helpful examples", metric,
                     [(1,n,False),(-1,n,True)])
        if n and 0 in counts:
            contrast(f"Paired success vs zero examples, semantic, {n} helpful", "both",
                     [(1,n,False),(-1,0,False)])
    cells = []
    for depth in (None,4,6):
        for control in (False,True):
            for n in counts:
                group = [pairs[i,n,control] for i in base if depth is None or pairs[i,n,control]["depth"] == depth]
                if group:
                    cells.append(dict(depth=depth, condition="control" if control else "semantic",
                            helpful=n, pairs=len(group), **{f:mean(p[f] for p in group)
                            for f in ("plus","minus","both","balanced","first_cue","first_ok","invalid")}))
    return dict(cells=cells, effects=effects, n=len(rows),
                capped=sum(r["hit_limit"] is True for r in rows),
                errors={s:sum(r["error"] == s for r in rows) for s in
                        ("format","illegal_start","wrong_branch","later_step","ok")})


def render(summary, name):
    lines = [f"# Proof pilot · {name}", "",
             f"{summary['n']} replies. {summary['capped']} reached the output limit.", "",
             "| Test | Helpful demos | Pairs | Aligned | Conflict | Both | Balanced | Chose cue | Correct start | Malformed |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for c in summary["cells"]:
        if c["depth"] is not None:
            continue
        history = f"{c['helpful']}/8" if c["helpful"] else "none"
        rates = " | ".join(f"{c[f]:.1%}" for f in
                           ("plus","minus","both","balanced","first_cue","first_ok","invalid"))
        lines.append(f"| {c['condition']} | {history} | {c['pairs']} | {rates} |")
    lines += ["", "Control rows inherit the cue designation from the matched semantic puzzle.",
              "The zero-example condition has no demonstration history.", "",
              "## Outcome counts", ""] + [f"- {k} — {v}" for k,v in summary["errors"].items()]
    if summary["effects"]:
        lines += ["", "## Exploratory differences in percentage points", "",
                  "Intervals are percentile ranges from 5,000 paired bootstrap draws over 16 base categories.",
                  "Treat them as descriptive. Vocabulary recurs across controls and contrasts are unadjusted.", ""]
        for label, e in summary["effects"].items():
            lo, hi = e["interval95"]
            lines.append(f"- {label} — {100*e['estimate']:+.1f} pp [{100*lo:+.1f}, {100*hi:+.1f}]")
    else:
        lines += ["", "Smoke check only. Do not interpret effects from this subset."]
    return "\n".join(lines)+"\n"


def load(folder, run):
    sig = json.loads((run / "manifest.json").read_text())["signature"]
    meta = sig["dataset"]
    if meta["key"] != digest(folder / "key.jsonl") or meta["prompts"] != digest(folder / "prompts.jsonl"):
        raise ValueError("Dataset hashes differ from run manifest")
    return sig, evaluate(read_rows(folder / "key.jsonl"), read_rows(run / "replies.jsonl"))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True, help="Completed run directory")
    cli.add_argument("--zero", type=Path, help="Optional matched zero-example run directory")
    args = cli.parse_args()
    sig, rows = load(args.data, args.out)
    name = sig["dataset"]["stage"]
    prefix = ""
    if args.zero:
        other, baseline = load(args.data.parent / "zero", args.zero)
        if (name != "pilot" or other["dataset"]["stage"] != "zero" or
            any(sig[k] != other[k] for k in ("config","runner","dtype","packages"))):
            raise ValueError("Compare a full pilot and zero run with matching settings")
        rows.extend(baseline)
        name, prefix = "pilot + zero", "combined-"
    summary = summarize(rows)
    report = render(summary, name)
    write_rows(args.out / (prefix+"scored.jsonl"), rows)
    write_json(args.out / (prefix+"summary.json"), summary)
    (args.out / (prefix+"report.md")).write_text(report)
    print(report)


if __name__ == "__main__":
    main()
