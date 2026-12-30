"""Experiment 05: independently move the rival and next rule around a fixed start."""
import argparse
from collections import defaultdict
from itertools import product
import json
import math
from pathlib import Path
import random

from pilot import HEADER, TEST, puzzle
from .experiment03 import prefix_for
from .experiment04 import chain, estimate, parse_graph, score as score_proof
from .io import digest, read_rows, write_json, write_rows
from .run import load_config

STAGE = "experiment05"
CONFIG = Path("configs/qwen35_4b_exp05.yaml")
DATA = Path("build/experiment05")
OUT = Path("runs/qwen35_4b/experiment05")
ORDERS = ("SRN", "SNR", "RSN", "NSR", "RNS", "NRS")
FLAGS = (False, True)
# The two crossed-side orders each have two distance assignments.
LAYOUTS = tuple((r * a, n * b) for a, b in ((1, 4), (4, 1)) for r, n in product((-1, 1), repeat=2))


def ordering(s, r, n):
    return "".join(sorted("SRN", key=dict(S=s, R=r, N=n).__getitem__))


def plans(seed):
    """Counterbalance numeric rank and width within each depth and alignment."""
    rng = random.Random(seed)
    base = [rng.getrandbits(64) for _ in TEST]
    for parity, aligned in product((0, 1), FLAGS):
        ranks = list(product(ORDERS, (1, 2))) * 2
        rng.shuffle(ranks)
        for pair in range(parity, len(TEST), 2):
            rank, width = ranks.pop()
            yield pair, aligned, 4 + 2*parity, base[pair], rank, width, rng.getrandbits(64)


def block(pair, aligned, depth, seed, rank, width, layout_seed, neutral):
    item = TEST[pair]
    text, answer, cue, other = puzzle(seed, item, depth, aligned, neutral)
    start, goal, original = parse_graph(text)
    rival = other if aligned else cue
    focal = dict(S=answer[0], R=rival, N=answer[1])
    rng = random.Random(layout_seed)
    pool = [i for i in sorted(original) if len(str(i)) == width]
    mapping = {focal[letter]: number for letter, number in zip(rank, sorted(rng.sample(pool, 3)))}
    rest = sorted(set(original) - set(mapping))
    mapping.update(zip(rest, rng.sample(sorted(set(original) - set(mapping.values())), len(rest))))
    edges = {mapping[i]: edge for i, edge in original.items()}
    gold = [mapping[i] for i in answer]
    s, n = gold[:2]
    r = mapping[rival]
    rival_path = chain(edges, r)
    if len(rival_path) != depth or edges[rival_path[-1]][1] == goal:
        raise ValueError("Invalid rival path")
    # Reserve four independent slots for movements, each with its own off-path filler.
    center = rng.randint(5, len(edges)-4)
    slots = [center + d for d in (-4, -1, 1, 4)]
    filler = rng.sample(sorted(set(edges) - set(gold) - set(rival_path)), 4)
    fixed = {center: s, **dict(zip(slots, filler))}
    others = sorted(set(edges) - set(fixed.values()) - {r, n})
    rng.shuffle(others)
    # Two unused parking slots hold the displaced fillers, never S, R or N.
    free = sorted(set(edges) - set(fixed))
    park_r, park_n = rng.sample(free, 2)
    fixed.update(zip([i for i in free if i not in (park_r, park_n)], others))
    replacement = rng.choice(("lanterns", "pillows", "notebooks", "umbrellas"))
    trials = {}
    for dr, dn in LAYOUTS:
        display = fixed.copy()
        for role, delta, park in ((r, dr, park_r), (n, dn, park_n)):
            pos = center + delta
            display[park], display[pos] = display[pos], role
        for live in FLAGS:
            changed = edges.copy()
            if not live:
                changed[r] = (replacement, edges[r][1])
            lines = [f"{i}. Anything labeled {changed[i][0]} also has the label {changed[i][1]}."
                     for i in (display[pos] for pos in range(1, len(edges)+1))]
            target = "\n".join([f"Start: {start}. Goal: {goal}.", *lines, "Proof:"])
            src, dest, rendered = parse_graph(target)
            starts = {i for i, edge in rendered.items() if edge[0] == src}
            paths = [chain(rendered, i) for i in starts]
            if (rendered != changed or starts != ({s, r} if live else {s})
                    or [p for p in paths if rendered[p[-1]][1] == dest] != [gold]
                    or [list(rendered).index(i)+1 for i in (s, r, n)] != [center, center+dr, center+dn]):
                raise ValueError(f"Invalid layout for {pair}, {dr}, {dn}")
            prompt = dict(prompt=HEADER + "\n\n" + target, prefix=prefix_for("forced", gold))
            key = dict(pair=pair, category=item[1], base_word=item[0], graph_seed=seed,
                       depth=depth, neutral=neutral, aligned=aligned, task="forced", live=live,
                       cue=mapping[cue], other=mapping[other], gold=gold, rival=r, rival_path=rival_path,
                       center=center, dr=dr, dn=dn, order=ordering(0, dr, dn), numeric_order=rank,
                       digits=width)
            trials[dr, dn, live] = prompt, key
    return trials


def generate(seed):
    rng = random.Random(seed)
    batches = []
    for plan in plans(seed):
        content = [block(*plan, neutral) for neutral in FLAGS]
        for cell in content[0]:
            batch = [c[cell] for c in content]
            if batch[0][1]["gold"] != batch[1][1]["gold"]:
                raise ValueError("Content mismatch")
            rng.shuffle(batch)
            batches.append(batch)
    rng.shuffle(batches)
    prompts, keys = [], []
    for batch in batches:
        for prompt, key in batch:
            ident = f"e5_{len(keys):04d}"
            prompts.append(dict(id=ident, **prompt))
            keys.append(dict(id=ident, **key))
    if len(keys) != 3072 or len({p["prompt"] for p in prompts}) != len(keys):
        raise ValueError("Expected 3,072 distinct prompts")
    return prompts, keys


def prepare(folder, seed):
    prompts, keys = generate(seed)
    folder.mkdir(parents=True, exist_ok=True)
    write_rows(folder / "prompts.jsonl", prompts)
    write_rows(folder / "key.jsonl", keys)
    write_json(folder / "dataset.json", dict(stage=STAGE, graph_seed=seed, size=len(keys),
               prompts=digest(folder / "prompts.jsonl"), key=digest(folder / "key.jsonl")))
    print(f"Verified {len(keys)} inputs across six orders in {folder}")


def score(key, reply):
    row = score_proof(key, reply)
    logps = reply["rule_logprobs"]
    if set(logps) != {str(i) for i in range(1, 4*key["depth"]+1)} or not all(
            math.isfinite(v) and v <= 0 for v in logps.values()):
        raise ValueError(f"Invalid rule scores at {key['id']}")
    peak = max(logps.values())
    log_mass = peak + math.log(sum(math.exp(v-peak) for v in logps.values()))
    if log_mass > 0.01:
        raise ValueError(f"Candidate probability mass exceeds one at {key['id']}")
    probs = {i: math.exp(v-log_mass) for i, v in logps.items()}
    n, r = str(key["gold"][1]), str(key["rival"])
    row.update(rule_probs=probs, p_next=probs[n], p_rival=probs[r], mass=math.exp(log_mass),
               log_odds=logps[r]-logps[n], top_rule=int(max(probs, key=probs.get)))
    return row


def summarize(rows):
    grouped = defaultdict(dict)
    for r in rows:
        block_id = r["pair"], r["aligned"], r["neutral"]
        layout = r["dr"], r["dn"], r["live"]
        if layout in grouped[block_id]:
            raise ValueError("Duplicate layout")
        grouped[block_id][layout] = r
    expected = {(dr, dn, live) for dr, dn in LAYOUTS for live in FLAGS}
    if (set(grouped) != set(product(range(len(TEST)), FLAGS, FLAGS)) or
            any(set(g) != expected for g in grouped.values())):
        raise ValueError("Incomplete Experiment 05 design")
    for (pair, aligned, neutral), g in grouped.items():
        ref = grouped[pair, aligned, False][1, 4, True]
        for r in g.values():
            if (any(r[k] != ref[k] for k in ("prefix", "gold", "rival_path", "center", "category"))
                    or r["order"] != ordering(0, r["dr"], r["dn"])):
                raise ValueError("Inconsistent matched inputs")

    cells = []
    for live, order in product((True, False), ORDERS):
        group = [r for r in rows if r["live"] == live and r["order"] == order]
        size = len(group)
        cells.append(dict(live=live, order=order, n=size,
                          **{m: sum(r[m] for r in group)/size for m in
                             ("p_next", "p_rival", "log_odds", "mass", "target_next", "next_ok", "correct")},
                          **{m: sum(r[m] for r in group) for m in
                             ("follow", "switch", "invalid", "hit_limit")}))

    # Each direction has two matched distance assignments. Average those before
    # contrasting the four sides, so the two crossed-side orders get no extra weight.
    effects = []
    for metric in ("target_next", "p_rival", "p_next", "log_odds", "correct"):
        by_label = defaultdict(lambda: defaultdict(list))
        for g in grouped.values():
            category = g[1, 4, True]["category"]
            interactions = {}
            for live in (True, False):
                moves = {}
                for ns in (-1, 1):
                    moves[ns] = sum(g[a, ns*b, live][metric] - g[-a, ns*b, live][metric]
                                    for a, b in ((1, 4), (4, 1))) / 2
                if live:
                    by_label["R after minus before, N later"][category].append(moves[1])
                    by_label["R after minus before, N earlier"][category].append(moves[-1])
                interactions[live] = moves[1] - moves[-1]
            by_label["Live interaction"][category].append(interactions[True])
            by_label["Unrelated interaction"][category].append(interactions[False])
            by_label["Live minus unrelated interaction"][category].append(interactions[True]-interactions[False])
        for label, categories in by_label.items():
            effects.append(dict(metric=metric, label=label, **estimate(categories)))
    content = []
    for aligned in (True, False):
        for metric in ("target_next", "p_rival", "correct"):
            categories = defaultdict(list)
            for pair, (_, category) in enumerate(TEST):
                semantic, control = [grouped[pair, aligned, neutral] for neutral in FLAGS]
                delta = sum(semantic[r, n, True][metric] - control[r, n, True][metric]
                            for r, n in LAYOUTS) / len(LAYOUTS)
                categories[category].append(delta)
            content.append(dict(aligned=aligned, metric=metric, **estimate(categories)))
    return dict(cells=cells, effects=effects, content=content)


def render(summary):
    lines = ["# Experiment 05 · Competing rule order", "",
             "S is supplied, R is the competing ID and N is the correct next rule. Letters give display order.",
             "Unrelated replaces the source of R. Greedy R is a switch only in live layouts.",
             "P(N) and P(R) are normalized across all listed ID strings. Mass is the raw sum over those strings.",
             "Log odds are the mean of ln(P(R)/P(N)). Follow counts switches followed by a valid rival step.", "",
             "| Layout | Order | Trials | Greedy R | Greedy N | Exact | P(R) | P(N) | Log odds | Mass | Follow / switches | Invalid | Capped |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for c in summary["cells"]:
        label = "Live" if c["live"] else "Unrelated"
        rates = " | ".join(f"{c[k]:.1%}" for k in ("target_next","next_ok","correct","p_rival","p_next"))
        follow = f"{c['follow']}/{c['switch']}" if c["switch"] else "—"
        lines.append(f"| {label} | {c['order']} | {c['n']} | {rates} | {c['log_odds']:+.2f} | "
                     f"{c['mass']:.1%} | {follow} | {c['invalid']} | {c['hit_limit']} |")
    lines += ["", "## Paired contrasts", "",
              "Interaction = (R after minus before S when N is later) minus (the same contrast when N is earlier).",
              "Primary outcome is the live interaction for greedy R. Units are percentage points except log odds (nats).",
              "Exploratory 95% intervals resample 16 categories 5,000 times. Both distance assignments have equal weight.", "",
              "| Measure | Comparison | Estimate | 95% interval |", "|---|---|---:|---:|"]
    names = dict(target_next="Greedy R", p_rival="P(R)", p_next="P(N)", log_odds="Log odds R/N", correct="Exact")
    for e in summary["effects"]:
        m = e["metric"]
        scale = 1 if m == "log_odds" else 100
        lo, hi = e["interval95"]
        lines.append(f"| {names[m]} | {e['label']} | {scale*e['estimate']:+.2f} | [{scale*lo:+.2f}, {scale*hi:+.2f}] |")
    lines += ["", "## Semantic minus control in live layouts", "",
              "Percentage points averaged over eight placements per case.", "",
              "| Familiar branch | Measure | Estimate | 95% interval |", "|---|---|---:|---:|"]
    for e in summary["content"]:
        lo, hi = e["interval95"]
        label = "Aligned" if e["aligned"] else "Exception"
        lines.append(f"| {label} | {names[e['metric']]} | {100*e['estimate']:+.2f} | [{100*lo:+.2f}, {100*hi:+.2f}] |")
    return "\n".join(lines) + "\n"


def report(folder, out, *, merge=False):
    sig = json.loads((out / "manifest.json").read_text())["signature"]
    meta = sig["dataset"]
    if (meta["stage"] != STAGE or meta["graph_seed"] != sig["config"]["graph_seed"]
            or meta["prompts"] != digest(folder / "prompts.jsonl")
            or meta["key"] != digest(folder / "key.jsonl")):
        raise ValueError("Experiment 05 data do not match the run manifest")
    keys = read_rows(folder / "key.jsonl")
    if merge:
        replies = []
        for part in range(sig["parts"]):
            file = out / f"part-{part}.jsonl"
            if not file.exists() or len(batch := read_rows(file)) < meta["size"] // sig["parts"]:
                print(f"Waiting for part {part}. Report will be written by the last completed task.")
                return False
            replies.extend(batch)
    else:
        replies = read_rows(out / "replies.jsonl")
    if len(keys) != meta["size"] or [k["id"] for k in keys] != [r["id"] for r in replies]:
        raise ValueError("Incomplete or out-of-order Experiment 05 replies")
    rows = [score(k, r) for k, r in zip(keys, replies)]
    summary = summarize(rows)
    output = render(summary)
    if merge:
        write_rows(out / "replies.jsonl", replies)
    write_rows(out / "scored.jsonl", rows)
    write_json(out / "summary.json", summary)
    (out / "report.md").write_text(output)
    print(output)
    return True


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=CONFIG)
    cli.add_argument("--data", type=Path, default=DATA)
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument("--merge", type=Path, help="Combine completed array parts and score when ready")
    modes.add_argument("--report", type=Path, help="Re-score merged replies")
    args = cli.parse_args()
    if args.merge or args.report:
        report(args.data, args.merge or args.report, merge=bool(args.merge))
    else:
        prepare(args.data, load_config(args.config)["graph_seed"])


if __name__ == "__main__":
    main()
