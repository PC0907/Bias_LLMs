"""Experiment 06. Test a positional difference in semantic gains on fresh proofs."""
import argparse
from collections import Counter, defaultdict
from itertools import product
import json
from pathlib import Path
import random
from statistics import mean

from pilot import DEMOS, HEADER, TEST
from .experiment03 import prefix_for
from .experiment04 import chain, estimate, parse_graph
from .experiment05 import score
from .io import digest, read_rows, write_json, write_rows
from .run import load_config

STAGE = "experiment06"
CONFIG = Path("configs/qwen35_4b_exp06.yaml")
DATA = Path("build/experiment06")
OUT = Path("runs/qwen35_4b/experiment06")
PARTS = 8
WORDS = ("aligned", "exception", "neutral")
SHUFFLED = ("lower", "higher")
REGIMES = (*SHUFFLED, "positional")
# Each independent block rotates three disjoint associations through all roles.
# No starting word was used in pilot demonstrations or earlier test graphs.
BLOCKS = (
    (("ducks", "birds"), ("iron", "metals"), ("Paris", "cities")),
    (("grapes", "fruits"), ("beds", "furniture"), ("hockey", "sports")),
    (("horses", "mammals"), ("yellow", "colors"), ("January", "months")),
    (("flies", "insects"), ("milk", "beverages"), ("Brazil", "countries")),
    (("potatoes", "vegetables"), ("French", "languages"), ("cars", "vehicles")),
    (("turtles", "reptiles"), ("guitars", "instruments"), ("winter", "seasons")),
    (("tuna", "fish"), ("shirts", "clothing"), ("Africa", "continents")),
    (("drills", "tools"), ("Venus", "planets"), ("frogs", "amphibians")),
    (("leather", "materials"), ("Monday", "weekdays"), ("shoes", "footwear")),
    (("oxygen", "elements"), ("pilots", "professions"), ("circles", "shapes")),
    (("wheat", "grains"), ("phones", "devices"), ("eyes", "organs")),
    (("diamonds", "gems"), ("forks", "utensils"), ("Pacific", "oceans")),
    (("pencils", "stationery"), ("buses", "public transport"), ("chess", "games")),
    (("butter", "dairy"), ("hats", "headwear"), ("nurses", "healthcare workers")),
    (("coins", "money"), ("trees", "plants"), ("ears", "body parts")),
    (("lamps", "lighting"), ("books", "publications"), ("kings", "monarchs")),
)
DEPTHS = (4, 6)
N_OFFSETS = (-4, -1, 1, 4)
R_OFFSETS = (-2, 2)
SIZE = len(BLOCKS) * len(DEPTHS) * 3 * len(REGIMES) * 8 * len(WORDS)


def graph(rng, depth, categories):
    """Four disjoint paths apart from their two starts and two endpoints."""
    names = iter(rng.sample([f"class {i}" for i in range(100, 1000)], 4*depth))
    goal, wrong, decoy = next(names), next(names), next(names)
    labels = [*categories, *rng.sample(["minerals", "rivers", "mountains", "lakes"], 2)]
    edges = []
    for i, label in enumerate(labels):
        nodes = ["START" if i < 2 else decoy, label]
        nodes.extend(next(names) for _ in range(depth-2))
        nodes.append(goal if i%2 == 0 else wrong)
        edges.extend(zip(nodes, nodes[1:]))
    return goal, edges


def layout(rng, depth, width, rival_low):
    """Assign fixed edge indices to slots and two matched shuffled ID maps."""
    count = 4*depth
    center = rng.randint(5, count-4)
    # Edge 0 is S, 1 is N, depth is R. Each possible N/R slot starts with
    # a disconnected filler. Two parking slots hold the displaced fillers.
    reserved = [center + delta for delta in (*N_OFFSETS, *R_OFFSETS)]
    fillers = rng.sample(range(2*depth, count), 7)
    base = {center: 0, **dict(zip(reserved, fillers[:6]))}
    free = sorted(set(range(1, count+1)) - base.keys())
    rng.shuffle(free)
    park_n, park_r = free[:2]
    remaining = sorted(set(range(count)) - set(base.values()) - {1, depth})
    rng.shuffle(remaining)
    base.update(zip(free[2:], remaining, strict=True))
    # Swap the ID of N with a stationary off-path filler. S and R keep
    # their IDs. R is either below both possible N IDs or above both.
    numbers = sorted(rng.sample([i for i in range(1, count+1) if len(str(i)) == width], 4))
    rival = numbers.pop(0 if rival_low else -1)
    lo, supplied, hi = numbers
    ids = {0: supplied, depth: rival, 1: lo, fillers[-1]: hi}
    unused = sorted(set(range(1, count+1)) - set(ids.values()))
    rng.shuffle(unused)
    ids.update(zip(sorted(set(range(count)) - ids.keys()), unused, strict=True))
    maps = {"lower": ids, "higher": {**ids, 1: hi, fillers[-1]: lo}}
    for dr, dn in product(R_OFFSETS, N_OFFSETS):
        slots = base.copy()
        slots[park_n], slots[center+dn] = slots[center+dn], 1
        slots[park_r], slots[center+dr] = slots[center+dr], depth
        maps["positional"] = {v:k for k,v in slots.items()}
        for name in REGIMES:
            yield center, dr, dn, name, [slots[j] for j in range(1, count+1)], maps[name]


def make_case(edges, goal, word, order, ids, **meta):
    lines = [f"Start: {word}. Goal: {goal}."]
    for edge in order:
        src, dst = edges[edge]
        lines.append(f"{ids[edge]}. Anything labeled {word if src=='START' else src} also has the label {dst}.")
    text = "\n".join([*lines, "Proof:"])
    depth, center = meta["depth"], meta["center"]
    gold = [ids[j] for j in range(depth)]
    rival_path = [ids[j] for j in range(depth, 2*depth)]
    src, dest, parsed = parse_graph(text)
    starts = {i for i, (a, _) in parsed.items() if a == src}
    if (set(parsed) != set(range(1, 4*depth+1)) or starts != {gold[0], rival_path[0]}
            or chain(parsed, gold[0]) != gold or chain(parsed, rival_path[0]) != rival_path
            or parsed[gold[-1]][1] != dest or parsed[rival_path[-1]][1] == dest
            or [list(parsed).index(i)+1 for i in (gold[0], rival_path[0], gold[1])]
               != [center, center+meta["dr"], center+meta["dn"]]):
        raise ValueError("Invalid rendered Experiment 06 proof")
    prompt = dict(prompt=HEADER + "\n\n" + text, prefix=prefix_for("forced", gold))
    key = dict(**meta, task="forced", live=True, word=word, gold=gold,
               rival=rival_path[0], rival_path=rival_path)
    return prompt, key


def generate(seed):
    vocab = [w for block in BLOCKS for w, _ in block]
    if len(set(vocab)) != 48 or set(vocab).intersection(dict(TEST + DEMOS)):
        raise ValueError("Expected 48 held-out starting words")
    rng = random.Random(seed)
    bundles = defaultdict(list)
    for depth in DEPTHS:
        settings = list(product((1, 2), (False, True))) * 12
        rng.shuffle(settings)
        for block, triple in enumerate(BLOCKS):
            for rotation in range(3):
                roles = triple[rotation:] + triple[:rotation]
                pair = (block*3 + rotation)*2 + DEPTHS.index(depth)
                graph_seed = rng.getrandbits(64)
                local = random.Random(graph_seed)
                goal, edges = graph(local, depth, [roles[0][1], roles[1][1]])
                for center, dr, dn, regime, order, ids in layout(local, depth, *settings.pop()):
                    for role, (word, _) in zip(WORDS, roles):
                        case = make_case(edges, goal, word, order, ids, pair=pair, block=block,
                                         graph_seed=graph_seed, depth=depth, role=role, regime=regime,
                                         center=center, dr=dr, dn=dn)
                        bundles[pair, regime, dr, abs(dn)].append(case)
    # Keep both N directions and all three word conditions on the same GPU part.
    groups = list(bundles.values())
    rng.shuffle(groups)
    prompts, keys = [], []
    for group in groups:
        if len(group) != 6:
            raise ValueError("Incomplete six-way match")
        rng.shuffle(group)
        for prompt, key in group:
            ident = f"e6_{len(keys):04d}"
            prompts.append(dict(id=ident, **prompt))
            keys.append(dict(id=ident, **key))
    if len(keys) != SIZE or len({p["prompt"] for p in prompts}) != SIZE:
        raise ValueError("Missing or duplicate prompts")
    return prompts, keys


def prepare(folder, seed):
    prompts, keys = generate(seed)
    folder.mkdir(parents=True, exist_ok=True)
    write_rows(folder / "prompts.jsonl", prompts)
    write_rows(folder / "key.jsonl", keys)
    write_json(folder / "dataset.json", dict(stage=STAGE, graph_seed=seed, size=SIZE,
               prompts=digest(folder / "prompts.jsonl"), key=digest(folder / "key.jsonl")))
    print(f"Verified {SIZE} prompts, 96 graphs, 16 vocabulary blocks in {folder}")


def summarize(rows):
    groups = defaultdict(dict)
    for r in rows:
        key = r["pair"], r["regime"], r["dr"], r["dn"]
        if r["role"] in groups[key]:
            raise ValueError("Duplicate word role")
        groups[key][r["role"]] = r
    if set(groups) != set(product(range(96), REGIMES, R_OFFSETS, N_OFFSETS)):
        raise ValueError("Missing or unexpected layouts")
    if any(set(g) != set(WORDS) for g in groups.values()):
        raise ValueError("Incomplete word triple")
    by_slice = defaultdict(lambda: defaultdict(list))
    order = defaultdict(lambda: defaultdict(list))
    metrics = ("correct", "switch", "p_rival")
    for (pair, regime, dr, dn), g in groups.items():
        ref = g["neutral"]
        block = ref["block"]
        if any(any(r[k] != ref[k] for k in ("block", "gold", "rival_path", "prefix", "input_tokens"))
               for r in g.values()):
            raise ValueError("Word conditions are not matched")
        if dn > 0:
            continue
        other = groups[pair, regime, dr, -dn]
        if any(ref[k] != other["neutral"][k] for k in ("block", "prefix", "input_tokens")):
            raise ValueError("N placement changed the supplied prefix or token count")
        if regime in SHUFFLED and ref["gold"] != other["neutral"]["gold"]:
            raise ValueError("Shuffled placement changed the expected proof")
        for m in metrics:
            def effect(cell, role):
                baseline = cell["neutral"][m]
                if role == "pooled":
                    return (cell["aligned"][m]+cell["exception"][m])/2 - baseline
                return cell[role][m] - baseline

            labels = [(regime, "pooled")]
            if regime in SHUFFLED:
                labels.extend([("shuffled", role) for role in ("pooled","aligned","exception")])
                labels.extend([(f"depth {ref['depth']}", "pooled"), (f"distance {abs(dn)}", "pooled")])
            for label, role in labels:
                before, after = effect(g, role), effect(other, role)
                by_slice[m, label, role][block].append((before, after))
            if regime in SHUFFLED and dr > 0:
                # The Experiment 05 order contrast uses N later minus earlier.
                value = mean((other[w][m] - groups[pair, regime, -dr, -dn][w][m])
                             - (g[w][m] - groups[pair, regime, -dr, dn][w][m]) for w in WORDS)
                order[m][block].append(value)
    contrasts = []
    for (m, label, role), blocks in sorted(by_slice.items()):
        before, after, delta = (defaultdict(list) for _ in range(3))
        for b, values in blocks.items():
            for x, y in values:
                before[b].append(x)
                after[b].append(y)
                delta[b].append(x-y)
        contrasts.append(dict(metric=m, subset=label, role=role,
                              before=estimate(before), after=estimate(after), difference=estimate(delta),
                              blocks=[mean(delta[b]) for b in sorted(delta)]))
    # Compare block effects directly rather than comparing separate intervals.
    comparisons = []
    for m in metrics:
        def values(label, role="pooled"):
            return next(c["blocks"] for c in contrasts if
                        (c["metric"], c["subset"], c["role"]) == (m, label, role))
        for name, a, b in (
            ("Shuffled minus positional", values("shuffled"), values("positional")),
            ("Lower minus higher ID", values("lower"), values("higher")),
            ("Aligned minus exception", values("shuffled","aligned"), values("shuffled","exception"))):
            comparisons.append(dict(metric=m, label=name,
                                    **estimate({i: [x-y] for i,(x,y) in enumerate(zip(a,b))})))
        comparisons.append(dict(metric=m, label="R movement, N later minus earlier", **estimate(order[m])))
    cells = []
    for regime, earlier, role in product(REGIMES, (True, False), WORDS):
        group = [r for r in rows if (r["regime"], r["dn"]<0, r["role"]) == (regime, earlier, role)]
        cells.append(dict(regime=regime, earlier=earlier, role=role, n=len(group),
                          **{k:sum(r[k] for r in group) for k in ("correct","switch","next_ok","invalid","hit_limit")},
                          **{k:mean(r[k] for r in group) for k in ("p_rival","p_next","mass")}))
    primary = next(c for c in contrasts if (c["metric"], c["subset"], c["role"]) ==
                   ("correct","shuffled","pooled"))
    return dict(primary=primary, contrasts=contrasts, comparisons=comparisons, cells=cells)


def fmt(result):
    lo, hi = result["interval95"]
    return f"{100*result['estimate']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]"


def render(summary):
    primary = summary["primary"]
    lines = ["# Experiment 06 · Familiarity and continuation position", "",
             "## Primary comparison", "",
             "Exact completion with shuffled IDs. Semantic gain averages the two familiar conditions "
             "and subtracts the neutral condition. Positive differences favor an earlier continuation.", "",
             f"- N before S — {fmt(primary['before'])} pp",
             f"- N after S — {fmt(primary['after'])} pp",
             f"- **Before minus after — {fmt(primary['difference'])} pp**",
             f"- Positive in {sum(v>0 for v in primary['blocks'])}/16 vocabulary blocks. "
             f"Ties in {primary['blocks'].count(0)}/16.", "",
             "Paired 95% percentile intervals use 5,000 draws over 16 vocabulary blocks. "
             "All other comparisons are secondary and unadjusted. Capped and malformed replies remain in denominators.", "",
             "## Matched word effects", "",
             "Aligned favors S. Exception favors R. Pooled averages both. All subtract the same neutral word condition. "
             "Depth, distance and role splits use shuffled IDs. Negative switching effects mean fewer jumps to R.", "",
             "| Measure | Subset | Familiar role | N before S (pp) | N after S (pp) | Before minus after (pp) |",
             "|---|---|---|---:|---:|---:|"]
    names = dict(correct="Exact", switch="Switch", p_rival="P(R)")
    for c in summary["contrasts"]:
        vals = " | ".join(fmt(c[k]) for k in ("before","after","difference"))
        lines.append(f"| {names[c['metric']]} | {c['subset']} | {c['role']} | {vals} |")
    lines += ["", "## Direct comparisons", "",
              "The first three rows per outcome compare the before-minus-after gains. "
              "R movement instead measures the effect of moving R after S with N later minus that effect with N earlier, "
              "averaging all three word conditions under shuffled IDs.", "",
              "| Measure | Contrast | Estimate (pp) |", "|---|---|---:|"]
    for c in summary["comparisons"]:
        lines.append(f"| {names[c['metric']]} | {c['label']} | {fmt(c)} |")
    lines += ["", "## Cell counts and rates", "",
              "Lower and higher refer to the ID of N relative to S. In positional layouts every ID equals its line number. "
              "P(R) and P(N) normalize over listed ID strings. Mass is their total raw probability across all listed IDs.", "",
              "| IDs | N | Word | Trials | Exact | Switch | Correct next | P(R) | P(N) | Mass | Invalid | Capped |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for c in summary["cells"]:
        side = "before" if c["earlier"] else "after"
        rates = " | ".join(f"{c[k]/c['n']:.1%}" for k in ("correct","switch","next_ok"))
        lines.append(f"| {c['regime']} | {side} | {c['role']} | {c['n']} | {rates} | {c['p_rival']:.1%} | "
                     f"{c['p_next']:.1%} | {c['mass']:.1%} | {c['invalid']} | {c['hit_limit']} |")
    return "\n".join(lines)+"\n"


def report(folder, out, *, merge=False):
    sig = json.loads((out / "manifest.json").read_text())["signature"]
    meta = sig["dataset"]
    if (sig["parts"] != PARTS or meta["stage"] != STAGE or meta["size"] != SIZE
            or meta["graph_seed"] != sig["config"]["graph_seed"]
            or meta["prompts"] != digest(folder / "prompts.jsonl")
            or meta["key"] != digest(folder / "key.jsonl")):
        raise ValueError("Experiment 06 manifest mismatch")
    keys = read_rows(folder / "key.jsonl")
    if merge:
        replies = []
        for part in range(PARTS):
            file = out / f"part-{part}.jsonl"
            if not file.exists() or len(batch := read_rows(file)) < SIZE//PARTS:
                print(f"Waiting for part {part}. The last completed task will write the report.")
                return False
            if len(batch) != SIZE//PARTS:
                raise ValueError("Unexpected part size")
            replies.extend(batch)
    else:
        replies = read_rows(out / "replies.jsonl")
    if len(keys) != SIZE or [k["id"] for k in keys] != [r["id"] for r in replies]:
        raise ValueError("Incomplete or out-of-order replies")
    rows = [dict(score(k, r), input_tokens=r["input_tokens"]) for k,r in zip(keys, replies)]
    summary = summarize(rows)
    text = render(summary)
    if merge:
        write_rows(out / "replies.jsonl", replies)
    write_rows(out / "scored.jsonl", rows)
    write_json(out / "summary.json", summary)
    (out / "report.md").write_text(text)
    print(text)
    return True


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=CONFIG)
    cli.add_argument("--data", type=Path, default=DATA)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--merge", type=Path)
    mode.add_argument("--report", type=Path)
    args = cli.parse_args()
    if args.merge or args.report:
        report(args.data, args.merge or args.report, merge=bool(args.merge))
    else:
        prepare(args.data, load_config(args.config)["graph_seed"])


if __name__ == "__main__":
    main()
