"""Offline matched proof pilot. Generate prompts, or score independent model replies."""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

# Plural labels are used in universal rules. No demo target occurs in the test set.
DEMOS = [
    ("roses", "flowers"), ("pianos", "instruments"), ("rubies", "gems"),
    ("triangles", "shapes"), ("trains", "vehicles"), ("boots", "footwear"),
    ("oak trees", "plants"), ("castles", "buildings"),
]
GROUPS = {
    "birds": "robins sparrows owls", "fruits": "apples pears bananas",
    "tools": "hammers screwdrivers saws", "insects": "ants bees beetles",
    "metals": "gold silver copper", "sports": "soccer tennis golf",
    "mammals": "dogs whales rabbits", "colors": "red blue green",
    "fish": "salmon trout sardines", "vegetables": "carrots onions cabbages",
    "furniture": "chairs sofas desks", "reptiles": "snakes lizards crocodiles",
    "planets": "Jupiter Saturn Mars", "beverages": "tea lemonade coffee",
    "languages": "Spanish Hindi Arabic", "fabrics": "silk linen velvet",
}
TEST = [(word, group) for group, words in GROUPS.items() for word in words.split()]
HEADER = """Each puzzle is a separate fictional classification system. Treat every listed rule as true, even if surprising. Use only these rules. Find the chain of rules from the given starting label to the requested goal. Return only the rule numbers in order as a JSON array, without any explanation."""
# The first two chains share the start, the other two start elsewhere.
# The goal can be reached from two sources. Only one path connects start to goal.
def puzzle(seed, item, depth, aligned, neutral=False):
    rnd = random.Random(seed)
    start, associated = item
    # Rotate within the same vocabulary so category frequencies cannot reveal
    # whether a branch is favored. Keep all category labels in the control.
    if item in DEMOS:
        vocab = [group for _,group in DEMOS]
        offsets = (0, 3, 5, 7)
    else:
        vocab = list(GROUPS)
        rep = GROUPS[associated].split().index(start)
        offsets = (0, 5 + 3*rep, 4, 12)
        if neutral:
            # Permute the starting words across categories, retaining the same
            # marginal vocabulary, with no correct real-world category available.
            start = GROUPS[vocab[(vocab.index(associated)+2) % len(vocab)]].split()[rep]
    labels = [vocab[(vocab.index(associated)+j) % len(vocab)] for j in offsets]
    names = iter(rnd.sample([f"class {i}" for i in range(100, 1000)], 4*depth))
    goal, wrong, decoy = next(names), next(names), next(names)
    paths = [[start if i < 2 else decoy, label] +
             [next(names) for _ in range(depth-2)] + [goal if i%2 == 0 else wrong]
             for i, label in enumerate(labels)]
    edges = [(row[j], row[j+1]) for row in paths for j in range(depth)]
    if not aligned:
        # Swap only the destinations of two rules. Preserve IDs and word counts.
        i = (depth-1)//2
        edges[i], edges[i+depth] = ((edges[i][0], edges[i+depth][1]),
                                    (edges[i+depth][0], edges[i][1]))
    rnd.shuffle(edges)
    rules = [f"{i}. Anything labeled {a} also has the label {b}."
             for i, (a,b) in enumerate(edges, 1)]
    prompt = "\n".join([f"Start: {start}. Goal: {goal}."] + rules + ["Proof:"])
    # Find every valid chain from the rendered graph, independently of the swap.
    def solve(node):
        if node == goal:
            yield []
            return
        for number, (a,b) in enumerate(edges, 1):
            if node == a:
                for tail in solve(b):
                    yield [number]+tail
    solutions = list(solve(start))
    assert len(solutions) == 1 and len(solutions[0]) == depth
    cue_id = edges.index((start, labels[0])) + 1
    alternative = edges.index((start, labels[1])) + 1
    assert (solutions[0][0] == cue_id) == aligned
    return prompt, solutions[0], cue_id, alternative

def history(seed, count):
    # Block on whether the associated first rule is printed before its rival.
    rnd = random.Random(seed)
    items = rnd.sample(DEMOS, 8)
    blocks = {True: [], False: []}
    for i, item in enumerate(items):
        while True:
            s = rnd.getrandbits(64)
            _, _, a, b = puzzle(s, item, 3, True)
            if len(blocks[a < b]) < 4:
                blocks[a < b].append((i,s))
                break
    chosen = {}
    for block in blocks.values():
        rnd.shuffle(block)
        for j,(i,s) in enumerate(block):
            chosen[i] = (s, j < count//2)
    examples = []
    for i,item in enumerate(items):
        s, aligned = chosen[i]
        question, proof, _, _ = puzzle(s, item, 3, aligned)
        examples.append(question + " " + json.dumps(proof))
    return "\n\n".join(examples)

def generate(seed=417):
    rnd = random.Random(seed)
    rows = []
    for pair, item in enumerate(TEST):
        s, h = rnd.getrandbits(64), rnd.getrandbits(64)
        depth = 4 if pair % 2 == 0 else 6
        # Balance which first rule is printed earlier, within each depth.
        while True:
            _, _, a, b = puzzle(s, item, depth, True)
            if (a < b) == (pair % 4 < 2):
                break
            s = rnd.getrandbits(64)
        for count in (2,4,6):
            prefix = HEADER + "\n\n" + history(h, count)
            for neutral in (False,True):
                for aligned in (True,False):
                    question, gold, a, b = puzzle(s, item, depth, aligned, neutral)
                    prompt = prefix + "\n\n" + question
                    rows.append(dict(pair=pair, base_word=item[0], category=item[1], depth=depth,
                        count=count, neutral=neutral, aligned=aligned, gold=gold,
                        cue=a, other=b, prompt=prompt))
    rnd.shuffle(rows)
    for i,row in enumerate(rows):
        row["id"] = f"p{i:04}"
    return rows

def write_jsonl(path, rows):
    with path.open("x") as f:
        for row in rows:
            print(json.dumps(row), file=f)

def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

def score(keys, replies):
    answers = {r["id"]:r["response"] for r in replies}
    if len(answers) != len(replies) or answers.keys() != {k["id"] for k in keys}:
        raise ValueError("Expected exactly one reply per prompt ID, with no extra IDs.")
    results = defaultdict(dict)
    for k in keys:
        raw = answers[k["id"]]
        try:
            seq = json.loads(raw) if isinstance(raw, str) else raw
        except ValueError:
            seq = None
        valid = type(seq) is list and bool(seq) and all(type(x) is int for x in seq)
        first = seq[0] if valid else None
        results[k["neutral"], k["count"]][k["pair"], k["aligned"]] = (
            valid and seq == k["gold"], first == k["cue"],
            not valid, first == k["gold"][0])
    print("test       demo   path+  path-   both  balanced weighted firstA firstOK badJSON")
    for (neutral,count), group in sorted(results.items()):
        pairs = {i for i,_ in group}
        n = len(pairs)
        plus, minus = [sum(group[i,t][0] for i in pairs)/n for t in (True,False)]
        both = sum(group[i,True][0] and group[i,False][0] for i in pairs)/n
        weight = count/8
        stats = [plus,minus,both,(plus+minus)/2,weight*plus+(1-weight)*minus]
        for j in (1,3,2):
            stats.append(sum(v[j] for v in group.values())/len(group))
        print(f"{'control' if neutral else 'semantic':10} {count}/8  " +
              " ".join(f"{x:7.1%}" for x in stats))

if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--replies", type=Path, help="JSONL with id and response per row")
    args = cli.parse_args()
    key = args.directory / "key.jsonl"
    prompts = args.directory / "prompts.jsonl"
    if args.replies:
        score(read_jsonl(key), read_jsonl(args.replies))
    else:
        args.directory.mkdir(parents=True, exist_ok=True)
        if prompts.exists() or key.exists():
            cli.error("Use a fresh directory to avoid overwriting data.")
        rows = generate()
        write_jsonl(prompts, ({"id":r["id"],"prompt":r["prompt"]} for r in rows))
        write_jsonl(key, ({k:v for k,v in r.items() if k != "prompt"} for r in rows))
        print(f"Wrote {len(rows)} prompts and separate answer keys to {args.directory}.")
