"""Audit the original frozen pilot and derive matched subsets without editing it."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

from pilot import DEMOS, TEST
from .io import read_rows, write_rows, digest, write_json


def solve(text):
    """Independent breadth-first traversal of the actual rendered puzzle."""
    head, *rules, end = text.splitlines()
    start, goal = re.fullmatch(r"Start: (.+)\. Goal: (.+)\.", head).groups()
    outgoing = defaultdict(list)
    for i, line in enumerate(rules, 1):
        a, b = re.fullmatch(rf"{i}\. Anything labeled (.+) also has the label (.+)\.", line).groups()
        outgoing[a].append((i, b))
    frontier = [(start, [])]
    solutions = []
    while frontier:
        following = []
        for node, path in frontier:
            if node == goal:
                solutions.append(path)
            elif len(path) >= len(rules):
                raise ValueError("Cycle detected")
            else:
                following.extend((dest, path + [i]) for i, dest in outgoing[node])
        frontier = following
    if len(solutions) != 1 or len(outgoing[start]) != 2:
        raise ValueError("Expected exactly one proof and two first rules")
    return start, dict(outgoing[start]), solutions[0], end


def check(condition, ident):
    if not condition:
        raise ValueError(f"Invalid pilot structure at {ident}")


def audit(src):
    prompts = read_rows(src / "prompts.jsonl")
    keys = {r["id"]: r for r in read_rows(src / "key.jsonl")}
    check(len(prompts) == len(keys) == len({p["prompt"] for p in prompts}) == 576, src)
    grouped = defaultdict(dict)
    histories = {}
    items = {}
    for p in prompts:
        ident = p["id"]
        k = keys[ident]
        check(set(p) == {"id", "prompt"}, ident)
        header, *demos, question = p["prompt"].split("\n\n")
        check(len(demos) == 8, ident)
        pair, n, control, positive = (k[x] for x in ("pair","count","neutral","aligned"))
        check(histories.setdefault((pair, n), demos) == demos, ident)
        check(items.setdefault((pair, control, positive), question) == question, ident)
        matches = 0
        names = []
        for demo in demos:
            name, branches, path, answer = solve(demo)
            names.append(name)
            check(answer.startswith("Proof: ") and json.loads(answer[7:]) == path, ident)
            matches += branches[path[0]] == dict(DEMOS)[name]
        check(matches == n and set(names) == set(dict(DEMOS)), ident)
        name, branches, path, answer = solve(question)
        check(answer == "Proof:" and path == k["gold"] and len(path) == k["depth"], ident)
        check(set(branches) == {k["cue"], k["other"]}, ident)
        check((path[0] == k["cue"]) == positive and branches[k["cue"]] == k["category"], ident)
        check((dict(TEST)[name] in branches.values()) == (not control), ident)
        check(TEST[pair] == (k["base_word"], k["category"]), ident)
        grouped[pair, n, control][positive] = question
    check(len(grouped) == 288 and set(keys) == {p["id"] for p in prompts}, src)
    for group, rows in grouped.items():
        left, right = rows[True], rows[False]
        check(Counter(left.split()) == Counter(right.split()), group)
        check(sum(a != b for a,b in zip(left.splitlines(), right.splitlines())) == 2, group)
    return prompts, keys


def prepare(src, output):
    prompts, keys = audit(src)
    for stage in ("smoke", "pilot", "zero"):
        selected, labels = [], []
        for p in prompts:
            key = keys[p["id"]].copy()
            if stage == "smoke" and key["pair"] not in (0, 3):
                continue
            if stage == "zero":
                if key["count"] != 4:
                    continue
                header, *_, target = p["prompt"].split("\n\n")
                key.update(count=0, id="z" + key["id"][1:])
                p = dict(id=key["id"], prompt=header + "\n\n" + target)
            selected.append(p)
            labels.append(key)
        folder = output / stage
        folder.mkdir(parents=True, exist_ok=True)
        write_rows(folder / "prompts.jsonl", selected)
        write_rows(folder / "key.jsonl", labels)
        write_json(folder / "dataset.json", dict(stage=stage, size=len(labels),
                   prompts=digest(folder / "prompts.jsonl"), key=digest(folder / "key.jsonl")))
        print(f"{stage:6} {len(labels):3} verified prompts in {folder}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, default=Path("pilot_data"))
    cli.add_argument("--output", type=Path, default=Path("build"))
    args = cli.parse_args()
    prepare(args.source, args.output)
