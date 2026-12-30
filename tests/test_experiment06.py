from collections import Counter, defaultdict
from itertools import product
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pilot import TEST, DEMOS
from study import experiment06 as exp
from study import next_rule
from study.io import read_rows, write_json, write_rows


def reply(k):
    # Only the familiar correct start helps, only in shuffled layouts with early N.
    good = k["role"] == "aligned" and k["dn"] < 0 and k["regime"] in exp.SHUFFLED
    tail = k["gold"][1:] if good else k["rival_path"]
    n = 4*k["depth"]
    logps = {str(i): math.log(.6 if i == tail[0] else .3/(n-1)) for i in range(1, n+1)}
    return dict(id=k["id"], prefix=f"[{k['gold'][0]},", response=json.dumps(tail)[1:]+"<|im_end|>\n",
                hit_limit=False, input_tokens=500, rule_logprobs=logps)


class Experiment06(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.folder = Path(tmp.name)
        exp.prepare(cls.folder, 610417)
        cls.prompts = read_rows(cls.folder/"prompts.jsonl")
        cls.keys = read_rows(cls.folder/"key.jsonl")

    def test_graphs_and_word_rotation(self):
        self.assertEqual(exp.generate(610417), (self.prompts, self.keys))
        self.assertEqual(len(self.keys), 6912)
        vocab = dict(pair for block in exp.BLOCKS for pair in block)
        self.assertEqual(len(vocab), 48)
        self.assertFalse(set(vocab).intersection(dict(TEST + DEMOS)))
        frequencies = Counter()
        base = {}
        maps = {}
        shuffled = {}
        for p,k in zip(self.prompts, self.keys):
            self.assertEqual(set(p), {"id","prompt","prefix"})
            self.assertEqual(p["id"], k["id"])
            start, goal, edges = exp.parse_graph(p["prompt"].split("\n\n")[1])
            self.assertEqual(next_rule.candidate_ids(p["prompt"]), sorted(edges))
            s, n = k["gold"][:2]
            r = k["rival"]
            self.assertEqual(p["prefix"], f"[{s},")
            self.assertEqual(k["word"], start)
            self.assertEqual(exp.chain(edges,s),k["gold"])
            self.assertEqual(edges[k["gold"][-1]][1], goal)
            self.assertNotEqual(edges[k["rival_path"][-1]][1], goal)
            self.assertEqual([list(edges).index(i)+1 for i in (s,r,n)],
                             [k["center"], k["center"]+k["dr"], k["center"]+k["dn"]])
            self.assertEqual(edges[s][1]==vocab[start], k["role"]=="aligned")
            self.assertEqual(edges[r][1]==vocab[start], k["role"]=="exception")
            frequencies[start, k["depth"], k["role"]] += 1
            shape = [(None if a==start else a,b) for a,b in edges.values()]
            layout = k["pair"], k["dr"], k["dn"]
            self.assertEqual(base.setdefault(layout, shape), shape)
            maps[layout,k["regime"]] = list(edges)
            if k["regime"] == "positional":
                self.assertEqual(list(edges), sorted(edges))
            else:
                self.assertEqual(n<s, k["regime"]=="lower")
                self.assertEqual(len({len(str(i)) for i in (s,n,r)}),1)
                ids = k["pair"],k["regime"]
                fixed = k["gold"], k["rival_path"]
                self.assertEqual(shuffled.setdefault(ids, fixed), fixed)
        self.assertEqual(frequencies, Counter({cell:24 for cell in product(vocab, exp.DEPTHS, exp.WORDS)}))
        for layout in base:
            a,b = maps[layout,"lower"],maps[layout,"higher"]
            self.assertEqual(sum(i!=j for i,j in zip(a,b)),2)

    def test_matched_bundles(self):
        self.assertEqual(exp.SIZE % (6*exp.PARTS),0)
        for i in range(0,exp.SIZE,6):
            bundle = self.keys[i:i+6]
            self.assertEqual(len({(r["pair"], r["dr"], abs(r["dn"]), r["regime"]) for r in bundle}),1)
            self.assertEqual({(r["dn"]<0,r["role"]) for r in bundle},
                             set(product((True,False), exp.WORDS)))

    def test_primary_and_resume_merge(self):
        out = self.folder/"results"
        out.mkdir()
        meta = json.loads((self.folder/"dataset.json").read_text())
        write_json(out/"manifest.json",dict(signature=dict(dataset=meta,config=dict(graph_seed=610417),
                                                           parts=exp.PARTS)))
        size = exp.SIZE//exp.PARTS
        with patch("builtins.print"):
            for i in reversed(range(exp.PARTS)):
                part = [reply(k) for k in self.keys[i*size:(i+1)*size]]
                if i==0:
                    write_rows(out/"part-0.jsonl", part[:-2])
                    self.assertFalse(exp.report(self.folder, out, merge=True))
                    self.assertFalse((out/"report.md").exists())
                write_rows(out/f"part-{i}.jsonl", part)
                self.assertEqual(exp.report(self.folder, out, merge=True), i==0)
            report = (out/"report.md").read_text()
            exp.report(self.folder, out)
            self.assertEqual(report, (out/"report.md").read_text())
        summary = json.loads((out/"summary.json").read_text())
        self.assertEqual(summary["primary"]["difference"], dict(estimate=.5,interval95=[.5,.5]))
        self.assertEqual(summary["primary"]["after"]["estimate"],0)
        self.assertEqual(len(summary["cells"]),18)
        self.assertTrue(all(c["n"]==384 for c in summary["cells"]))
        comps = {(c["metric"],c["label"]): c["estimate"] for c in summary["comparisons"]}
        self.assertEqual(comps["correct","Aligned minus exception"],1)
        self.assertEqual(comps["correct","Shuffled minus positional"],.5)
        self.assertEqual(comps["switch","Lower minus higher ID"],0)
        rows = read_rows(out/"scored.jsonl")
        with self.assertRaises(ValueError):
            exp.summarize(rows[:-1])
        with self.assertRaises(ValueError):
            exp.summarize(rows + [rows[0]])
        with self.assertRaises(ValueError):
            exp.summarize([dict(rows[0],input_tokens=505)]+rows[1:])
        write_rows(out/"part-0.jsonl", list(reversed(part)))
        with self.assertRaises(ValueError):
            exp.report(self.folder,out,merge=True)

    def test_pure_order_effect(self):
        rows = []
        for k in self.keys:
            switch = k["dr"]>0 and k["dn"]>0
            rows.append(dict(k, prefix=f"[{k['gold'][0]},", input_tokens=400, switch=switch,
                             correct=not switch, p_rival=float(switch), p_next=float(not switch),
                             next_ok=not switch, mass=1., invalid=False, hit_limit=False))
        summary = exp.summarize(rows)
        self.assertEqual(summary["primary"]["difference"]["estimate"],0)
        movement = {c["metric"]:c["estimate"] for c in summary["comparisons"] if c["label"].startswith("R movement")}
        self.assertEqual(movement, dict(correct=-1,switch=1,p_rival=1))
