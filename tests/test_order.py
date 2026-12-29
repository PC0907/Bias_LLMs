from pathlib import Path
import tempfile
import unittest

from study import order, order_diagnostics
from study.diagnose import trace
from study.io import read_rows
from study.report import evaluate


class Order(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        folder = Path(tmp.name)
        order.prepare(folder)
        cls.keys = read_rows(folder / "key.jsonl")
        cls.prompts = {p["id"]: p["prompt"] for p in read_rows(folder / "prompts.jsonl")}

    def simulate(self, policy):
        replies = [dict(id=k["id"], response=policy(k)) for k in self.keys]
        return [order.measure(r) for r in evaluate(self.keys, replies)]

    def test_graph_invariance(self):
        original = {}
        for p in read_rows("pilot_data/prompts.jsonl"):
            header, *_, target = p["prompt"].split("\n\n")
            original[header + "\n\n" + target] = True
        self.assertEqual(len(set(self.prompts.values()) & set(original)), 192)
        graphs = set()
        for k in self.keys:
            head, *rules, end = self.prompts[k["id"]].split("\n\n")[-1].splitlines()
            facts = [rule.split(". ", 1)[1] for rule in rules]
            graphs.add((head, tuple(sorted(facts))))
            self.assertEqual(facts.index(next(f for f in facts if f.endswith(
                f"the label {k['category']}."))) + 1,
                min(k["cue"], k["other"]) if k["cue_first"] else max(k["cue"], k["other"]))
        self.assertEqual(len(graphs), 192)

    def test_position_and_number_policies(self):
        earlier = self.simulate(lambda k: [k["cue"] if k["cue_first"] else k["other"]])
        smaller = self.simulate(lambda k: [min(k["cue"], k["other"])])
        self.assertTrue(all(r["early"] for r in earlier))
        self.assertTrue(all(r["low"] for r in smaller))
        for rows, first, low in ((earlier, "+100.0", "+0.0"), (smaller, "+0.0", "+100.0")):
            report = order.render(rows)
            self.assertIn(f"first minus second — {first} pp", report)
            self.assertIn(f"lower minus higher numbered — {low} pp", report)
            self.assertIn("0/384 pairs", report)
        with self.assertRaises(ValueError):
            order.render(smaller[:-1])

    def test_proof_and_transition_checks(self):
        oracle = self.simulate(lambda k: k["gold"])
        self.assertIn("384/384 pairs", order.render(oracle))
        for r in oracle:
            prompt = self.prompts[r["id"]]
            self.assertEqual(trace(prompt, r)["failure"], "complete")
            both = dict(r, response=[r["cue"], r["other"]])
            diagnostic = trace(prompt, both)
            self.assertTrue(order.measure(both)["both_starts"])
            self.assertEqual((diagnostic["failure"], diagnostic["prefix"]), ("disconnected", 1))
        self.assertTrue(all(r["unusable"] for r in self.simulate(lambda k: "oops")))

    def test_matched_diagnostics(self):
        def policy(k):
            if not k["neutral"]:
                return k["gold"]
            if k["aligned"]:
                return [k["other"], *k["gold"]]
            return k["gold"][:1]

        rows = self.simulate(policy)
        pairs = order_diagnostics.match(rows)
        self.assertEqual(order_diagnostics.split_wins(pairs), [192, 0, 192, 0])
        self.assertEqual(sum(c["extra_start"] for s, c in pairs), 192)
        self.assertFalse(any(c["correct"] for s, c in pairs))
        report = order_diagnostics.render(rows)
        self.assertIn("Two correct starts | 192/192 (100.0%) | 0/192", report)
        self.assertIn("Either pattern | 384/384 (100.0%) | 192/384", report)
        with self.assertRaises(ValueError):
            order_diagnostics.match(rows[:-1])
        with self.assertRaises(ValueError):
            order_diagnostics.match(rows + rows[:1])
