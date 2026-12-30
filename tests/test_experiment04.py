from collections import defaultdict
import json
from pathlib import Path
import tempfile
import unittest

from study import experiment04 as exp
from study.io import read_rows, write_json, write_rows


def answer(key, tail):
    return dict(id=key["id"], prefix=f"[{key['gold'][0]},",
                response=json.dumps(tail)[1:] + "<|im_end|>\n", hit_limit=False)


class Experiment04(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.folder = Path(temp.name)
        exp.prepare(cls.folder, 410417)
        cls.keys = read_rows(cls.folder / "key.jsonl")
        cls.prompts = read_rows(cls.folder / "prompts.jsonl")
        cls.replies = [answer(k, k["gold"][1:]) for k in cls.keys]

    def test_matched_inputs(self):
        self.assertEqual(len(self.keys), 2496)
        self.assertEqual((self.prompts, self.keys), exp.generate(410417))
        groups = defaultdict(dict)
        for k, p in zip(self.keys, self.prompts):
            self.assertEqual(p["id"], k["id"])
            self.assertEqual(set(p), {"id", "prefix", "prompt"})
            self.assertEqual(p["prefix"], f"[{k['gold'][0]},")
            target = p["prompt"].split("\n\n", 1)[1]
            groups[k["pair"], k["aligned"], k["neutral"]][k["condition"]] = (target, k)
        self.assertEqual(len(groups), 192)
        for g in groups.values():
            self.assertEqual(set(g), set(exp.CONDITIONS))
            original, k = g["baseline"]
            base = original.splitlines()
            rival = k["rival"]
            correct = k["gold"][0]
            self.assertEqual(abs(rival-correct), 3)
            for name, (target, item) in g.items():
                lines = target.splitlines()
                self.assertEqual(len(lines), len(base))
                self.assertEqual(k["gold"], item["gold"])
                for i in k["gold"] + k["rival_path"][1:]:
                    self.assertEqual(lines[i], base[i])
                changed = {i for i in range(len(base)) if base[i] != lines[i]}
                if name == "baseline":
                    self.assertFalse(changed)
                elif name == "removed":
                    self.assertEqual(changed, {rival})
                    self.assertEqual(lines[rival], "")
                elif name == "unrelated":
                    self.assertEqual(changed, {rival})
                elif name.startswith("swap_"):
                    d = exp.DISTANCES[name.split("_")[1]]
                    self.assertEqual(changed, {correct-d, correct+d})
                    self.assertEqual(sorted(lines), sorted(base))
                else:
                    kind, side, distance = name.split("_")
                    offset = exp.DISTANCES[distance] * (-1 if side == "before" else 1)
                    self.assertEqual(item["offset"], offset)
                    self.assertEqual(changed, {rival, correct+offset})
                    self.assertTrue(lines[correct+offset].startswith(f"{rival}. "))
                    reference = base if kind == "rival" else g["unrelated"][0].splitlines()
                    self.assertEqual(sorted(lines), sorted(reference))

    def test_scoring_and_manifest(self):
        meta = json.loads((self.folder / "dataset.json").read_text())
        write_json(self.folder / "manifest.json", dict(signature=dict(
            dataset=meta, config=dict(graph_seed=410417))))
        write_rows(self.folder / "replies.jsonl", reversed(self.replies))
        scored = exp.load_scored(self.folder, self.folder)
        summary = exp.summarize(scored)
        self.assertTrue(all(c["correct"] == 192 and not c["target_next"] for c in summary["cells"]))
        self.assertTrue(all(e["correct"]["interval95"] == [0, 0] for e in summary["effects"]))
        self.assertIn("192/192", exp.render(summary))
        with self.assertRaises(ValueError):
            exp.summarize(scored[:-1])
        write_rows(self.folder / "replies.jsonl", self.replies[:-1])
        with self.assertRaises(ValueError):
            exp.load_scored(self.folder, self.folder)

    def test_target_id_and_branch_following(self):
        for name in ("baseline", "unrelated", "removed", "rival_after_far"):
            k = next(k for k in self.keys if k["condition"] == name)
            reply = answer(k, k["rival_path"])
            r = exp.score(k, reply)
            self.assertTrue(r["target_next"])
            self.assertFalse(r["correct"])
            for field in ("switch", "follow", "full_rival"):
                self.assertEqual(r[field], k["live"])
            self.assertTrue(exp.score(k, dict(reply, response=""))["invalid"])
            with self.assertRaises(ValueError):
                exp.score(k, dict(reply, prefix=""))

    def test_after_only_switch_policy(self):
        rows = [exp.score(k, answer(k, k["rival_path"])) if k["condition"].startswith("rival_after_")
                else exp.score(k, reply) for k, reply in zip(self.keys, self.replies)]
        effects = exp.summarize(rows)["effects"]
        self.assertEqual(effects[0]["target_next"]["estimate"], 1)
        self.assertEqual(effects[0]["correct"]["estimate"], -1)
        self.assertEqual(effects[1]["target_next"]["estimate"], 0)
        self.assertEqual(effects[2]["target_next"]["interval95"], [1, 1])
        self.assertEqual(effects[5]["target_next"]["estimate"], 0)
