from pathlib import Path
import tempfile
import unittest

from study.io import read_rows,digest
from study.prepare import prepare
from study.report import evaluate, summarize, render


class Pilot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.folder = Path(tmp.name)
        prepare(Path("pilot_data"), cls.folder)
        cls.keys = read_rows(cls.folder / "pilot/key.jsonl")

    def test_frozen(self):
        for name in ("prompts.jsonl", "key.jsonl"):
            self.assertEqual(digest(Path("pilot_data") / name),digest(self.folder / "pilot" / name))
        self.assertEqual(len(read_rows(self.folder / "smoke/key.jsonl")),24)
        zero = read_rows(self.folder / "zero/prompts.jsonl")
        self.assertEqual(len({p["prompt"] for p in zero}),192)
        self.assertTrue(all(p["prompt"].count("Proof:")==1 for p in zero))

    def test_oracle_and_combined(self):
        keys = self.keys + read_rows(self.folder / "zero/key.jsonl")
        replies = [dict(id=k["id"],response=k["gold"]) for k in keys]
        summary = summarize(evaluate(keys,replies))
        self.assertTrue(all(c["both"]==1 for c in summary["cells"]))
        self.assertEqual(len(summary["effects"]),17)
        self.assertTrue(all(e["interval95"]==[0,0] for e in summary["effects"].values()))
        self.assertIn("768 replies", render(summary,"oracle"))

    def test_shortcut(self):
        gold = {k["pair"]:k["gold"] for k in self.keys if k["aligned"]}
        replies = [dict(id=k["id"],response=gold[k["pair"]]) for k in self.keys]
        cells = summarize(evaluate(self.keys,replies))["cells"]
        for c in cells:
            self.assertEqual((c["both"], c["balanced"], c["first_cue"]), (0,0.5,1))

    def test_effect(self):
        gold = {(k["pair"], k["aligned"]):k["gold"] for k in self.keys}
        replies = [dict(id=k["id"], response=gold[k["pair"], k["count"]==6 and not k["neutral"]])
                   for k in self.keys]
        effects = summarize(evaluate(self.keys,replies))["effects"]
        self.assertEqual(next(iter(effects.values()))["estimate"],1)

    def test_qwen_turn_marker(self):
        key = next(k for k in self.keys if k["id"] == "p0128")
        raw = "[16, 13, 6, 2]<|im_end|>\n"
        result = evaluate([key], [dict(id=key["id"], response=raw)])[0]
        self.assertFalse(result["invalid"])
        self.assertEqual(result["correct"], key["gold"] == [16, 13, 6, 2])
        self.assertEqual(result["response"], raw)
        for bad in ("[1]<|im_end|> extra", "[1]<|im_end|><|im_end|>", "[1<|im_end|>]",
                    "[1] [2]<|im_end|>", "[true]<|im_end|>", "[]<|im_end|>"):
            with self.subTest(response=bad):
                row = evaluate([key], [dict(id=key["id"], response=bad)])[0]
                self.assertEqual(row["error"], "format")

    def test_bad_replies(self):
        k = self.keys[0]
        for bad in ["[true]", "[]", None, "no", [2.0]]:
            self.assertEqual(evaluate([k], [dict(id=k["id"],response=bad)])[0]["error"],"format")
        with self.assertRaises(ValueError):
            evaluate(self.keys, [])
        with self.assertRaises(ValueError):
            evaluate([k,k], [dict(id=k["id"],response=k["gold"])]*2)
