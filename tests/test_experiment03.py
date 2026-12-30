import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from study import experiment03 as exp
from study import experiment03_diagnostics as diag
from study.io import read_rows, write_json, write_rows


def oracle(k):
    seq = k["gold"][:1] if k["task"] == "choice" else k["gold"]
    prefix = exp.prefix_for(k["task"], k["gold"])
    return dict(id=k["id"], prefix=prefix, response=json.dumps(seq).removeprefix(prefix) + "<|im_end|>\n",
                hit_limit=False)


class Experiment03(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.folder = Path(temp.name)
        exp.prepare(cls.folder, 310417)
        cls.keys = read_rows(cls.folder / "key.jsonl")
        cls.prompts = read_rows(cls.folder / "prompts.jsonl")
        cls.rows = [exp.score(k, oracle(k)) for k in cls.keys]

    def test_matched_inputs(self):
        self.assertEqual(len(self.keys), 2304)
        self.assertEqual((self.prompts, self.keys), exp.generate(310417))
        tasks = {}
        for k, p in zip(self.keys, self.prompts):
            self.assertEqual(set(p), {"id", "prompt", "prefix"})
            self.assertEqual(k["id"], p["id"])
            self.assertEqual(p["prefix"], oracle(k)["prefix"])
            group = (k["pair"], k["aligned"], k["cue_first"], k["cue_low"], k["neutral"])
            tasks.setdefault(group, {})[k["task"]] = p["prompt"]
        for t in tasks.values():
            self.assertEqual(t["free"], t["forced"])
            self.assertEqual(t["free"].split("\n\n")[-1], t["choice"].split("\n\n")[-1])
        for a, b in zip(self.keys[::2], self.keys[1::2]):
            self.assertNotEqual(a["neutral"], b["neutral"])
            for name in ("pair", "aligned", "cue_first", "cue_low", "task", "gold"):
                self.assertEqual(a[name], b[name])

    def test_oracle_and_reporting(self):
        meta = json.loads((self.folder / "dataset.json").read_text())
        write_json(self.folder / "manifest.json", dict(signature=dict(
            dataset=meta, config=dict(graph_seed=310417))))
        replies = [oracle(k) for k in reversed(self.keys)]
        write_rows(self.folder / "replies.jsonl", replies)
        scored = exp.load_scored(self.folder, self.folder)
        self.assertEqual(self.rows, scored)
        summary = exp.summarize(scored)
        self.assertEqual(len(summary["cells"]), 6)
        self.assertTrue(all(c["correct"] == 384 and c["both"] == 192 for c in summary["cells"]))
        self.assertTrue(all(e["interval95"] == [0, 0] for e in summary["effects"]))
        self.assertIn("384/384", exp.render(summary))
        write_rows(self.folder / "replies.jsonl", replies[:-1])
        with self.assertRaises(ValueError):
            exp.load_scored(self.folder, self.folder)
        with self.assertRaises(ValueError):
            exp.summarize(scored[:-1])

    def test_task_specific_failures(self):
        forced = next(k for k in self.keys if k["task"] == "forced")
        r = oracle(forced)
        self.assertIsNone(exp.score(forced, r)["first_ok"])
        self.assertTrue(exp.score(forced, r)["next_ok"])
        # A new full array, a repeated first step and a truncated tail all fail.
        for response in [json.dumps(forced["gold"]), json.dumps(forced["gold"])[1:], ""]:
            self.assertFalse(exp.score(forced, dict(r, response=response))["correct"])
        with self.assertRaises(ValueError):
            exp.score(forced, dict(r, prefix=""))
        choice = next(k for k in self.keys if k["task"] == "choice")
        for value in (choice["gold"], choice["gold"][0], [True], []):
            result = exp.score(choice, dict(oracle(choice), response=json.dumps(value)))
            self.assertEqual(result["error"], "format")
        free = next(k for k in self.keys if k["task"] == "free")
        self.assertEqual(exp.score(free, dict(oracle(free), response=json.dumps(
            free["gold"][:1])))["error"], "later_step")

    def test_always_choose_cue(self):
        rows = [exp.score(k, dict(oracle(k), response=json.dumps([k["cue"]])))
                if k["task"] == "choice" else exp.score(k, oracle(k)) for k in self.keys]
        summary = exp.summarize(rows)
        for cell in summary["cells"]:
            if cell["task"] == "choice":
                self.assertEqual((cell["correct"], cell["both"]), (192, 0))

    def test_paired_contrast_direction(self):
        # Semantic advantage only for free proofs with aligned cues.
        rows = [exp.score(k, dict(oracle(k), response="[]"))
                if k["task"] == "free" and k["neutral"] and k["aligned"] else r
                for k, r in zip(self.keys, self.rows)]
        contrasts = exp.summarize(rows)["contrasts"]
        self.assertEqual([c["difference"] for c in contrasts], [0.5, 1, 0, 1])
        self.assertEqual(contrasts[0]["interval95"], [0.5, 0.5])

    def test_competing_start_trace(self):
        i = next(i for i, k in enumerate(self.keys) if k["task"] == "forced")
        k = self.keys[i]
        prompt = self.prompts[i]["prompt"]
        rival = k["other"] if k["aligned"] else k["cue"]
        competing = next(t for t in self.keys if t["pair"] == k["pair"]
                         and t["cue_low"] == k["cue_low"] and t["aligned"] != k["aligned"])
        self.assertEqual(rival, competing["gold"][0])
        tail = json.dumps([rival, competing["gold"][1], 999])[1:]
        switched = exp.score(k, dict(oracle(k), response=tail))
        self.assertEqual(diag.trace_second_start(prompt, switched), (2, 3))
        self.assertTrue(diag.annotate(switched)["restart"])
        self.assertIsNone(diag.trace_second_start(prompt, self.rows[i]))

    def test_display_contrast(self):
        forced = [diag.annotate(r) for r in self.rows if r["task"] == "forced"]
        for r in forced:
            r["restart"] = r["cue_first"] == r["aligned"]
        self.assertEqual(diag.contrast(forced, "restart"), "-100.0 [-100.0, -100.0]")
        self.assertEqual(diag.contrast(forced, "restart", True), "+0.0 [+0.0, +0.0]")


@unittest.skipUnless(all(importlib.util.find_spec(p) for p in ("torch", "transformers", "tokenizers")),
                     "Optional inference dependencies absent")
class TestPrefill(unittest.TestCase):
    def test_prefix_is_input_only(self):
        import torch
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
        from study.run import chat_inputs, generate
        backend = Tokenizer(models.WordLevel(
            {"[UNK]": 0, "[PAD]": 1, "[EOS]": 2, "puzzle": 3, "[12,": 4, "answer": 5}, unk_token="[UNK]"))
        backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        tok = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="[PAD]",
                                      unk_token="[UNK]", eos_token="[EOS]", padding_side="left")
        tok.chat_template = "{{ messages[0]['content'] }} answer"
        batch = [dict(id="f", prompt="puzzle", prefix="[12,"),
                 dict(id="g", prompt="puzzle puzzle puzzle", prefix="")]
        inp = chat_inputs(tok, batch, False)
        self.assertEqual(inp["input_ids"].tolist(), [[1, 3, 5, 4], [3, 3, 3, 5]])
        self.assertEqual(inp["attention_mask"].tolist(), [[0, 1, 1, 1], [1, 1, 1, 1]])
        torch.manual_seed(417)
        model = Qwen2ForCausalLM(Qwen2Config(
            vocab_size=6, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
            pad_token_id=1, eos_token_id=2, bos_token_id=0)).eval()
        replies = generate(model, tok, batch, 1, enable_thinking=False)
        self.assertEqual([r["input_tokens"] for r in replies], [3, 4])
        self.assertEqual(replies[0]["prefix"], "[12,")
        self.assertLessEqual(len(tok.encode(replies[0]["response"], add_special_tokens=False)), 1)
