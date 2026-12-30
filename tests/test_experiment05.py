from collections import Counter, defaultdict
import importlib.util
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from study import experiment05 as exp
from study import next_rule
from study.io import read_rows, write_json, write_rows


def reply(k, switch=False):
    tail = k["rival_path"] if switch else k["gold"][1:]
    n = 4*k["depth"]
    logps = {str(i): math.log(0.4 if i == tail[0] else 0.4/(n-1)) for i in range(1, n+1)}
    return dict(id=k["id"], prefix=f"[{k['gold'][0]},", response=json.dumps(tail)[1:]+"<|im_end|>\n",
                hit_limit=False, rule_logprobs=logps)


class Experiment05(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.data = Path(tmp.name)
        exp.prepare(cls.data, 510417)
        cls.keys = read_rows(cls.data / "key.jsonl")
        cls.prompts = read_rows(cls.data / "prompts.jsonl")

    def test_orders_and_ids(self):
        self.assertEqual((self.prompts, self.keys), exp.generate(510417))
        counts = Counter()
        groups = defaultdict(dict)
        for p, k in zip(self.prompts, self.keys):
            self.assertEqual(set(p), {"id", "prompt", "prefix"})
            self.assertEqual(p["id"], k["id"])
            self.assertEqual(p["prefix"], f"[{k['gold'][0]},")
            s, n = k["gold"][:2]
            r = k["rival"]
            self.assertEqual({len(str(i)) for i in (s,r,n)}, {k["digits"]})
            self.assertEqual(exp.ordering(s,r,n), k["numeric_order"])
            start, _, edges = exp.parse_graph(p["prompt"].split("\n\n")[1])
            self.assertEqual(exp.chain(edges, s), k["gold"])
            self.assertEqual(edges[r][0] == start, k["live"])
            self.assertEqual([list(edges).index(i)+1 for i in (s,r,n)],
                             [k["center"], k["center"]+k["dr"], k["center"]+k["dn"]])
            self.assertEqual(next_rule.candidate_ids(p["prompt"]), sorted(edges))
            group = (k["pair"], k["aligned"], k["neutral"])
            groups[group][k["dr"],k["dn"],k["live"]] = (k, edges)
            counts[k["order"], k["depth"], k["aligned"], k["numeric_order"], k["digits"]] += 1
        self.assertEqual(set(k[0] for k in counts), set(exp.ORDERS))
        for name in exp.ORDERS:
            cells = [v for k,v in counts.items() if k[0]==name]
            self.assertEqual(len(cells), 48)
            self.assertEqual(len(set(cells)), 1)
        for group in groups.values():
            self.assertEqual(len(group), 16)
            self.assertEqual(len({tuple(k["gold"]) for k,e in group.values()}), 1)
            self.assertEqual(len({k["center"] for k,e in group.values()}), 1)
            for dr,dn in exp.LAYOUTS:
                k, live = group[dr,dn,True]
                _, control = group[dr,dn,False]
                self.assertEqual(list(live), list(control))
                self.assertEqual([i for i in live if live[i]!=control[i]], [k["rival"]])
                self.assertEqual(live[k["rival"]][1], control[k["rival"]][1])
                self.assertEqual(live, group[-dr,dn,True][1])

    def test_matched_interaction(self):
        # Switch only when a live rival AND the correct continuation are after S.
        rows = [exp.score(k, reply(k, k["live"] and k["dr"]>0 and k["dn"]>0)) for k in self.keys]
        sm = exp.summarize(rows)
        effects = {(e["label"],e["metric"]):e["estimate"] for e in sm["effects"]}
        for label in ("Live interaction", "Live minus unrelated interaction"):
            self.assertEqual(effects[label,"target_next"], 1)
            self.assertEqual(effects[label,"correct"], -1)
            self.assertGreater(effects[label,"log_odds"], 0)
        self.assertEqual(effects["Unrelated interaction","target_next"], 0)
        with self.assertRaises(ValueError):
            exp.summarize(rows[:-1])

    def test_format_and_mass(self):
        k = self.keys[0]
        good = reply(k)
        row = exp.score(k, good)
        self.assertAlmostEqual(row["mass"], .8)
        self.assertAlmostEqual(row["p_next"], .5)
        self.assertAlmostEqual(sum(row["rule_probs"].values()), 1.)
        self.assertEqual(row["top_rule"], k["gold"][1])
        self.assertTrue(exp.score(k,dict(good,response=""))["invalid"])
        for bad in ({}, dict(good["rule_logprobs"], **{"1": math.nan}),
                    {i:0 for i in good["rule_logprobs"]}):
            with self.assertRaises(ValueError):
                exp.score(k,dict(good,rule_logprobs=bad))

    def test_part_merge(self):
        folder = self.data/"out"
        folder.mkdir()
        meta = json.loads((self.data/"dataset.json").read_text())
        write_json(folder/"manifest.json",dict(signature=dict(dataset=meta,config=dict(graph_seed=510417),parts=4)))
        size = len(self.keys)//4
        with patch("builtins.print"):
            for part in (2,0,3,1):
                write_rows(folder/f"part-{part}.jsonl", [reply(k) for k in self.keys[part*size:(part+1)*size]])
                self.assertEqual(exp.report(self.data,folder,merge=True),part==1)
            self.assertTrue(exp.report(self.data,folder))
        self.assertEqual(len(read_rows(folder/"scored.jsonl")),3072)
        summary=json.loads((folder/"summary.json").read_text())
        self.assertTrue(all(c["correct"]==1 for c in summary["cells"]))
        self.assertEqual(len(summary["cells"]),12)


@unittest.skipUnless(all(importlib.util.find_spec(p) for p in ("torch","transformers","tokenizers")),
                     "Optional inference dependencies absent")
class Probabilities(unittest.TestCase):
    def test_greedy_and_probability_batch(self):
        import torch
        from tokenizers import Tokenizer, models, decoders
        from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
        vocab = {v:i for i, v in enumerate(["[UNK]", "[PAD]", "[EOS]", *"0123456789[,] x"])}
        backend = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token="[UNK]"))
        backend.decoder = decoders.Fuse()
        tok = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="[PAD]",
                                      unk_token="[UNK]", eos_token="[EOS]", padding_side="left")
        tok.chat_template = "{{ 'x' }}"
        torch.manual_seed(417)
        model = Qwen2ForCausalLM(Qwen2Config(
            vocab_size=len(vocab), hidden_size=32, intermediate_size=64, num_hidden_layers=1,
            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
            pad_token_id=1, eos_token_id=2, bos_token_id=0)).eval()
        batch = [dict(id=str(n), prompt="\n".join(f"{i}. Anything labeled x." for i in range(1,n+1)),
                      prefix=prefix) for n,prefix in [(16,"[1,"),(24,"[12,")]]
        encodings = {n:next_rule.candidate_tokens(tok,range(1,n+1)) for n in (16,24)}
        config = dict(enable_thinking=False, candidate_batch_size=8, max_new_tokens=2)
        replies = next_rule.score_batch(model,tok,batch,config,encodings)
        self.assertEqual([r["prefix"] for r in replies], ["[1,", "[12,"])
        self.assertEqual([len(r["rule_logprobs"]) for r in replies], [16,24])
        self.assertTrue(all(sum(math.exp(p) for p in r["rule_logprobs"].values()) <= 1 for r in replies))

    def test_against_single_token_forwards(self):
        import torch
        from transformers import Qwen2Config, Qwen2ForCausalLM
        torch.manual_seed(417)
        model = Qwen2ForCausalLM(Qwen2Config(
            vocab_size=12, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
            pad_token_id=0, eos_token_id=11, bos_token_id=1)).eval()
        context = torch.tensor([1,6,5,7])
        # Token 3 denotes a space, 7 a comma. The first two candidates share a leading digit.
        candidates = [[3,1,7],[3,1,2,7],[3,2,7]]
        expected = []
        with torch.inference_mode():
            for candidate in candidates:
                prefix, total = context.tolist(), 0.
                for token in candidate:
                    logits = model(torch.tensor([prefix]),use_cache=False).logits[0,-1]
                    total += logits.log_softmax(-1)[token].item()
                    prefix.append(token)
                expected.append(total)
        for chunk in (1,2,3):
            actual = next_rule.log_probabilities(model,context,candidates,chunk)
            for a,b in zip(expected,actual):
                self.assertAlmostEqual(a,b,places=5)
