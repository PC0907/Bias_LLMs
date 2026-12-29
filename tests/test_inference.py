"""Optional offline integration test for the actual Transformers generation path."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from study.io import read_rows, write_rows, write_json, digest
from study.run import execute


@unittest.skipUnless(all(importlib.util.find_spec(p) for p in ("torch", "transformers", "tokenizers")),
                     "Optional inference dependencies absent")
class OfflineInference(unittest.TestCase):
    def test_resume(self):
        import torch
        from transformers import Qwen2Config, Qwen2ForCausalLM, PreTrainedTokenizerFast
        from tokenizers import Tokenizer, models, pre_tokenizers
        torch.manual_seed(10)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            backend = Tokenizer(models.WordLevel(
                {"[UNK]":0, "[PAD]":1, "[EOS]":2, "hello":3, "there":4}, unk_token="[UNK]"))
            backend.pre_tokenizer = pre_tokenizers.Whitespace()
            tok = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="[PAD]",
                                          eos_token="[EOS]", unk_token="[UNK]")
            tok.chat_template = "{{ messages[0]['content'] }} hello"
            tok.save_pretrained(root)
            model = Qwen2ForCausalLM(Qwen2Config(
                vocab_size=5, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
                pad_token_id=1, eos_token_id=2, bos_token_id=0))
            model.save_pretrained(root)
            prompts = [dict(id=str(i), prompt="hello " * i) for i in (1, 3, 2)]
            write_rows(root / "prompts.jsonl", prompts)
            write_json(root / "dataset.json", dict(size=3, prompts=digest(root/"prompts.jsonl")))
            config = dict(seed=7,batch_size=2,max_new_tokens=3)
            # Transformers 5.8 rejects use_model_defaults before producing a reply.
            with patch.object(Qwen2ForCausalLM, "generate", side_effect=RuntimeError("first batch")) as call:
                with self.assertRaisesRegex(RuntimeError, "first batch"):
                    execute(root, root, dict(config, seed=1), root, "cpu")
                self.assertNotIn("use_model_defaults", call.call_args.kwargs)
                self.assertFalse(call.call_args.kwargs["do_sample"])
            self.assertTrue((root / "manifest.json").exists())
            self.assertFalse((root / "replies.jsonl").exists())
            execute(root, root, config, root, "cpu")
            results = read_rows(root / "replies.jsonl")
            self.assertEqual([r["input_tokens"] for r in results], [2,4,3])
            self.assertTrue(all(0 < r["output_tokens"] <= 3 for r in results))
            write_rows(root / "replies.jsonl", results[:2])
            execute(root, root, config, root, "cpu")
            self.assertEqual(results, read_rows(root / "replies.jsonl"))
            with self.assertRaisesRegex(ValueError, "settings changed"):
                execute(root, root, dict(config,seed=1), root, "cpu")
