"""Offline preflight and inference for Experiment 06. No answer key is opened."""
import argparse
import json
import os
from pathlib import Path
import re

from . import next_rule
from .experiment06 import CONFIG, DATA, OUT, PARTS, SIZE, STAGE
from .io import digest, read_rows
from .run import chat_inputs, load_config, load_tokenizer, model_class, snapshot


def check_lengths(prompts, tok, config):
    """Check actual chat template plus assistant prefix for every six-way match."""
    lengths = []
    for i in range(0, len(prompts), 48):
        inputs = chat_inputs(tok, prompts[i:i+48], config["enable_thinking"])
        lengths.extend(inputs["attention_mask"].sum(dim=1).tolist())
    for i in range(0, len(prompts), 6):
        if len(set(lengths[i:i+6])) != 1 or len({p["prefix"] for p in prompts[i:i+6]}) != 1:
            raise ValueError(f"Unmatched token counts or prefixes starting at {prompts[i]['id']}")
    print(f"Checked {len(lengths)//6} matched groups, {min(lengths)}–{max(lengths)} input tokens.")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=CONFIG)
    cli.add_argument("--data", type=Path, default=DATA)
    cli.add_argument("--out", type=Path, default=OUT)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--part", type=int, choices=range(PARTS))
    args = cli.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    config = load_config(args.config)
    config["experiment06_runner"] = digest(__file__)
    meta = json.loads((args.data / "dataset.json").read_text())
    prompts = read_rows(args.data / "prompts.jsonl")
    if (meta["stage"] != STAGE or meta["graph_seed"] != config["graph_seed"]
            or meta["size"] != SIZE or len(prompts) != SIZE or SIZE % (6*PARTS)
            or meta["prompts"] != digest(args.data / "prompts.jsonl")
            or any(set(p) != {"id","prompt","prefix"} or p["id"] != f"e6_{i:04d}"
                   or not re.fullmatch(r"\[[1-9][0-9]*,", p["prefix"]) for i,p in enumerate(prompts))):
        raise ValueError("Experiment 06 prompt mismatch")
    checkpoint = snapshot(config, online=False)
    tok = load_tokenizer(checkpoint, config)
    encodings = {n:next_rule.candidate_tokens(tok, range(1,n+1)) for n in (16,24)}
    if args.check:
        model_class(config)
        for p in prompts:
            next_rule.candidate_ids(p["prompt"])
        check_lengths(prompts, tok, config)
        print(f"Cached checkpoint checked. {PARTS} parts of {SIZE//PARTS} prompts each.")
        return
    next_rule.run_part(prompts, meta, config, checkpoint, tok, encodings, args.out, args.part, PARTS)


if __name__ == "__main__":
    main()
