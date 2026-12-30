"""Offline greedy generation and teacher-forced next-ID probabilities for Experiment 05."""
import argparse
from datetime import datetime, timezone
import fcntl
from importlib.metadata import version
import inspect
import json
import math
import os
from pathlib import Path
import re
import time

from .experiment05 import CONFIG, DATA, OUT, STAGE
from .io import digest, read_rows, write_json, write_rows
from .run import chat_inputs, generate, load_config, load_tokenizer, model_class, snapshot


def candidate_ids(prompt):
    ids = sorted(int(i) for i in re.findall(r"^(\d+)\. Anything labeled ", prompt, re.M))
    if len(ids) not in (16, 24) or ids != list(range(1, len(ids)+1)):
        raise ValueError("Expected a complete set of printed IDs")
    return ids


def candidate_tokens(tok, ids):
    # Exactly one leading space and the terminating comma, as in Experiment 04.
    tokens = []
    for i in ids:
        text = f" {i},"
        seq = tok.encode(text, add_special_tokens=False)
        if not seq or tok.decode(seq, skip_special_tokens=False) != text:
            raise ValueError(f"Tokenizer does not preserve {text!r}")
        tokens.append(seq)
    if any(a == b[:len(a)] for j, a in enumerate(tokens) for k, b in enumerate(tokens) if k != j):
        raise ValueError("Candidate token sequences must be distinct and prefix-free")
    return tokens


def log_probabilities(model, context, candidates, chunk):
    """Log P(complete candidate | prompt + supplied prefix), summed over tokens.

    Each row contains context + candidate[:-1]. Causal attention keeps unused
    right padding from affecting any scored position. Only suffix logits are kept.
    """
    import torch
    if not candidates or chunk < 1 or not context.numel() or any(not c for c in candidates):
        raise ValueError("Empty context, candidate or batch")
    width = max(map(len, candidates))
    if context.numel() + width > model.config.get_text_config().max_position_embeddings:
        raise ValueError("Scoring would exceed the context window")
    supports_keep = "logits_to_keep" in inspect.signature(model.forward).parameters
    if not supports_keep:
        chunk = 1  # bound full-prompt vocabulary logits on older models
    results = []
    with torch.inference_mode():
        for offset in range(0, len(candidates), chunk):
            group = candidates[offset:offset+chunk]
            targets = context.new_tensor([c + [0]*(width-len(c)) for c in group])
            ids = torch.cat((context.expand(len(group), -1), targets[:, :-1]), dim=1)
            options = dict(logits_to_keep=width) if supports_keep else {}
            logits = model(input_ids=ids, use_cache=False, return_dict=True, **options).logits
            logits = logits[:, -width:, :].float()
            logp = logits.log_softmax(-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            lengths = context.new_tensor([len(c) for c in group])
            valid = torch.arange(width, device=context.device)[None, :] < lengths[:, None]
            results.extend(logp.masked_fill(~valid, 0).sum(-1).tolist())
    if not all(math.isfinite(v) and v <= 0 for v in results):
        raise ValueError("Invalid next-rule probabilities")
    return results


def score_batch(model, tok, batch, config, encodings):
    inputs = chat_inputs(tok, batch, config["enable_thinking"])
    scored = []
    for row, ids, mask in zip(batch, inputs["input_ids"], inputs["attention_mask"]):
        numbers = candidate_ids(row["prompt"])
        context = ids[mask.bool()].to(model.device)
        logps = log_probabilities(model, context, encodings[len(numbers)], config["candidate_batch_size"])
        scored.append(dict(zip(map(str, numbers), logps)))
    replies = generate(model, tok, batch, config["max_new_tokens"], enable_thinking=config["enable_thinking"])
    if len(replies) != len(scored):
        raise ValueError("Incomplete generation batch")
    for reply, logps in zip(replies, scored):
        reply["rule_logprobs"] = logps
    return replies


def run_part(prompts, meta, config, checkpoint, tok, encodings, out, part, parts):
    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Submit on a bfloat16-capable GPU using Slurm")
    batch_size = config["batch_size"]
    if batch_size != 2 or parts < 1 or not 0 <= part < parts or len(prompts) % (parts * batch_size):
        raise ValueError("Shards must contain complete matched pairs")
    size = len(prompts) // parts
    selected = prompts[part*size:(part+1)*size]
    signature = dict(config=config, dataset=meta, parts=parts,
                     runner=digest(__file__), generation=digest(Path(__file__).with_name("run.py")),
                     hardware=torch.cuda.get_device_name(), dtype="torch.bfloat16", cuda=torch.version.cuda,
                     packages={p: version(p) for p in ("torch","transformers","tokenizers","huggingface-hub")},
                     candidate_tokens=encodings[24])
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.json"
    dest = out / f"part-{part}.jsonl"
    with (out / ".manifest.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if manifest.exists():
            if json.loads(manifest.read_text())["signature"] != signature:
                raise ValueError("Run settings changed. Select a fresh RUN_ROOT.")
        elif any(out.glob("*.jsonl")):
            raise ValueError("Existing outputs without manifest")
        else:
            write_json(manifest, dict(signature=signature, started=datetime.now(timezone.utc).isoformat()))
    with (out / f".part-{part}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        done = read_rows(dest) if dest.exists() else []
        if len(done) % batch_size or [r["id"] for r in done] != [r["id"] for r in selected[:len(done)]]:
            raise ValueError("Unexpected partial result IDs")
        if len(done) == size:
            print(f"Part {part} already complete")
            return
        torch.manual_seed(config["seed"])
        model = model_class(config).from_pretrained(
            checkpoint, local_files_only=True, dtype=torch.bfloat16, use_safetensors=True,
            attn_implementation="sdpa").to("cuda").eval()
        start = time.monotonic()
        previous = len(done)
        for i in range(previous, size, batch_size):
            batch = selected[i:i+batch_size]
            done.extend(score_batch(model, tok, batch, config, encodings))
            write_rows(dest, done)
            elapsed = time.monotonic() - start
            print(f"Part {part} | {len(done)}/{size} | {elapsed:.1f}s elapsed | "
                  f"{elapsed/(len(done)-previous):.2f}s/prompt", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=CONFIG)
    cli.add_argument("--data", type=Path, default=DATA)
    cli.add_argument("--out", type=Path, default=OUT)
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--part", type=int, default=0)
    cli.add_argument("--parts", type=int, default=1)
    args = cli.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    config = load_config(args.config)
    meta = json.loads((args.data / "dataset.json").read_text())
    prompts = read_rows(args.data / "prompts.jsonl")
    if (meta["stage"] != STAGE or meta["graph_seed"] != config["graph_seed"]
            or meta["size"] != len(prompts) or meta["prompts"] != digest(args.data / "prompts.jsonl")
            or any(set(p) != {"id","prompt","prefix"} or not re.fullmatch(r"\[[1-9][0-9]*,", p["prefix"])
                   for p in prompts)):
        raise ValueError("Experiment 05 prompt mismatch")
    checkpoint = snapshot(config, online=False)
    tok = load_tokenizer(checkpoint, config)
    encodings = {n: candidate_tokens(tok, list(range(1, n+1))) for n in (16, 24)}
    for p in prompts:
        candidate_ids(p["prompt"])
    if args.check:
        model_class(config)
        samples = {p["prefix"]: p for p in prompts}
        chat_inputs(tok, list(samples.values()), config["enable_thinking"])
        print(f"Checked {len(samples)} assistant prefixes, cached model and all 24 delimited candidate IDs.")
        return
    run_part(prompts, meta, config, checkpoint, tok, encodings, args.out, args.part, args.parts)


if __name__ == "__main__":
    main()
