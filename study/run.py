"""Cache the pinned checkpoint or generate raw replies from a local snapshot."""
import argparse
from datetime import datetime, timezone
import fcntl
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import re
import time

from .io import digest, read_rows, write_json, write_rows


def snapshot(config, *, online):
    from huggingface_hub import snapshot_download
    if not re.fullmatch(r"[0-9a-f]{40}", config["revision"]):
        raise ValueError("Pin an exact Hugging Face commit SHA")
    path = Path(snapshot_download(
        repo_id=config["model"], revision=config["revision"],
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "*.model"],
        local_files_only=not online, max_workers=2))
    index = path / "model.safetensors.index.json"
    shards = set(json.loads(index.read_text())["weight_map"].values()) if index.exists() else {"model.safetensors"}
    for file in shards | {"config.json", "tokenizer_config.json"}:
        if not (path / file).is_file():
            raise FileNotFoundError(f"Incomplete snapshot, run --fetch again. Missing {file}")
    return path


def generate(model, tokenizer, rows, budget):
    import torch
    from transformers import GenerationConfig
    conversations = [[{"role": "user", "content": r["prompt"]}] for r in rows]
    inputs = tokenizer.apply_chat_template(
        conversations, tokenize=True, add_generation_prompt=True, padding=True,
        truncation=False, return_dict=True, return_tensors="pt")
    inputs = inputs.to(model.device)
    width = inputs["input_ids"].shape[1]
    if width + budget > model.config.max_position_embeddings:
        raise ValueError("Context window exceeded. No automatic truncation.")
    eos = model.generation_config.eos_token_id
    if eos is None:
        eos = tokenizer.eos_token_id
    if eos is None:
        raise ValueError("Missing end token")
    stop = {eos} if isinstance(eos, int) else set(eos)
    settings = GenerationConfig(max_new_tokens=budget, do_sample=False, num_beams=1,
                                pad_token_id=tokenizer.pad_token_id, eos_token_id=eos)
    with torch.inference_mode():
        outputs = model.generate(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
                                 generation_config=settings, use_model_defaults=False)[:, width:].cpu().tolist()
    replies = []
    for r, length, tokens in zip(rows, inputs["attention_mask"].sum(dim=1).tolist(), outputs):
        end = next((i for i,tok in enumerate(tokens) if tok in stop), None)
        text = tokenizer.decode(tokens[:end], skip_special_tokens=False)
        replies.append(dict(id=r["id"], response=text, input_tokens=length,
                            output_tokens=len(tokens) if end is None else end+1,
                            hit_limit=end is None and len(tokens) == budget))
    return replies


def execute(data, out, config, checkpoint, device):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("No visible CUDA device. Request one GPU through Slurm.")
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    if device == "cuda" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("This configuration needs a bfloat16-capable GPU.")
    batch_size, budget = config["batch_size"], config["max_new_tokens"]
    if min(batch_size, budget) < 1:
        raise ValueError("Batch size and token limit must be positive")
    prompts = read_rows(data / "prompts.jsonl")
    meta = json.loads((data / "dataset.json").read_text())
    if (meta["prompts"] != digest(data / "prompts.jsonl") or len(prompts) != meta["size"]
            or any(set(p) != {"prompt","id"} for p in prompts)):
        raise ValueError("Prompts do not match prepared data")
    signature = dict(config=config, dataset=meta, runner=digest(__file__),
                     python=platform.python_version(), dtype=str(dtype),
                     hardware=torch.cuda.get_device_name() if device == "cuda" else "CPU",
                     cuda=torch.version.cuda, packages={p:version(p) for p in
                     ("transformers","torch","tokenizers","huggingface-hub","safetensors")})
    manifest, dest = out / "manifest.json", out / "replies.jsonl"
    if manifest.exists():
        if json.loads(manifest.read_text())["signature"] != signature:
            raise ValueError("Run settings changed. Choose a new output directory.")
    elif dest.exists():
        raise ValueError("Replies without manifest. Choose a new output directory.")
    else:
        write_json(manifest, dict(signature=signature, started=datetime.now(timezone.utc).isoformat()))
    done = read_rows(dest) if dest.exists() else []
    if [r["id"] for r in done] != [p["id"] for p in prompts[:len(done)]]:
        raise ValueError("Checkpoint order mismatch")
    if len(done) == len(prompts):
        print("All replies already present.")
        return
    torch.manual_seed(config["seed"])
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    if not tok.chat_template:
        raise ValueError("Expected a tokenizer with a chat template")
    model = AutoModelForCausalLM.from_pretrained(checkpoint, local_files_only=True, dtype=dtype,
                trust_remote_code=False, use_safetensors=True, attn_implementation="sdpa")
    model.to(device).eval()
    start = time.monotonic()
    previous = len(done)
    for offset in range(previous, len(prompts), batch_size):
        batch = prompts[offset:offset+batch_size]
        replies = generate(model, tok, batch, budget)
        if len(replies) != len(batch):
            raise RuntimeError("Model returned an unexpected batch size")
        done.extend(replies)
        write_rows(dest, done)
        print(f"{len(done)}/{len(prompts)} | {time.monotonic()-start:.1f}s elapsed", flush=True)
    print(f"Completed {len(done)-previous} new prompts")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/qwen7b.json"))
    cli.add_argument("--fetch", action="store_true", help="Download model files only")
    cli.add_argument("--data", type=Path)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    config = json.loads(args.config.read_text())
    if args.fetch:
        print(snapshot(config, online=True))
        return
    if not args.data or not args.out:
        cli.error("Generation requires --data and --out")
    os.environ["HF_HUB_OFFLINE"] = "1"
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(args.data, args.out, config, snapshot(config, online=False), "cuda")


if __name__ == "__main__":
    main()
