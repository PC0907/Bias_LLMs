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


def load_config(path):
    if path.suffix in (".yaml", ".yml"):
        import yaml
        config = yaml.safe_load(path.read_text())
    else:
        config = json.loads(path.read_text())
    if "enable_thinking" in config and type(config["enable_thinking"]) is not bool:
        raise ValueError("enable_thinking must be a boolean")
    return config


def cached_revision(model):
    """Prefer the local main ref. Also support a single explicitly pinned download."""
    from huggingface_hub.constants import HF_HUB_CACHE
    repo = Path(HF_HUB_CACHE) / ("models--" + model.replace("/", "--"))
    ref = repo / "refs/main"
    if ref.is_file():
        return ref.read_text().strip()
    revisions = [p.name for p in (repo / "snapshots").glob("*")
                 if p.is_dir() and re.fullmatch("[0-9a-f]{40}", p.name)]
    if len(revisions) != 1:
        raise ValueError(f"Found {len(revisions)} snapshots in {repo} without a main ref. "
                         "Check HF_HUB_CACHE or set revision to a cached commit SHA.")
    return revisions[0]


def snapshot(config, *, online):
    from huggingface_hub import snapshot_download
    if config["revision"] == "cached":
        if online:
            raise ValueError("The cached revision setting is offline only")
        config = dict(config, revision=cached_revision(config["model"]))
    if not re.fullmatch(r"[0-9a-f]{40}", config["revision"]):
        raise ValueError("Pin an exact Hugging Face commit SHA")
    path = Path(snapshot_download(
        repo_id=config["model"], revision=config["revision"],
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "*.model"],
        local_files_only=not online, max_workers=2))
    index = path / "model.safetensors.index.json"
    shards = set(json.loads(index.read_text())["weight_map"].values()) if index.exists() else {"model.safetensors"}
    for file in shards | {"config.json", "tokenizer_config.json"}:
        if not (path / file).is_file() or not (path / file).stat().st_size:
            raise FileNotFoundError(f"Incomplete snapshot. Check {path / file}")
    return path


def load_tokenizer(checkpoint, config):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    if not tok.chat_template:
        raise ValueError("Expected a tokenizer with a chat template")
    if config.get("enable_thinking") is False and config["model"] == "Qwen/Qwen3.5-4B":
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": "Test"}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False)
        if not prompt.rstrip().endswith("</think>"):
            raise ValueError("Cached Qwen3.5 chat template did not disable thinking")
    return tok


def model_class(config):
    if config.get("model") == "Qwen/Qwen3.5-4B":
        from transformers import Qwen3_5ForCausalLM
        return Qwen3_5ForCausalLM
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM


def chat_inputs(tokenizer, rows, enable_thinking):
    """Append any supplied assistant prefix after the normal generation marker."""
    conversations = [[{"role": "user", "content": r["prompt"]}] for r in rows]
    template_options = {} if enable_thinking is None else {"enable_thinking": enable_thinking}
    inputs = tokenizer.apply_chat_template(
        conversations, tokenize=True, add_generation_prompt=True, padding=True,
        truncation=False, return_dict=True, return_tensors="pt", **template_options)
    if not any(r.get("prefix") for r in rows):
        return inputs
    tokens = []
    for row, ids, mask in zip(rows, inputs["input_ids"], inputs["attention_mask"]):
        prefix = row.get("prefix", "")
        extra = tokenizer.encode(prefix, add_special_tokens=False) if prefix else []
        if tokenizer.decode(extra, skip_special_tokens=False) != prefix:
            raise ValueError(f"Assistant prefix failed tokenization check at {row['id']}")
        tokens.append({"input_ids": ids[mask.bool()].tolist() + extra})
    return tokenizer.pad(tokens, padding=True, return_attention_mask=True, return_tensors="pt")


def generate(model, tokenizer, rows, budget, *, enable_thinking=None):
    import torch
    inputs = chat_inputs(tokenizer, rows, enable_thinking).to(model.device)
    width = inputs["input_ids"].shape[1]
    if width + budget > model.config.get_text_config().max_position_embeddings:
        raise ValueError("Context window exceeded. No automatic truncation.")
    eos = model.generation_config.eos_token_id
    if eos is None:
        eos = tokenizer.eos_token_id
    if eos is None:
        raise ValueError("Missing end token")
    stop = {eos} if isinstance(eos, int) else set(eos)
    with torch.inference_mode():
        generated = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_new_tokens=budget,
            do_sample=False,
            num_beams=1,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=eos,
        )
        outputs = generated[:, width:].cpu().tolist()
    replies = []
    for r, length, tokens in zip(rows, inputs["attention_mask"].sum(dim=1).tolist(), outputs):
        end = next((i for i,tok in enumerate(tokens) if tok in stop), None)
        text = tokenizer.decode(tokens[:end], skip_special_tokens=False)
        replies.append(dict(id=r["id"], response=text, input_tokens=length,
                            output_tokens=len(tokens) if end is None else end+1,
                            hit_limit=end is None and len(tokens) == budget))
        if "prefix" in r:
            replies[-1]["prefix"] = r["prefix"]  # response contains generated tokens only
    return replies


def execute(data, out, config, checkpoint, device):
    import torch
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
    fields = {"prompt", "id"}
    if meta.get("stage") in ("experiment03", "experiment04"):
        fields.add("prefix")
        pattern = r"\[[1-9][0-9]*," if meta["stage"] == "experiment04" else r"(?:\[[1-9][0-9]*,)?"
        if meta["graph_seed"] != config["graph_seed"] or any(
                not re.fullmatch(pattern, p.get("prefix", "")) for p in prompts):
            raise ValueError("Invalid experiment seed or assistant prefix")
    if (meta["prompts"] != digest(data / "prompts.jsonl") or len(prompts) != meta["size"]
            or any(set(p) != fields for p in prompts)):
        raise ValueError("Prompts do not match prepared data")
    signature = dict(config=config, dataset=meta, runner=digest(__file__),
                     python=platform.python_version(), dtype=str(dtype),
                     hardware=torch.cuda.get_device_name() if device == "cuda" else "CPU",
                     cuda=torch.version.cuda, packages={p:version(p) for p in
                     ("transformers","torch","tokenizers","huggingface-hub","safetensors")})
    manifest, dest = out / "manifest.json", out / "replies.jsonl"
    if dest.exists():
        if not manifest.exists():
            raise ValueError("Replies without manifest. Choose a new output directory.")
        if json.loads(manifest.read_text())["signature"] != signature:
            raise ValueError("Run settings changed. Choose a new output directory.")
        done = read_rows(dest)
    else:
        # A failure before the first atomic batch write can leave only a manifest.
        write_json(manifest, dict(signature=signature, started=datetime.now(timezone.utc).isoformat()))
        done = []
    if [r["id"] for r in done] != [p["id"] for p in prompts[:len(done)]]:
        raise ValueError("Checkpoint order mismatch")
    if len(done) == len(prompts):
        print("All replies already present.")
        return
    torch.manual_seed(config["seed"])
    tok = load_tokenizer(checkpoint, config)
    model = model_class(config).from_pretrained(
        checkpoint, local_files_only=True, dtype=dtype, use_safetensors=True,
        attn_implementation="sdpa")
    model.to(device).eval()
    start = time.monotonic()
    previous = len(done)
    for offset in range(previous, len(prompts), batch_size):
        batch = prompts[offset:offset+batch_size]
        replies = generate(model, tok, batch, budget, enable_thinking=config.get("enable_thinking"))
        if len(replies) != len(batch):
            raise RuntimeError("Model returned an unexpected batch size")
        done.extend(replies)
        write_rows(dest, done)
        print(f"{len(done)}/{len(prompts)} | {time.monotonic()-start:.1f}s elapsed", flush=True)
    print(f"Completed {len(done)-previous} new prompts")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/qwen7b.json"))
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--fetch", action="store_true", help="Download model files only")
    mode.add_argument("--check", action="store_true", help="Check cached files and template on CPU")
    cli.add_argument("--data", type=Path)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    config = load_config(args.config)
    if args.fetch:
        print(snapshot(config, online=True))
        return
    os.environ["HF_HUB_OFFLINE"] = "1"
    if not args.check and (not args.data or not args.out):
        cli.error("Generation requires --data and --out")
    checkpoint = snapshot(config, online=False)
    if config["revision"] == "cached":
        config["revision"] = checkpoint.name
    print(f"Using {config['model']} revision {config['revision']}", flush=True)
    if args.check:
        model_class(config)
        tok = load_tokenizer(checkpoint, config)
        if args.data:
            samples = {r.get("prefix", ""): r for r in read_rows(args.data / "prompts.jsonl")}
            chat_inputs(tok, list(samples.values()), config.get("enable_thinking"))
            print(f"Checked chat inputs with {len(samples) - int('' in samples)} distinct assistant prefixes.")
        print("Cached model files and chat template checked.")
        return
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(args.data, args.out, config, checkpoint, "cuda")


if __name__ == "__main__":
    main()
