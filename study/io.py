"""Shared file formats. The inference process never opens a key file."""
import hashlib
import json
from pathlib import Path


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_rows(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"Empty dataset or duplicate IDs in {path}")
    return rows


def write_json(path, obj):
    path = Path(path)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    temp.replace(path)


def write_rows(path, rows):
    path = Path(path)
    temp = path.with_suffix(".tmp")
    temp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    temp.replace(path)
