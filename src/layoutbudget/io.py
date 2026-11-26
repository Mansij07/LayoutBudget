"""Local JSON manifests and atomic writes. Paths resolve relative to each manifest."""

import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8") as f:
        staging = Path(f.name)
        try:
            json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
        except Exception:
            f.close()
            staging.unlink(missing_ok=True)
            raise
    try:
        os.replace(staging, path)
    finally:
        staging.unlink(missing_ok=True)


def unique(rows, name):
    ids = [r["id"] for r in rows]
    if not ids or not all(isinstance(i, str) and i for i in ids) or len(set(ids)) != len(ids):
        raise ValueError(f"{name} requires unique nonempty string IDs")
    return rows


def array(root, filename):
    return np.load(Path(root) / filename, allow_pickle=False)


@contextmanager
def new_output(destination):
    """Publish a complete dataset directory in one rename, including concurrent attempts."""
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_dir() and not any(target.iterdir()):
        target.rmdir()
    if target.exists():
        raise ValueError(f"choose a fresh output directory: {target}")
    with TemporaryDirectory(dir=target.parent) as staging:
        bundle = Path(staging) / "data"
        bundle.mkdir()
        yield bundle
        bundle.rename(target)


def page_rows(path):
    path = Path(path)
    path = path / "manifest.json" if path.is_dir() else path
    info = read(path)
    if info.get("layout") != "visual1024_prompt6":
        raise ValueError("declare the canonical visual1024_prompt6 token order in manifest.json")
    return path.parent, info, unique(info["pages"], "pages")
