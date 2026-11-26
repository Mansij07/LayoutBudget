"""Load genuine page and query assets, and record run provenance."""

import hashlib
import json
import os
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path

from layoutbudget.compression.pipeline import validate_page
from layoutbudget.io import array, page_rows, read, unique
from layoutbudget.retrieval.maxsim import matrix

DOMAINS = {"Text-Heavy", "Table-Heavy", "Figure-Heavy", "Mixed-Practical"}


def dataset(path, expected=None):
    root, info, pages = page_rows(path)
    for field in ("dataset_version", "checkpoint", "revision"):
        if not info.get(field):
            raise ValueError(f"benchmark requires {field}")
    if info.get("evidence") not in ("local", "independent"):
        raise ValueError(
            "research evaluation requires a real local or independent dataset manifest"
        )
    queries = unique(read(root / info["queries"]), "queries")
    ids = {r["id"] for r in pages}
    for row in queries:
        if not row.get("domain") or not row.get("qrels") or set(row["qrels"]) - ids:
            raise ValueError(f"missing domain, qrels or referenced page for {row['id']}")
        row["vector"] = matrix(array(root, row["embedding"]))
    if expected:
        if [len(pages), len(queries)] != expected or {q["domain"] for q in queries} != DOMAINS:
            raise ValueError("dataset counts or domain labels differ from configured protocol")
    for row in pages:
        row["vector"] = validate_page(array(root, row["embedding"]))
        row["path"] = root / row["image"]
        row["cells"] = array(root, row["cell_ids"]) if "cell_ids" in row else None
    return info, pages, queries


def environment():
    libraries = {}
    for pkg in (
        "numpy",
        "opencv-python-headless",
        "scipy",
        "pandas",
        "matplotlib",
        "pillow",
        "torch",
        "torchvision",
        "transformers",
        "PyMuPDF",
        "pyarrow",
        "huggingface-hub",
        "colpali-engine",
        "pytest",
        "PyYAML",
    ):
        try:
            libraries[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            continue

    def output(args, cwd=None):
        try:
            return subprocess.check_output(
                args, cwd=cwd, text=True, stderr=subprocess.DEVNULL
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    repo = Path(__file__).resolve().parents[3]
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "cpu": platform.processor(),
        "gpu": output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]
        ),
        "versions": libraries,
        "git_commit": output(["git", "rev-parse", "HEAD"], repo),
        "git_status": output(["git", "status", "--porcelain", "--untracked-files=no"], repo),
        "blas_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
    }


def fingerprint(pages, queries):
    h = hashlib.sha256()
    for row in [*pages, *queries]:
        h.update(row["id"].encode())
        h.update(row["vector"].tobytes())
        if "path" in row:
            h.update(row["path"].read_bytes())
            if row.get("cells") is not None:
                h.update(row["cells"].tobytes())
        if "qrels" in row:
            h.update(json.dumps([row["qrels"], row["domain"]], sort_keys=True).encode())
    return h.hexdigest()
