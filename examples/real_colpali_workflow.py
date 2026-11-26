"""Render a real PDF, encode its pages and a query, persist and search a compressed index."""

import argparse
from pathlib import Path

from layoutbudget.compression.pipeline import compress_batch
from layoutbudget.config import Config
from layoutbudget.indexing.compressed_index import load_index, save_index
from layoutbudget.io import array, page_rows
from layoutbudget.models.colpali_adapter import ColPaliAdapter, extract

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pdf", type=Path)
    p.add_argument("query")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--budget", type=int, default=128)
    args = p.parse_args()
    model = ColPaliAdapter()
    extract(args.pdf, args.output, model)
    root, _, rows = page_rows(args.output)
    pages = ((r["id"], root / r["image"], array(root, r["embedding"])) for r in rows)
    path = args.output / "pages.lbi"
    save_index(path, compress_batch(pages, Config(budget=args.budget)))
    (query,) = model.queries([args.query])
    print(load_index(path).rank(query)[:5])
