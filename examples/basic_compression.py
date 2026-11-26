"""Inspect one real page from an extraction manifest."""

import argparse

from layoutbudget.compression.pipeline import compress
from layoutbudget.config import Config
from layoutbudget.io import array, page_rows

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", default="data/embeddings")
    p.add_argument("--budget", type=int, default=128)
    args = p.parse_args()
    root, _, rows = page_rows(args.input)
    row = rows[0]
    page = compress(root / row["image"], array(root, row["embedding"]), Config(budget=args.budget))
    print(row["id"], page.vectors().shape, page.storage())
