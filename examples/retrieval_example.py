"""Run the installed search interface against an index and saved query vectors."""

import argparse
from pathlib import Path

from layoutbudget.indexing.compressed_index import load_index
from layoutbudget.io import array, read

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path)
    parser.add_argument("queries", type=Path)
    args = parser.parse_args()
    index = load_index(args.index)
    for row in read(args.queries):
        print(row["id"], index.rank(array(args.queries.parent, row["embedding"]))[:3])
