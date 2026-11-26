"""Command-line entry point for extract embeddings."""

import sys

from layoutbudget.cli import main

if __name__ == "__main__":
    main(["extract_embeddings", *sys.argv[1:]])
