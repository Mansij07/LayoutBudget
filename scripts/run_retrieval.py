"""Command-line entry point for run retrieval."""

import sys

from layoutbudget.cli import main

if __name__ == "__main__":
    main(["run_retrieval", *sys.argv[1:]])
