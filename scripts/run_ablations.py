"""Command-line entry point for run ablations."""

import sys

from layoutbudget.cli import main

if __name__ == "__main__":
    main(["run_ablations", *sys.argv[1:]])
