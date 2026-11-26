"""Command-line entry point for run benchmarks."""

import sys

from layoutbudget.cli import main

if __name__ == "__main__":
    main(["run_benchmarks", *sys.argv[1:]])
