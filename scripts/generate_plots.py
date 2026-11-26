"""Command-line entry point for generate plots."""

import sys

from layoutbudget.cli import main

if __name__ == "__main__":
    main(["generate_plots", *sys.argv[1:]])
