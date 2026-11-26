"""Command-line entry point for build index."""

import sys

from layoutbudget.cli import main

if __name__ == "__main__":
    main(["build_index", *sys.argv[1:]])
