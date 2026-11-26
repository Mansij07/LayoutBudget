"""Command-line entry point for compress."""

import sys

from layoutbudget.cli import main

if __name__ == "__main__":
    main(["compress", *sys.argv[1:]])
