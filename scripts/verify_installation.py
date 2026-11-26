"""Command-line entry point for verify installation."""

import sys

from layoutbudget.cli import main

if __name__ == "__main__":
    main(["verify_installation", *sys.argv[1:]])
