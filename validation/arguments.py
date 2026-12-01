"""Command-line paths shared by the validation scripts."""
import argparse
from pathlib import Path

DIRECTORY = Path(__file__).resolve().parent


def parser(description, *, csv=False):
    cli = argparse.ArgumentParser(description=description)
    if csv:
        cli.add_argument("--csv", type=Path, default=DIRECTORY.parent / "data" / "winequality-red.csv")
    cli.add_argument("--output-dir", type=Path, default=DIRECTORY / "replay_results")
    return cli
