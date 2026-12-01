"""Command-line paths shared by the DR-Geo figure scripts."""
import argparse
from pathlib import Path


def plot_paths(description, *, panels=False):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--input", required=True, type=Path, help="Frozen input package for this figure")
    parser.add_argument("--output", required=True, type=Path, help="Destination for generated files")
    if panels:
        parser.add_argument("--panel", choices=["all", "6", "7"], default="all")
    args = parser.parse_args()
    if not args.input.is_dir():
        parser.error(f"Input directory does not exist: {args.input}")
    source, destination = args.input.resolve(), args.output.resolve()
    if source == destination or source in destination.parents or destination in source.parents:
        parser.error("Choose an output directory separate from the input package")
    for name in ("figures", "qa", "data"):
        (args.output / name).mkdir(parents=True, exist_ok=True)
    return args
