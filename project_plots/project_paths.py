"""Locations for renderers that read a local DR-Geo research checkout."""
import os
from pathlib import Path


def project_root():
    path = os.environ.get("DRGEO_PROJECT")
    if not path or not Path(path).is_dir():
        raise SystemExit("Set DRGEO_PROJECT to your DR-Geo research checkout.")
    return Path(path).resolve()


def output_dir():
    path = Path(os.environ.get("DRGEO_OUTPUT", "output/project_plots")).resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


def helipr_root():
    path = os.environ.get("HELIPR_ROOT")
    if not path or not Path(path).is_dir():
        raise SystemExit("Set HELIPR_ROOT to the HeLiPR dataset directory.")
    return Path(path).resolve()
