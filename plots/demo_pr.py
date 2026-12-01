"""Render the PR layout with synthetic curves for a standalone installation check."""
import argparse
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt

from render_pr import METHODS, SENSORS, draw_scene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("output/demo_pr.png"))
    args = parser.parse_args()
    recall = np.linspace(0, 1, 81)
    series = {}
    for row, query in enumerate(SENSORS):
        for col, database in enumerate(SENSORS):
            for index, method in enumerate(METHODS):
                exponent = 0.5 + (index + row + col) / 8
                series["Example", query, database, method] = {
                    "retrieval_recall": recall,
                    "retrieval_order": np.arange(recall.size),
                    "precision": 1 - 0.8 * recall ** exponent,
                }

    fig = draw_scene(series, ("Example", "", ""), "retrieval")
    fig.texts[0].set_text("Synthetic PR curves")
    fig.texts[-1].set_text("Illustrative inputs only")
    for index, label in enumerate(fig.legends[0].get_texts(), start=1):
        label.set_text(f"Series {index}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)
    plt.close(fig)
    print(args.output)


if __name__ == "__main__":
    main()
