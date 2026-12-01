"""Render the three-environment reliability figure from frozen, real predictions."""
from pathlib import Path
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter
import numpy as np
import pandas as pd

from plot_fonts import figure_font
from plot_paths import plot_paths

FONT_FAMILY = figure_font()
paths = plot_paths(__doc__)
ROOT = paths.output


from audit_panel_alignment import require_matplotlib_panel_alignment
from reliability_bins import ENVIRONMENTS, make_bins

font_records = []
for weight in ["normal", "bold"]:
    path = Path(font_manager.findfont(font_manager.FontProperties(family=FONT_FAMILY, weight=weight),
                                      fallback_to_default=False))
    assert font_manager.get_font(path).family_name == FONT_FAMILY
    font_records.append(dict(weight=weight, path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": [FONT_FAMILY], "font.size": 7,
    "axes.labelsize": 8, "axes.titlesize": 8.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.7, "axes.edgecolor": "black",
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "savefig.facecolor": "white", "figure.facecolor": "white",
    "legend.frameon": False, "text.color": "black",
})

predictions = pd.read_csv(paths.input / "data/test_predictions_exact26.csv.gz", float_precision="round_trip")
bins, metrics = make_bins(predictions)
archived_bins = pd.read_csv(paths.input / "data/reliability_bins.csv", float_precision="round_trip")
for column in ["n", "n_correct", "mean_probability", "fraction_correct", "ece10_contribution"]:
    assert np.allclose(bins[column], archived_bins[column], atol=1e-14, rtol=0, equal_nan=True)
assert len(predictions) == bins.n.sum() == 174400

# Fixed physical canvas: 183 x 103 mm. Upper plot areas are exactly 48 x 48 mm.
fig = plt.figure(figsize=(7.2047244094, 4.0551181102), dpi=300)
grid = fig.add_gridspec(2, 3, left=14/183, right=178/183, bottom=14/103, top=89/103,
                       width_ratios=[1, 1, 1], height_ratios=[48, 17],
                       wspace=10/48, hspace=10/32.5)
teal = "#167D8D"
bars = "#88B4BC"
ideal = "#858585"
axes = []
panel_ids = []
for col, env in enumerate(ENVIRONMENTS):
    values = bins.loc[bins.env.eq(env)]
    row = metrics.loc[metrics.env.eq(env)].iloc[0]
    upper = fig.add_subplot(grid[0, col])
    lower = fig.add_subplot(grid[1, col], sharex=upper)
    axes.extend([upper, lower])
    panel_ids.extend([f"{env}_reliability", f"{env}_counts"])
    upper.set_xlim(0, 1)
    upper.set_ylim(0, 1)
    upper.set_aspect("equal", adjustable="box")
    upper.xaxis.set_major_locator(FixedLocator(np.linspace(0, 1, 6)))
    upper.yaxis.set_major_locator(FixedLocator(np.linspace(0, 1, 6)))
    upper.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.1f}"))
    upper.tick_params(axis="x", bottom=False, labelbottom=False)
    upper.tick_params(axis="y", pad=3)
    upper.grid(axis="y", color="#E5E5E5", linewidth=0.45, zorder=0)
    upper.set_axisbelow(True)
    upper.plot([0, 1], [0, 1], color=ideal, linewidth=1.0, linestyle=(0, (3, 2)), zorder=2)
    # Each marker uses the observed mean probability, not the bin midpoint.
    # NaN bins remain gaps; line segments are only visual guides, without smoothing.
    upper.plot(values.mean_probability, values.fraction_correct, color=teal,
               linewidth=1.4, marker="o", markersize=3.5, markeredgewidth=0.5,
               markeredgecolor="white", zorder=3)
    upper.text(0.05, 0.95, f"ECE = {row.ECE10:.4f}\nn = {int(row.n):,}",
               transform=upper.transAxes, ha="left", va="top", fontsize=7.5, linespacing=1.5)
    upper.set_title(env, pad=8, fontweight="normal")
    upper.text(-0.12, 1.065, "abc"[col], transform=upper.transAxes,
               ha="left", va="center", fontsize=9, fontweight="bold")
    lower.bar((values.lower + values.upper) / 2, values.n / 1000,
              width=0.084, color=bars, edgecolor="none", zorder=2)
    lower.set_ylim(0, 36)
    lower.yaxis.set_major_locator(FixedLocator([0, 10, 20, 30]))
    lower.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.1f}"))
    lower.grid(axis="y", color="#E9E9E9", linewidth=0.45, zorder=0)
    lower.set_axisbelow(True)
    lower.tick_params(axis="both", pad=3)
    if col == 0:
        upper.set_ylabel("Observed correct fraction", labelpad=7)
        lower.set_ylabel("Proposals\n(×10³)", fontsize=7.5, labelpad=6)

fig.legend(handles=[
    Line2D([], [], color=teal, marker="o", linewidth=1.4, markersize=3.5,
           markeredgecolor="white", markeredgewidth=0.5, label="DR-Geo confidence"),
    Line2D([], [], color=ideal, linewidth=1.0, linestyle=(0, (3, 2)), label="Perfect calibration"),
], loc="upper center", bbox_to_anchor=(0.53, 0.991), ncol=2,
    handlelength=2.6, columnspacing=2.2, borderaxespad=0)
fig.supxlabel("Predicted probability", x=(14 + 178)/2/183, y=3.0/103, fontsize=8)

# Both plot rows are checked. Only the upper axes carry a-c; each lower axis is
# the sample-support component of its corresponding labelled column.
fig.canvas.draw()
require_matplotlib_panel_alignment(
    fig, axes=axes, panel_ids=panel_ids,
    json_out=ROOT / "qa/panel_alignment.json",
    overlay_svg=ROOT / "qa/panel_alignment.svg",
    tolerance_pt=1.5, gutter_tolerance_pt=1.5, require_panel_labels=False, strict=True,
)
stem = ROOT / "figures/reliability_three_environments"
fig.savefig(stem.with_suffix(".pdf"), metadata={"Title": "DR-Geo confidence reliability in three test environments"})
fig.savefig(stem.with_suffix(".svg"))
fig.savefig(stem.with_suffix(".png"), dpi=600)
fig.savefig(stem.with_suffix(".tiff"), dpi=600, pil_kwargs={"compression": "tiff_lzw"})
fig.savefig(ROOT / "figures/reliability_three_environments_preview.png", dpi=300)
plt.close(fig)
(ROOT / "FONT_SOURCES.json").write_text(json.dumps({
    "family": FONT_FAMILY, "fonts": font_records,
    "raw_fonts_bundled": False, "pdf": "Embedded TrueType subsets", "svg": "Editable text",
}, indent=2) + "\n")
print("Rendered 183 × 103 mm reliability figure, 174,400 proposals; alignment passed.")
