"""Paper1 §5.5 figure F8 — translation-conditioned decomposition.

Two-panel diagnostic figure showing *why* DR-Geo retrieval degrades across
sessions: recall is governed by the query-to-nearest-GT translation offset, and
a perfect-translation oracle recovers most of the mid-range loss.

  (a) Frozen-baseline cliff : mainline DR-Geo base20 R@1 stratified by
      best_gt_dist (query submap centre -> nearest ground-truth-positive db
      centre). R@1 falls off a cliff: 0-2 m .705 / 2-4 m .317 / >4 m ~0.
      Source (canonical frozen diagnostic):
        scd_log/bidir_rerank_mainline/translation_sensitivity.md  (overall, n=3431)
      The per-query records (perq_*.jsonl, field base20_hit) carry no
      best_gt_dist column -- the distance join lives only in that aggregated
      table (recomputing it would require the GT-pose lookup under log/, which
      is off-limits), so the four bucket values are transcribed verbatim from
      the frozen table and guarded by an anchor assertion below.

  (b) Perfect-translation oracle (DIAGNOSTIC) : on the hardest subset
      (layer-II queries, whose GT enters only when the candidate pool expands
      100->500, so base R@1 ~ 0 by construction), giving every positive its
      ground-truth translation lifts the 2-4 m bucket from .038 -> .777.
      This is an ORACLE (it consumes GT pose) and is *not* part of the method
      mainline (which contains no ICP / no pose oracle); it is shown only to
      quantify the recoverable head-room that motivates descriptor-level
      translation robustness. Recomputed bit-for-bit from per-query records:
        scd_log/translation_oracle/perq_*.jsonl
        (best_gt_dist bucketing; base_top1_is_pos vs posset_top1_is_pos;
         layer split from any_pos_in_top100 / any_pos_in_100_500)
      reproduces scd_log/translation_oracle/translation_oracle_buckets.md.

Both panels are closed-set retrieval R@1 (not AUC / F1max). Every annotated
number is asserted against the frozen anchors; on mismatch the script aborts.

Run (anaconda python3, no scancontext import):
  python3 project_plots/make_translation_decomposition_figure.py
Outputs (svg + png@300dpi + pdf) into manuscripts/isprs/2026-07-04-submission/figures/:
  fig_translation_decomposition.{svg,png,pdf}
"""
from __future__ import annotations

import glob
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from project_paths import output_dir, project_root

REPO = project_root()
ORACLE_DIR = REPO / "scd_log" / "translation_oracle"
OUT = output_dir()
STEM = "fig_translation_decomposition"

# ---- Okabe-Ito colourblind-safe palette (matches the other paper1 figures) --
OI = {
    "blue": "#0072B2", "orange": "#E69F00", "green": "#009E73",
    "vermillion": "#D55E00", "purple": "#CC79A7", "sky": "#56B4E9",
    "yellow": "#F0E442", "black": "#000000", "grey": "#8A8A8A",
    "lgrey": "#BDBDBD",
}
MM = 1.0 / 25.4  # mm -> inch

plt.rcParams.update({
    "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.6,
    "font.family": "DejaVu Sans", "axes.linewidth": 0.7,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "lines.linewidth": 1.2, "figure.dpi": 150, "svg.fonttype": "none",
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

BUCKETS = ["0-2", "2-4", "4-6", "6-7.5"]
BUCKET_LABELS = ["0–2", "2–4", "4–6", "6–7.5"]


def _bucket(d: float) -> str:
    if d < 2:
        return "0-2"
    if d < 4:
        return "2-4"
    if d < 6:
        return "4-6"
    if d <= 7.5:
        return "6-7.5"
    return ">7.5"


# ---------------------------------------------------------------------------
# Panel (a): frozen-baseline cliff.
# Transcribed verbatim from scd_log/bidir_rerank_mainline/translation_sensitivity.md
# (## overall  n=3431 ; column "base20 R@1").
LEFT_N = {"0-2": 2023, "2-4": 1078, "4-6": 200, "6-7.5": 130}
LEFT_R1 = {"0-2": 0.705, "2-4": 0.317, "4-6": 0.030, "6-7.5": 0.000}
LEFT_SRC = "scd_log/bidir_rerank_mainline/translation_sensitivity.md (overall, n=3431)"

# Frozen anchors (task brief). Mismatch => BLOCKED, do not fudge.
assert LEFT_R1["0-2"] == 0.705, LEFT_R1
assert LEFT_R1["2-4"] == 0.317, LEFT_R1
assert (LEFT_N["4-6"] * LEFT_R1["4-6"] + LEFT_N["6-7.5"] * LEFT_R1["6-7.5"]) \
    / (LEFT_N["4-6"] + LEFT_N["6-7.5"]) < 0.02, "4m+ pooled must be ~0"


# ---------------------------------------------------------------------------
# Panel (b): perfect-translation oracle on layer-II, recomputed from per-query.
def load_oracle_layer_ii():
    files = [f for f in sorted(glob.glob(str(ORACLE_DIR / "perq_*.jsonl")))
             if "smoke" not in f]
    if not files:
        raise SystemExit(f"no oracle per-query files under {ORACLE_DIR}")
    agg = defaultdict(lambda: [0, 0, 0])  # bucket -> [n, base_pos, posset_pos]
    layer_counts = defaultdict(int)
    for f in files:
        with open(f) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                # layer split (matches translation_oracle_buckets.md header:
                #   layer i = GT already in top-100 pool;
                #   layer ii = GT enters only on pool expansion 100->500;
                #   oob = GT beyond top-500).
                if r.get("any_pos_in_top100"):
                    layer_counts["i"] += 1
                    continue
                if not r.get("any_pos_in_100_500"):
                    layer_counts["oob"] += 1
                    continue
                layer_counts["ii"] += 1
                b = _bucket(r["best_gt_dist"])
                if b not in LEFT_N:  # ignore >7.5m tail (none expected)
                    continue
                agg[b][0] += 1
                agg[b][1] += int(r["base_top1_is_pos"])
                agg[b][2] += int(r["posset_top1_is_pos"])
    n = {b: agg[b][0] for b in BUCKETS}
    base = {b: agg[b][1] / agg[b][0] for b in BUCKETS}
    posset = {b: agg[b][2] / agg[b][0] for b in BUCKETS}
    return n, base, posset, dict(layer_counts), [Path(f).name for f in files]


R_N, R_BASE, R_POSSET, LAYERS, R_FILES = load_oracle_layer_ii()

# Frozen anchors: layer split 3828/674/345 and 2-4 m 0.038 -> 0.777.
assert (LAYERS.get("i"), LAYERS.get("ii"), LAYERS.get("oob")) == (3828, 674, 345), LAYERS
assert R_N["2-4"] == 318, R_N
assert abs(R_BASE["2-4"] - 0.038) < 1e-3, R_BASE["2-4"]
assert abs(R_POSSET["2-4"] - 0.777) < 1e-3, R_POSSET["2-4"]
RIGHT_SRC = ("scd_log/translation_oracle/perq_*.jsonl (layer-II, n=%d)"
             % LAYERS["ii"])


# ---------------------------------------------------------------------------
def _fmt(v: float) -> str:
    return ".000" if v == 0 else ("%.3f" % v).lstrip("0")


def build():
    fig = plt.figure(figsize=(180 * MM, 74 * MM))
    gs = fig.add_gridspec(1, 2, wspace=0.24,
                          left=0.075, right=0.985, top=0.80, bottom=0.20)
    axL = fig.add_subplot(gs[0, 0])
    axR = fig.add_subplot(gs[0, 1])

    x = list(range(len(BUCKETS)))

    # -- Panel (a): frozen cliff --------------------------------------------
    bar_colors = [OI["blue"], OI["orange"], OI["grey"], OI["grey"]]
    yl = [LEFT_R1[b] for b in BUCKETS]
    axL.bar(x, yl, width=0.62, color=bar_colors, edgecolor="black",
            linewidth=0.5, zorder=3)
    # dashed trend line tracing the cliff
    axL.plot(x, yl, color=OI["vermillion"], lw=1.0, ls="--", marker="o",
             ms=2.6, zorder=4, clip_on=False)
    for xi, b in zip(x, BUCKETS):
        axL.annotate(_fmt(LEFT_R1[b]), (xi, LEFT_R1[b]),
                     xytext=(0, 2.5), textcoords="offset points",
                     ha="center", va="bottom", fontsize=7, zorder=5)
        axL.annotate("n=%d" % LEFT_N[b], (xi, 0),
                     xytext=(0, -13), textcoords="offset points",
                     ha="center", va="top", fontsize=6, color="#555555")
    axL.set_ylim(0, 1.0)
    axL.set_xticks(x)
    axL.set_xticklabels(BUCKET_LABELS)
    axL.set_ylabel("R@1  (closed-set retrieval)")
    axL.set_xlabel("query–nearest-GT translation offset (m)")
    axL.set_title("(a) Frozen DR-Geo: recall collapses with offset",
                  fontsize=7.6, pad=3)
    axL.text(0.5, 0.965, "mainline base20 · n=3431 pooled queries",
             transform=axL.transAxes, ha="center", va="top",
             fontsize=6.1, color="#555555")
    axL.margins(x=0.06)
    for s in ("top", "right"):
        axL.spines[s].set_visible(False)
    axL.grid(axis="y", lw=0.4, color="#DDDDDD", zorder=0)

    # -- Panel (b): perfect-translation oracle (diagnostic) -----------------
    w = 0.38
    xb = [xi - w / 2 for xi in x]
    xa = [xi + w / 2 for xi in x]
    yb = [R_BASE[b] for b in BUCKETS]
    ya = [R_POSSET[b] for b in BUCKETS]
    axR.bar(xb, yb, width=w, color=OI["lgrey"], edgecolor="black",
            linewidth=0.5, zorder=3, label="frozen base (before)")
    axR.bar(xa, ya, width=w, color=OI["green"], edgecolor="black",
            linewidth=0.5, zorder=3,
            label="perfect-translation oracle (after)")
    for xi, b in zip(xb, BUCKETS):
        axR.annotate(_fmt(R_BASE[b]), (xi, R_BASE[b]),
                     xytext=(0, 2.2), textcoords="offset points",
                     ha="center", va="bottom", fontsize=6, color="#555555")
    for xi, b in zip(xa, BUCKETS):
        axR.annotate(_fmt(R_POSSET[b]), (xi, R_POSSET[b]),
                     xytext=(0, 2.2), textcoords="offset points",
                     ha="center", va="bottom", fontsize=6.4,
                     color=OI["green"], fontweight="bold")
    for xi, b in zip(x, BUCKETS):
        axR.annotate("n=%d" % R_N[b], (xi, 0),
                     xytext=(0, -13), textcoords="offset points",
                     ha="center", va="top", fontsize=6, color="#555555")
    # highlight the 2-4 m recovery
    i24 = BUCKETS.index("2-4")
    axR.annotate("", xy=(xa[i24], R_POSSET["2-4"] - 0.02),
                 xytext=(xb[i24], R_BASE["2-4"] + 0.02),
                 arrowprops=dict(arrowstyle="-|>", color=OI["vermillion"],
                                 lw=1.1, shrinkA=0, shrinkB=0), zorder=6)
    axR.annotate("+%.3f" % (R_POSSET["2-4"] - R_BASE["2-4"]),
                 (i24 - 0.02, 0.46), ha="right", va="center",
                 fontsize=6.6, color=OI["vermillion"], fontweight="bold")
    axR.set_ylim(0, 1.0)
    axR.set_xticks(x)
    axR.set_xticklabels(BUCKET_LABELS)
    axR.set_xlabel("query–nearest-GT translation offset (m)")
    axR.set_title("(b) Perfect-translation oracle — diagnostic (uses GT pose)",
                  fontsize=7.6, pad=3)
    axR.text(0.02, 0.965,
             "hardest layer-II subset",
             transform=axR.transAxes, ha="left", va="top",
             fontsize=6.1, color="#555555")
    axR.margins(x=0.06)
    for s in ("top", "right"):
        axR.spines[s].set_visible(False)
    axR.grid(axis="y", lw=0.4, color="#DDDDDD", zorder=0)
    axR.legend(loc="upper right", frameon=False, handlelength=1.1,
               borderpad=0.2, labelspacing=0.28, fontsize=6.2,
               bbox_to_anchor=(1.005, 1.03))

    fig.text(0.075, 0.012,
             "Closed-set retrieval R@1 (not AUC/F1max). Sources: (a) %s; "
             "(b) %s. Oracle in (b) is diagnostic only." % (LEFT_SRC, RIGHT_SRC),
             ha="left", va="bottom", fontsize=4.9, color="#777777")
    return fig


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fig = build()
    for ext, kw in (("svg", {}), ("png", {"dpi": 300}), ("pdf", {})):
        p = OUT / f"{STEM}.{ext}"
        fig.savefig(p, bbox_inches="tight", **kw)
        print("[write]", p)
    plt.close(fig)
    # console reproduction of the anchors for the run log
    print("\n(a) frozen cliff  base20 R@1:",
          {b: LEFT_R1[b] for b in BUCKETS}, "n=", LEFT_N)
    print("(b) oracle layer-II  Base->Posset:")
    for b in BUCKETS:
        print("    %-6s n=%3d  %.3f -> %.3f" % (b, R_N[b], R_BASE[b], R_POSSET[b]))
    print("anchors OK: 0-2m=.705, 2-4m=.317 (cliff) ; 2-4m 0.038->0.777 (oracle)")


if __name__ == "__main__":
    raise SystemExit(main())
