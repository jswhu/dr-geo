"""F3 — DR-Geo matching-process signature figure (paper §4).

Assembles a single multi-panel (a->d) figure that walks one Avia->Ouster @ kaist04
match through the four DR-Geo stages, in the spirit of BTC's triangle-matching figure:

  (a) descriptor            -- polar-context partition of the query submap
  (b) dual-route retrieval  -- polar-context U relative-height candidate map (GT-rank annotated)
  (c) yaw alignment         -- descriptor-estimated yaw applied, query/db overlaid
  (d) DR-Geo geometric verdict -- BEV common-support view + 3D point-cloud overlay

Panels (a), (c), (d-BEV), (d-cloud) reuse the pre-rendered PNGs under manuscripts/isprs/figures/
(fig_pipeline_kaist04_Avia2Ouster_*). Panel (b) is re-drawn natively from the cached
routes JSON so its route labels obey the manuscript naming redline
("polar-context route" / "relative-height route", NOT the internal "max-height"/"rel-height").

Output: manuscripts/isprs/2026-07-04-submission/figures/fig_matching_process.{svg,png,pdf}, 190 mm double column.
Run:   python3 project_plots/make_matching_process_figure.py     (anaconda 3.x; matplotlib+numpy+PIL, no open3d)
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

from project_paths import output_dir, project_root

REPO = project_root()
PANELS_DIR = REPO / "manuscripts/isprs/figures"
STEM = "fig_pipeline_kaist04_Avia2Ouster"
ROUTES_JSON = REPO / "scd_log/pipeline_demo/routes_kaist04_Avia2Ouster.json"
OUTDIR = output_dir()
OUT_STEM = "fig_matching_process"

MM = 1.0 / 25.4                      # mm -> inch
FIG_W_IN = 190.0 * MM                # double-column 190 mm
FIG_H_IN = 5.55                      # tuned so panels pack with minimal whitespace

# panel (b) route colours (match generator; labels are the compliant ones)
C_MISS, C_POLAR, C_BOTH, C_RELH = "#555555", "#2c9bd6", "#8ed64a", "#f08000"


def classify_routes(in_sc, in_rh):
    """0=neither 1=polar-context only 2=relative-height only 3=both routes."""
    s = np.asarray(in_sc, bool).astype(int)
    r = np.asarray(in_rh, bool).astype(int)
    return s + 2 * r


def _scatter_routes(ax, db_xy, cat, gxr, gyr, scale=1.0, label=True):
    """Draw dual-route-coloured db points + query + GT (main axes & zoom inset share this).
    Route labels obey the manuscript redline: polar-context / relative-height."""
    specs = [(0, C_MISS, 2.0, "retrieval miss", "none", 2),
             (1, C_POLAR, 7, "polar-context route", "none", 2),
             (3, C_BOTH, 11, "both routes", "none", 3),
             (2, C_RELH, 14, "relative-height route", "black", 4)]
    for k, c, s, lab, ec, z in specs:
        m = cat == k
        if not m.any():
            continue
        ax.scatter(db_xy[m, 0], db_xy[m, 1], s=s * scale, c=c,
                   label=(lab if label else None), edgecolors=ec, linewidths=0.4, zorder=z)
    ax.scatter([0], [0], marker="^", s=170 * scale, c="white", edgecolors="k",
               linewidths=1.2, label=("query" if label else None), zorder=5)
    ax.scatter([gxr], [gyr], marker="*", s=380 * scale, facecolors="none",
               edgecolors="#ff2d2d", linewidths=2.4,
               label=("true match (GT)" if label else None), zorder=6)
    ax.set_aspect("equal")
    ax.set_facecolor("black")


def draw_panel_b(ax, rec):
    """Native re-draw of the dual-route retrieval panel with compliant route terminology."""
    db_xy = np.asarray(rec["db_xy"])
    cat = classify_routes(rec["in_sc"], rec["in_rh"])
    qx, qy = rec["chosen"]["q_xy"]
    gx, gy = rec["chosen"]["gt_xy"]
    db_xy = db_xy - [qx, qy]
    gxr, gyr = gx - qx, gy - qy                      # query-centred frame
    _scatter_routes(ax, db_xy, cat, gxr, gyr, scale=1.0, label=True)
    cx = 0.5 * (db_xy[:, 0].min() + db_xy[:, 0].max())
    cy = 0.5 * (db_xy[:, 1].min() + db_xy[:, 1].max())
    half = 0.5 * max(db_xy[:, 0].max() - db_xy[:, 0].min(),
                     db_xy[:, 1].max() - db_xy[:, 1].min()) * 1.06
    ax.set_xlim(cx - half, cx + half)
    ax.set_ylim(cy - half, cy + half)
    ax.set_xticks([])
    ax.set_yticks([])
    rsc = rec["chosen"]["rank_sc_gt"] + 1
    rrh = rec["chosen"]["rank_rh_gt"] + 1
    ax.text(0.02, 0.985,
            f"GT rank:\npolar-context #{rsc}\nrelative-height #{rrh}",
            transform=ax.transAxes, color="white", fontsize=6.6, va="top", ha="left",
            linespacing=1.3, zorder=8,
            bbox=dict(facecolor="black", alpha=0.6, edgecolor="none", pad=1.5))
    ax.legend(fontsize=6.2, loc="lower right", framealpha=0.45, markerscale=0.5)
    # zoom inset centred on GT so co-located sc/rh/both/GT separate visually
    zr = 15.0
    axin = ax.inset_axes([0.60, 0.56, 0.38, 0.38])
    _scatter_routes(axin, db_xy, cat, gxr, gyr, scale=2.2, label=False)
    axin.set_xlim(gxr - zr, gxr + zr)
    axin.set_ylim(gyr - zr, gyr + zr)
    axin.set_xticks([])
    axin.set_yticks([])
    for sp in axin.spines.values():
        sp.set_color("white")
    axin.set_title(f"zoom @ GT  ±{zr:.0f} m", fontsize=6.4, color="white", pad=2)
    ax.indicate_inset_zoom(axin, edgecolor="white", alpha=0.55)
    ax.set_title("(b) Dual-route retrieval\n(polar-context ∪ relative-height)",
                 fontsize=8.5)


def _imshow_png(ax, path, missing, crop_top=0.0, anchor=None):
    """Show a pre-rendered PNG panel, or a visible placeholder if absent.
    crop_top: fraction of rows to drop from the top (removes a baked-in title band).
    anchor: axes anchor for the aspect-preserved image (e.g. 'N' to top-align)."""
    import matplotlib.image as mpimg
    if path.exists():
        img = mpimg.imread(path)
        if crop_top > 0:
            img = img[int(crop_top * img.shape[0]):, :, :]
        ax.imshow(img)
        if anchor:
            ax.set_anchor(anchor)
    else:
        missing.append(path.name)
        ax.add_patch(__import__("matplotlib").patches.Rectangle(
            (0, 0), 1, 1, transform=ax.transAxes, facecolor="#eeeeee", edgecolor="red"))
        ax.text(0.5, 0.5, f"MISSING\n{path.name}", transform=ax.transAxes,
                ha="center", va="center", color="red", fontsize=7)
    ax.axis("off")


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch

    rec = json.loads(ROUTES_JSON.read_text())
    OUTDIR.mkdir(parents=True, exist_ok=True)
    missing = []

    p_a = PANELS_DIR / f"{STEM}_a_descriptor.png"
    p_c = PANELS_DIR / f"{STEM}_c_yaw.png"
    p_dbev = PANELS_DIR / f"{STEM}_d_bev.png"
    p_dcloud = PANELS_DIR / f"{STEM}_d_cloud.png"

    fig = plt.figure(figsize=(FIG_W_IN, FIG_H_IN))

    # --- top row: (a) descriptor -> (b) dual-route -> (c) yaw --------------------
    top_b, top_h = 0.555, 0.365       # leave headroom for panel (b)'s two-line title
    ax_a = fig.add_axes([0.020, top_b, 0.280, top_h])
    ax_b = fig.add_axes([0.360, top_b, 0.280, top_h])
    ax_c = fig.add_axes([0.700, top_b, 0.280, top_h])
    _imshow_png(ax_a, p_a, missing, anchor="N")     # top-align title with (b)
    draw_panel_b(ax_b, rec)
    _imshow_png(ax_c, p_c, missing, anchor="N")

    # --- bottom row: (d) geometric verdict = BEV view + 3D point-cloud overlay ---
    # baked "(d) DR-Geo geometric verdict ..." titles are cropped off each sub-panel;
    # one unified (d) header + short sub-captions carry the labelling instead.
    bot_b, bot_h = 0.010, 0.425
    ax_dbev = fig.add_axes([0.120, bot_b, 0.360, bot_h])
    ax_dcloud = fig.add_axes([0.510, bot_b, 0.370, bot_h])
    _imshow_png(ax_dbev, p_dbev, missing, crop_top=0.075, anchor="N")
    _imshow_png(ax_dcloud, p_dcloud, missing, crop_top=0.065, anchor="N")

    # --- flow arrows ------------------------------------------------------------
    ar = dict(arrowstyle="-|>", mutation_scale=16, lw=2.0, color="#c23b22",
              shrinkA=0, shrinkB=0)
    fig.add_artist(FancyArrowPatch((0.305, 0.735), (0.356, 0.735), **ar))   # a -> b
    fig.add_artist(FancyArrowPatch((0.645, 0.735), (0.696, 0.735), **ar))   # b -> c
    fig.add_artist(FancyArrowPatch((0.858, 0.548), (0.848, 0.452),          # c -> d
                                   connectionstyle="arc3,rad=-0.25", **ar))

    # unifying (d) stage header + short sub-captions above the two verdict views
    fig.text(0.47, 0.498, "(d)  DR-Geo geometric verdict — 3D voxel IoU = 0.14",
             ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#222222")
    fig.text(0.300, 0.468, "BEV common-support view", ha="center", va="bottom",
             fontsize=7.5, color="#333333")
    fig.text(0.685, 0.468, "3D point-cloud overlay — 0.5 m voxels", ha="center",
             va="bottom", fontsize=7.5, color="#333333")

    for ext in ("svg", "png", "pdf"):
        out = OUTDIR / f"{OUT_STEM}.{ext}"
        fig.savefig(out, dpi=300, format=ext)
        print(f"[saved] {out}")
    plt.close(fig)

    if missing:
        print(f"[WARN] missing panel PNGs: {missing}")
    else:
        print("[done] all 5 source panels present; F3 assembled.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
