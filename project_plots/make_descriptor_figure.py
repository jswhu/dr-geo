"""招牌算法图 A:描述符可视化(对标 SC 矩阵热图)。

构图=同一地点 × 两传感器(Ouster 稠密宽FOV / Avia 稀疏窄FOV,HeLiPR 同车同步
→ 同索引 submap 同地点)× 三种编码:
  列1 Max-height (SC-style):极坐标 θ×r 每格 max(z) —— SC 的编码方式,无观测/空之分;
  列2 Relative height (ours):yaw_value —— 我们的相对高度值;
  列3 Support mask (ours):yaw_mask —— 区分"未观测"(视场外/被遮挡)与"观测到的空"。

卖点:Avia 行 max-height 大片为 0(SC 无法区分"没看到"与"看到为空");我们的
mask 明确标出视场覆盖 → 跨传感器相似度只在共同支撑域上比较。

用法:python3 project_plots/make_descriptor_figure.py [--seq kaist04] [--idx N]
不给 --idx 则在前 600 个 submap 里自动挑 Ouster/Avia 支撑度差异最大的一个。
输出 manuscripts/isprs/figures/fig_descriptor_viz.{png,svg,pdf}。
"""
from __future__ import annotations
import argparse
import glob
import sys
from pathlib import Path

import numpy as np

from project_paths import output_dir, project_root

REPO = project_root()
sys.path.insert(0, str(REPO))
from cross_lidar_pr.descriptor.io import load_descriptor  # noqa: E402

DESC = REPO / "log/kaist04/descriptors/relheight_logq90_v3d/db5"
SUBMAP = REPO / "log/kaist04/submap_voxel_02m/delta5"
OUT = output_dir()
N_THETA, N_R = 60, 20
R_MIN, R_MAX = 2.0, 25.0


def maxz_polar(pts):
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    r = np.hypot(x, y)
    th = np.arctan2(y, x)
    ti = ((th + np.pi) / (2 * np.pi) * N_THETA).astype(int).clip(0, N_THETA - 1)
    ri = ((r - R_MIN) / (R_MAX - R_MIN) * N_R).astype(int)
    m = (ri >= 0) & (ri < N_R)
    flat = ti[m] * N_R + ri[m]
    grid = np.full(N_THETA * N_R, -np.inf)
    np.maximum.at(grid, flat, z[m])
    grid[~np.isfinite(grid)] = np.nan
    return grid.reshape(N_THETA, N_R)


def load_idx(sensor, idx):
    dp = sorted(glob.glob(str(DESC / sensor / "submap_*.npz")))[idx]
    sp = sorted(glob.glob(str(SUBMAP / sensor / "submap_*.npz")))[idx]
    d = load_descriptor(Path(dp))
    with np.load(sp, allow_pickle=True) as z:
        pts = np.asarray(z["points"], dtype=np.float64)
    return d, pts


def cover(sensor, idx):
    d = load_descriptor(Path(sorted(glob.glob(str(DESC / sensor / "submap_*.npz")))[idx]))
    return float(d.yaw_mask.mean())


def pick_idx(n_scan=600):
    """挑 Ouster 支撑高、Avia 支撑低(差异最大)的索引。"""
    n = min(n_scan, len(glob.glob(str(DESC / "Avia" / "submap_*.npz"))),
            len(glob.glob(str(DESC / "Ouster" / "submap_*.npz"))))
    best, bgap = 0, -1
    for i in range(10, n, 10):
        ou, av = cover("Ouster", i), cover("Avia", i)
        if ou - av > bgap:
            bgap, best = ou - av, i
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="kaist04")
    ap.add_argument("--idx", type=int, default=-1)
    args = ap.parse_args()
    global DESC, SUBMAP
    if args.seq != "kaist04":
        DESC = REPO / f"log/{args.seq}/descriptors/relheight_logq90_v3d/db5"
        SUBMAP = REPO / f"log/{args.seq}/submap_voxel_02m/delta5"

    idx = args.idx if args.idx >= 0 else pick_idx()
    print(f"[pick] seq={args.seq} idx={idx} "
          f"cover Ouster={cover('Ouster', idx):.2f} Avia={cover('Avia', idx):.2f}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    sensors = [("Ouster", "Ouster OS2-128\n360°×22.5°, dense"),
               ("Avia", "Livox Avia\n70°×77°, sparse")]
    col_titles = ["(a) Max-height\n(Scan-Context style)",
                  "(b) Relative height\n(ours)",
                  "(c) Support mask\n(ours)"]

    fig, axes = plt.subplots(2, 3, figsize=(9.5, 5.2))
    for row, (sensor, slabel) in enumerate(sensors):
        d, pts = load_idx(sensor, idx)
        mh = maxz_polar(pts)                      # θ×r
        val = np.where(d.yaw_mask > 0, d.yaw_value, np.nan)
        msk = d.yaw_mask.astype(float)
        grids = [mh, val, msk]
        cmaps = ["viridis", "magma", ListedColormap(["#1b1b3a", "#f2c640"])]
        for col, (g, cm) in enumerate(zip(grids, cmaps)):
            ax = axes[row, col]
            im = ax.imshow(g.T, aspect="auto", origin="lower", cmap=cm,
                           interpolation="nearest",
                           vmin=0 if col == 2 else None, vmax=1 if col == 2 else None)
            if row == 0:
                ax.set_title(col_titles[col], fontsize=9)
            if col == 0:
                ax.set_ylabel(slabel + "\n\nrange r →", fontsize=8)
            ax.set_xticks([]); ax.set_yticks([])
            if row == 1:
                ax.set_xlabel("azimuth θ →", fontsize=8)
    fig.suptitle("Same place, two sensors — Scan-Context encoding (a) cannot tell "
                 "'unobserved' from 'empty';\nour support mask (c) makes the "
                 "distinction explicit, enabling common-support similarity",
                 fontsize=9.5)
    fig.text(0.5, 0.005, "Support mask (c) — navy: unobserved (out-of-FOV / "
             "occluded)    gold: observed", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg", "pdf"):
        fig.savefig(OUT / f"fig_descriptor_viz.{ext}",
                    dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {OUT}/fig_descriptor_viz.{{png,svg,pdf}}")


if __name__ == "__main__":
    raise SystemExit(main())
