"""招牌算法图 B:描述符空间分格点云可视化(SC/relheight 极坐标场景切分配图)。

把原始点云按"落在描述符的哪个极坐标 cell (θ 扇区 × r 环)"上色,用 Open3D
斜视 3D 渲染。近处一个 bin 点多成大色块、远处单条扫描环成变色弧线、中央黑洞
为传感器盲区、范围外远点保持白色 —— 复现参考图风格。

与 make_descriptor_figure.py(θ×r 热力图版)互补,不替代。

招牌图(复现参考图)用开阔场景的单帧扫描,地面同心环被切成彩色环带最直观:
  python project_plots/make_descriptor_partition_figure.py \\
      --seq roundabout01 --sensor Ouster --idx 900 --input scan
街道峡谷(如 kaist04)地面被遮挡,出不来开阔地面环,可用 --input submap 看立面分格。
相机默认值(elev/dist/fov/point-size)已按上面这条命令调好;可用同名 flag 微调。

用法(出图须 /usr/bin/python3,有 open3d 0.19 + sensor_readers cpython-38 栈):
  python project_plots/make_descriptor_partition_figure.py \\
      --seq <seq> --sensor <sensor> --idx <N> --input {scan,submap,both} [--grid]
输出 manuscripts/isprs/figures/fig_descriptor_partition_<seq>_<sensor>_<scan|submap>[_grid].png。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from project_paths import helipr_root, output_dir, project_root

REPO = project_root()
RAW_ROOT = helipr_root()
SUBMAP_ROOT = REPO / "log"
OUT_DIR = output_dir()

# 确保仓库根在 sys.path,使 /usr/bin/python3 (3.8) 也能找到 cross_lidar_pr 包
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from cross_lidar_pr.viz.partition_render import (  # noqa: F401  (re-export 供 CLI + 测试)
    N_THETA, N_R, R_MIN, R_MAX, PALETTE_LO, PALETTE_HI,
    polar_bins, bin_colors, default_view, grid_lineset, render,
)


def _raw_seq_name(seq: str) -> str:
    """submap 序列名(全小写)→ 原始数据目录名(HeLiPR 命名约定)。
    KAIST/DCC 全大写(KAIST04/DCC04),其余 Titlecase(Roundabout01/Town01/
    Bridge01/Riverside04)。"""
    s = seq.lower()
    if s.startswith("kaist") or s.startswith("dcc"):
        return seq.upper()
    return s[:1].upper() + s[1:]


def raw_bin_path(seq: str, sensor: str, ts_ns: int) -> Path:
    """单帧锚帧 raw bin 路径:<RAW_ROOT>/<SEQ>/LIDAR/<sensor>/<ts_ns>.bin。"""
    return RAW_ROOT / _raw_seq_name(seq) / "LIDAR" / sensor / f"{ts_ns}.bin"


def submap_paths(seq: str, sensor: str):
    """该 (seq, sensor) 下 0.2m voxel submap 列表,按文件名排序。

    依赖定宽 ns 时间戳文件名(submap_<19位时间戳>.npz),按字典序即时间序。
    """
    d = SUBMAP_ROOT / seq / "submap_voxel_02m" / "delta5" / sensor
    return sorted(d.glob("submap_*.npz"))


def load_submap(seq: str, sensor: str, idx: int):
    """读第 idx 个 submap → (points (N,3) float64, timestamp_ns int)。"""
    paths = submap_paths(seq, sensor)
    if not paths:
        d = SUBMAP_ROOT / seq / "submap_voxel_02m" / "delta5" / sensor
        raise FileNotFoundError(f"no submaps under {d}")
    if not (0 <= idx < len(paths)):
        raise IndexError(f"idx {idx} out of range [0,{len(paths)}) for {seq}/{sensor}")
    with np.load(paths[idx], allow_pickle=True) as z:
        pts = np.asarray(z["points"], dtype=np.float64)
        ts = int(z["timestamp_ns"])
    return pts, ts


def _resolve_raw_path(seq: str, sensor: str, ts_ns: int):
    """定位真实 raw bin:HeLiPR 各序列 lidar 子目录大小写不一(KAIST04=LIDAR,
    Roundabout01=lidar)。以 raw_bin_path 的规范路径(LIDAR)为首选,再试 lidar
    变体,返回首个命中或 None。"""
    canonical = raw_bin_path(seq, sensor, ts_ns)          # .../<SEQ>/LIDAR/<sensor>/<ts>.bin
    seq_dir = canonical.parents[2]                        # .../<SEQ>
    lower_variant = seq_dir / "lidar" / sensor / canonical.name
    for cand in (canonical, lower_variant):
        if cand.exists():
            return cand
    return None


def load_raw(seq: str, sensor: str, ts_ns: int):
    """读单帧锚帧 raw bin → points (N,3) float64;文件缺失返回 None(调用方告警跳过)。"""
    p = _resolve_raw_path(seq, sensor, ts_ns)
    if p is None:
        return None
    # 延迟导入:避免纯函数测试加载 cpython-38 的 sensor_readers 栈
    from cross_lidar_pr.datasets.sensor_readers import read_scan
    return np.asarray(read_scan(sensor, p), dtype=np.float64)


def _load_view(path):
    if path is None:
        return None
    d = json.loads(Path(path).read_text())
    return (np.asarray(d["center"]), np.asarray(d["eye"]), np.asarray(d["up"]))


def _render_one(pts, source_tag, args, view):
    # 渲染前按水平半径裁剪:远处稀疏白点(尤其单帧扫到 100m+)否则会占满画面,
    # 只保留描述符邻域 + 一圈白色边缘,贴合参考图。clip_radius<=0 关闭裁剪。
    if args.clip_radius > 0:
        keep = np.hypot(pts[:, 0], pts[:, 1]) <= args.clip_radius
        pts = pts[keep]
    bin_id, valid = polar_bins(pts)
    colors = bin_colors(bin_id, valid, seed=args.seed)
    if view is None:
        view = default_view(pts, elev_deg=args.elev, dist_factor=args.dist)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = f"{source_tag}_grid" if args.grid else source_tag
    out = OUT_DIR / f"fig_descriptor_partition_{args.seq}_{args.sensor}_{suffix}.png"
    render(pts, colors, out, view=view, grid=args.grid,
           point_size=args.point_size, fov=args.fov)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seq", default="kaist04")
    ap.add_argument("--sensor", default="Ouster")
    ap.add_argument("--idx", type=int, default=300)
    ap.add_argument("--input", choices=["scan", "submap", "both"], default="both")
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--view", default=None, help="JSON: {center,eye,up}")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clip-radius", dest="clip_radius", type=float, default=45.0,
                    help="渲染前裁掉水平半径外的点(m);<=0 关闭")
    ap.add_argument("--elev", type=float, default=32.0, help="相机仰角(度)")
    ap.add_argument("--dist", type=float, default=1.7, help="相机距离系数(×R_MAX)")
    ap.add_argument("--fov", type=float, default=38.0, help="垂直视场角(度);越小越拉近")
    ap.add_argument("--point-size", dest="point_size", type=float, default=3.5)
    args = ap.parse_args()
    view = _load_view(args.view)

    # submap 总是加载(也用于取锚帧 timestamp 给 scan)
    sub_pts, ts = load_submap(args.seq, args.sensor, args.idx)
    print(f"[load] {args.seq}/{args.sensor} idx={args.idx} "
          f"submap_pts={len(sub_pts)} ts={ts}")

    if args.input in ("submap", "both"):
        _render_one(sub_pts, "submap", args, view)

    if args.input in ("scan", "both"):
        raw = load_raw(args.seq, args.sensor, ts)
        if raw is None:
            print(f"[warn] raw bin missing for ts={ts}; skipping scan variant",
                  file=sys.stderr)
        else:
            print(f"[load] raw scan pts={len(raw)}")
            _render_one(raw, "scan", args, view)


if __name__ == "__main__":
    raise SystemExit(main())
