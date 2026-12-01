"""Submap 分阶段累积可视化:同一路口(kaist04)4 个传感器(Ouster/Velodyne/Avia/Aeva)
各自的 submap 按前 K 帧累积出多张独立 PNG,点按高度 z 上色(Spectral_r)。展示单帧 vs
submap + 各传感器扫描模式差异;累积效果靠点数随 K 变密体现。

同一路口:所有传感器取 pose xy 最接近 pipeline 锚点(Avia 查询位)的 delta10 submap。
阶段自适应:各传感器 submap 帧数 N 略不同,1..N 均匀取 6 档。
高度归一化用各传感器全量点云的 z 范围,使同高度在各阶段同色。

用 cross-lidar-pr 专属环境出图(其 open3d 0.19 离屏可用):
用法: python project_plots/make_submap_accum_figure.py
输出 manuscripts/isprs/figures/fig_submap_accum_kaist04_<sensor>_<K>f.png(4 传感器 × ~6 档)
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

from project_paths import helipr_root, output_dir, project_root

REPO = project_root()
sys.path.insert(0, str(REPO))
RAW_ROOT = helipr_root() / "KAIST04"
ROUTES_JSON = REPO / "scd_log/pipeline_demo/routes_kaist04_Avia2Ouster.json"
OUTDIR = output_dir()
SUBMAP_ROOT = REPO / "log/kaist04/submap_voxel_02m"
SENSORS = ["Ouster", "Velodyne", "Avia", "Aeva"]
DELTA = "delta10"            # 4 传感器统一口径(都存在 delta10),便于横向对比
RADIUS_M = 25.0
N_STAGES = 6
CLIP_M = 45.0
CMAP = "Spectral_r"         # 按高度 z 上色:低处青绿、高处棕红,柔和有层次


def take_first_k(items, k):
    """前 k 个(k>len 时返回全量,k<=0 返回空)。"""
    return list(items[:max(0, k)])


def adaptive_stages(n_total, n_stages=N_STAGES):
    """1..n_total 均匀取 n_stages 档(去重升序)。各传感器 N 不同时自适应。"""
    if n_total <= 0:
        return []
    vals = np.linspace(1, n_total, n_stages).round().astype(int)
    return sorted(set(int(v) for v in vals))


def transform_to_keyframe(pts, frame_pose, kf_pose):
    """把 frame 系点变到 keyframe 系:T = inv(kf_pose) @ frame_pose;与
    cross_lidar_pr.preprocessing.submap.accumulate_submap 的单帧变换一致。"""
    T = np.linalg.inv(kf_pose.astype(np.float64)) @ frame_pose.astype(np.float64)
    R = T[:3, :3]; t = T[:3, 3]
    return np.asarray(pts, dtype=np.float64)[:, :3] @ R.T + t


def height_colors(z, zmin, zmax):
    """点高度 z → Spectral_r RGB (M,3)。zmin/zmax 用全量点云范围归一化,
    使同一高度在各阶段同色。"""
    import matplotlib
    norm = (np.asarray(z, dtype=np.float64) - zmin) / max(1e-9, zmax - zmin)
    return matplotlib.colormaps[CMAP](np.clip(norm, 0.0, 1.0))[:, :3]


def pick_submap_ts(sensor, delta, anchor_xy):
    """选该 (sensor, delta) 下 pose xy 最接近 anchor_xy 的 submap,返回其 timestamp_ns。
    同一路口跨传感器对齐(同车同步,同位置 ≈ 同路口)。"""
    d = SUBMAP_ROOT / delta / sensor
    anchor = np.asarray(anchor_xy, dtype=np.float64)
    best_ts, best_d = None, np.inf
    for p in d.glob("submap_*.npz"):
        with np.load(p, allow_pickle=True) as z:
            xy = np.asarray(z["pose"], dtype=np.float64)[:2, 3]
            ts = int(z["timestamp_ns"])
        dd = float(np.hypot(*(xy - anchor)))
        if dd < best_d:
            best_d, best_ts = dd, ts
    if best_ts is None:
        raise FileNotFoundError(f"no submaps under {d}")
    print(f"[pick] {sensor}/{delta}: ts={best_ts} (dist to anchor {best_d:.2f} m)")
    return best_ts


def load_constituent_frames(sensor, delta, q_ts):
    """还原 (sensor, delta, q_ts) submap 的构成帧:返回 (frames, kf_ts)。
    frames = [(pts_in_kf (Nj,3), order_idx), ...] 按时间序;order_idx ∈ 0..n-1。"""
    from cross_lidar_pr.datasets.sensor_readers import READERS, parse_gt_pose
    from cross_lidar_pr.preprocessing.keyframes import neighbors_within_radius

    with np.load(SUBMAP_ROOT / delta / sensor / f"submap_{q_ts}.npz", allow_pickle=True) as z:
        scan_idx = int(z["scan_idx"]); num_frames = int(z["num_frames"])

    gt = parse_gt_pose(RAW_ROOT / "LiDAR_GT" / f"global_{sensor}_gt.txt")
    bin_dir = RAW_ROOT / "LIDAR" / sensor
    path_by_ts = {int(p.stem): p for p in bin_dir.glob("*.bin")}
    seq_ts_list = sorted(ts for ts in path_by_ts if ts in gt)
    seq_poses = np.stack([gt[ts] for ts in seq_ts_list])           # (S,4,4)

    # scan_idx 是原始全序列里的索引;此处按 (bin ∩ gt) 重建序列,用 q_ts 定位 keyframe
    # 避免 bin/gt 过滤导致索引漂移。
    if scan_idx < len(seq_ts_list) and seq_ts_list[scan_idx] == q_ts:
        key_idx = scan_idx
    else:
        key_idx = seq_ts_list.index(q_ts)
        print(f"[warn] {sensor}: scan_idx {scan_idx} 与重建序列错位,改用 q_ts 定位 "
              f"key_idx={key_idx}", file=sys.stderr)
    kf_ts = seq_ts_list[key_idx]
    assert kf_ts == q_ts, f"keyframe ts {kf_ts} != submap ts {q_ts}"
    kf_pose = gt[kf_ts]

    idx_list = list(neighbors_within_radius(seq_poses, key_idx, RADIUS_M))
    if len(idx_list) != num_frames:
        print(f"[warn] {sensor}: reproduced {len(idx_list)} frames != num_frames {num_frames}; "
              f"按实际 idx_list 出图", file=sys.stderr)

    reader = READERS[sensor]
    frames = []
    for order, j in enumerate(sorted(idx_list)):               # 时间序(升序)
        ts_j = seq_ts_list[j]
        p = path_by_ts.get(ts_j)
        if p is None or not p.exists():
            print(f"[warn] {sensor}: raw bin missing ts={ts_j}; skip frame", file=sys.stderr)
            continue
        pts = np.asarray(reader(p), dtype=np.float64)[:, :3]
        frames.append((transform_to_keyframe(pts, gt[ts_j], kf_pose), order))
    print(f"[load] {sensor}: {len(frames)} frames (num_frames={num_frames}) kf_ts={kf_ts}")
    return frames, kf_ts


def _render_points(pts, colors, view, w=760, h=620, ps=2.5, fov=40.0):
    """Open3D 离屏渲染点云 → RGB numpy (h,w,3)。view=(center,eye,up) 固定相机。
    注:无 EGL 回退(本机离屏可用);若换无 EGL 环境,参照 partition_render.render 的
    Visualizer 回退自行补。"""
    import open3d as o3d
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts[:, :3])
    pcd.colors = o3d.utility.Vector3dVector(colors)
    rnd = o3d.visualization.rendering.OffscreenRenderer(w, h)
    rnd.scene.set_background([0, 0, 0, 1])
    mat = o3d.visualization.rendering.MaterialRecord(); mat.shader = "defaultUnlit"; mat.point_size = ps
    rnd.scene.add_geometry("pcd", pcd, mat)
    c, eye, up = view
    rnd.setup_camera(float(fov), c.astype(float), eye.astype(float), up.astype(float))
    return np.asarray(rnd.render_to_image())[:, :, :3]


def _render_sensor(sensor, anchor_xy, plt, default_view):
    """为一个传感器出多档累积图。"""
    q_ts = pick_submap_ts(sensor, DELTA, anchor_xy)
    frames, _ = load_constituent_frames(sensor, DELTA, q_ts)
    n_total = len(frames)
    if n_total == 0:
        print(f"[warn] {sensor}: 0 frames; skip", file=sys.stderr)
        return
    # 预裁剪每帧到水平 45m(以关键帧原点)
    cropped = [(p[np.hypot(p[:, 0], p[:, 1]) <= CLIP_M], o) for p, o in frames]
    # 相机 + 高度归一化:用全量累积点云算一次,固定给该传感器所有阶段
    full = np.vstack([p for p, _ in cropped]) if cropped else np.zeros((1, 3))
    view = default_view(full, elev_deg=30.0, dist_factor=1.8)
    # 用 2/98 分位数(而非 min/max)归一化:裁掉少数极高/极低点,让主体点铺满整个
    # 色带,高度层次更分明
    zmin, zmax = (float(v) for v in np.percentile(full[:, 2], [2, 98]))
    for K in adaptive_stages(n_total):
        sel = take_first_k(cropped, K)
        pts = np.vstack([p for p, _ in sel])
        img = _render_points(pts, height_colors(pts[:, 2], zmin, zmax), view)
        fig, ax = plt.subplots(figsize=(4.2, 3.6))
        ax.imshow(img); ax.axis("off")
        ax.set_title(f"{sensor} submap — {min(K, n_total)} / {n_total} frames", fontsize=11)
        out = OUTDIR / f"fig_submap_accum_kaist04_{sensor}_{K}f.png"
        fig.tight_layout(); fig.savefig(out, dpi=200, bbox_inches="tight"); plt.close(fig)
        print(f"[saved] {out}  ({len(pts)} pts)")


def main():
    import json
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from cross_lidar_pr.viz.partition_render import default_view

    anchor_xy = np.asarray(json.loads(ROUTES_JSON.read_text())["chosen"]["q_xy"])
    OUTDIR.mkdir(parents=True, exist_ok=True)
    for sensor in SENSORS:
        _render_sensor(sensor, anchor_xy, plt, default_view)


if __name__ == "__main__":
    raise SystemExit(main())
