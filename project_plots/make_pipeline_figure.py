"""DR-Geo 全流程点云演示图:描述符→双路检索→yaw 对齐→RH-IoU 裁决,出 4 张独立 PNG。
贯穿一个 Avia→Ouster @ kaist04 成功案例(数据来自 prep_pipeline_demo.py 的 JSON +
submap + relheight 描述符)。出图用 /usr/bin/python3。
用法: python project_plots/make_pipeline_figure.py
输出 manuscripts/isprs/figures/fig_pipeline_kaist04_Avia2Ouster_{a_descriptor,b_dualroute,c_yaw,d_rhiou}.png
  (a) 描述符极坐标分格点云  (b) 双路检索候选 BEV(含 GT 排名标注)
  (c) yaw 对齐跨传感器叠合   (d) RH-IoU 共同支撑裁决
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

from project_paths import output_dir, project_root

REPO = project_root()
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))  # eval_b4_l5_icp lives under scripts/ (panel_d import)
ROUTES_JSON = REPO / "scd_log/pipeline_demo/routes_kaist04_Avia2Ouster.json"
OUTDIR = output_dir()
STEM = "fig_pipeline_kaist04_Avia2Ouster"   # 4 张独立 panel: <STEM>_{a_descriptor,b_dualroute,c_yaw,d_rhiou}.png
SUBMAP_ROOT = REPO / "log"
# Cartesian occupancy 网格(与主线裁决 eval_b4_l5_icp / b1_hinge 的 iou3d 同口径)
CVOX, CBB_XY, CBB_ZLO, CBB_ZHI = 0.5, 25.0, -3.0, 7.0
# panel (d) 三视图(cloud/split/bev)统一配色:交集绿 / query-only 青 / db-only 橙
D_INTER, D_QONLY, D_DBONLY = (0.45, 0.85, 0.20), (0.20, 0.70, 1.0), (1.0, 0.55, 0.10)


def iou_overlap(q_mask, db_mask, yaw_shift):
    """支撑掩码 IoU。db 沿 theta(axis0)circular-roll yaw_shift 后与 q 比。
    返回 (intersection_count, union_count, iou)。"""
    db_r = np.roll(db_mask.astype(bool), int(yaw_shift), axis=0)
    qb = q_mask.astype(bool)
    inter = int((qb & db_r).sum()); union = int((qb | db_r).sum())
    iou = float(inter / union) if union else 0.0
    return inter, union, iou


def classify_routes(in_sc, in_rh):
    """逐 db:0=都不在 1=仅 sc 2=仅 rh 3=两路都在(交集)。返回 int 数组。"""
    s = np.asarray(in_sc, bool).astype(int); r = np.asarray(in_rh, bool).astype(int)
    return s + 2 * r


def load_submap_by_ts(seq, delta, sensor, ts_ns):
    """按 timestamp_ns 精确取 submap 点云 (N,3) float64(不靠索引对齐)。"""
    d = SUBMAP_ROOT / seq / "submap_voxel_02m" / delta / sensor
    hit = d / f"submap_{int(ts_ns)}.npz"
    if not hit.exists():
        raise FileNotFoundError(f"no submap ts={ts_ns} under {d}")
    with np.load(hit, allow_pickle=True) as z:
        return np.asarray(z["points"], dtype=np.float64)[:, :3]


def _o3d_panel(pts, colors, elev=30.0, dist=1.8, fov=42.0, ps=3.0, w=760, h=620, grid=False, view=None):
    """渲染一个 3D 点云 panel → RGB numpy (h,w,3)。复用共享渲染原语的相机。
    grid=True 时叠加极坐标网格线(扇区射线 + 环边界圆,贴地)。

    注:此处不带 partition_render.render() 那样的 Visualizer 回退——本机 EGL 离屏可用,
    一次性出图脚本从简;若换无 EGL 环境需自行补回退。"""
    import open3d as o3d
    from cross_lidar_pr.viz.partition_render import default_view, grid_lineset
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts[:, :3])
    pcd.colors = o3d.utility.Vector3dVector(colors)
    rnd = o3d.visualization.rendering.OffscreenRenderer(w, h)
    rnd.scene.set_background([0, 0, 0, 1])
    mat = o3d.visualization.rendering.MaterialRecord(); mat.shader = "defaultUnlit"; mat.point_size = ps
    rnd.scene.add_geometry("pcd", pcd, mat)
    if grid:
        lmat = o3d.visualization.rendering.MaterialRecord(); lmat.shader = "unlitLine"; lmat.line_width = 1.0
        rnd.scene.add_geometry("grid", grid_lineset(), lmat)
    c, eye, up = view if view is not None else default_view(pts, elev_deg=elev, dist_factor=dist)
    rnd.setup_camera(fov, c.astype(float), eye.astype(float), up.astype(float))
    return np.asarray(rnd.render_to_image())[:, :, :3]


def _rot_z(deg):
    # 入参是「度数」(内部转弧度),与 eval_dualroute_geo 里 ev._rot_z(弧度) 单位约定相反,勿混用
    a = np.radians(deg); c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def panel_a_descriptor(rec):
    """Avia query submap 极坐标 bin 上色。"""
    from cross_lidar_pr.viz.partition_render import polar_bins, bin_colors
    pts = load_submap_by_ts(rec["seq"], "delta10", rec["qs"], rec["chosen"]["q_ts"])
    keep = np.hypot(pts[:, 0], pts[:, 1]) <= 45.0
    pts = pts[keep]
    bid, valid = polar_bins(pts)
    return _o3d_panel(pts, bin_colors(bid, valid, seed=0), ps=4.0, grid=True)  # Avia 稀疏,点大些 + 叠极坐标网格


def panel_c_yaw(rec):
    """query(灰)+ top-1 db(橙),应用描述符 yaw 后对齐叠加。"""
    DEG = 360.0 / 60.0
    q = load_submap_by_ts(rec["seq"], "delta10", rec["qs"], rec["chosen"]["q_ts"])
    db = load_submap_by_ts(rec.get("dseq", rec["seq"]), "delta5", rec["ds"], rec["chosen"]["gt_ts"])
    db_al = (_rot_z(rec["chosen"]["rh_shift_gt"] * DEG) @ db[:, :3].T).T
    pts = np.vstack([q[np.hypot(q[:, 0], q[:, 1]) <= 45.0],
                     db_al[np.hypot(db_al[:, 0], db_al[:, 1]) <= 45.0]])
    nq = int((np.hypot(q[:, 0], q[:, 1]) <= 45.0).sum())
    # query=亮青(Avia 稀疏,需高对比才看得见) / db=橙(Ouster 稠密)
    col = np.zeros((len(pts), 3)); col[:nq] = [0.35, 0.95, 1.0]; col[nq:] = [1.0, 0.5, 0.0]
    return _o3d_panel(pts, col, ps=3.5)


def _scatter_routes(ax, db_xy, cat, gxr, gyr, scale=1.0, label=True):
    """把双路着色的 db 点 + query + GT 画到 ax(主图与放大插图共用)。
    rh-only 最后画+黑边,少数点也显眼;scale 放大插图里把点放大。"""
    specs = [(0, "#555555", 2.0, "retrieval miss", "none", 2),
             (1, "#2c9bd6", 7, "max-height route", "none", 2),
             (3, "#8ed64a", 11, "both routes", "none", 3),
             (2, "#f08000", 14, "rel-height route", "black", 4)]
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
    ax.set_aspect("equal"); ax.set_facecolor("black")


def panel_b_bev(rec, ax):
    """matplotlib BEV(全景)+ 右上 ±15m 放大插图。db 位置按双路着色,真匹配空心星 +
    query + GT 排名标注。本例 rh-only 与 both 在路口同位重叠,主图分不开 → 插图放大后
    橙色 rh-route 才看得清。图例只列图上真有的类别。"""
    db_xy = np.asarray(rec["db_xy"]); cat = classify_routes(rec["in_sc"], rec["in_rh"])
    qx, qy = rec["chosen"]["q_xy"]; gx, gy = rec["chosen"]["gt_xy"]
    db_xy = db_xy - [qx, qy]; gxr, gyr = gx - qx, gy - qy   # 以 query 为原点
    _scatter_routes(ax, db_xy, cat, gxr, gyr, scale=1.0, label=True)
    # 主图视野=整张地图(全部库点,含未召回灰点),居中+等比例铺满,看清轨迹全貌
    cx = 0.5 * (db_xy[:, 0].min() + db_xy[:, 0].max())
    cy = 0.5 * (db_xy[:, 1].min() + db_xy[:, 1].max())
    half = 0.5 * max(db_xy[:, 0].max() - db_xy[:, 0].min(),
                     db_xy[:, 1].max() - db_xy[:, 1].min()) * 1.06
    ax.set_xlim(cx - half, cx + half); ax.set_ylim(cy - half, cy + half)
    ax.tick_params(colors="none")
    rsc = rec["chosen"]["rank_sc_gt"] + 1; rrh = rec["chosen"]["rank_rh_gt"] + 1
    ax.text(0.02, 0.985, f"GT rank:\nmax-height #{rsc}\nrel-height #{rrh}",
            transform=ax.transAxes, color="white", fontsize=7.5, va="top", ha="left",
            linespacing=1.3, zorder=8,
            bbox=dict(facecolor="black", alpha=0.6, edgecolor="none", pad=1.5))
    ax.legend(fontsize=7.5, loc="lower right", framealpha=0.45, markerscale=0.5)
    # 右上放大插图:以 GT 为中心 ±ZR,把同位重叠的 sc/rh/both/GT 分开
    zr = 15.0
    axin = ax.inset_axes([0.6, 0.56, 0.38, 0.38])
    _scatter_routes(axin, db_xy, cat, gxr, gyr, scale=2.2, label=False)
    axin.set_xlim(gxr - zr, gxr + zr); axin.set_ylim(gyr - zr, gyr + zr)
    axin.set_xticks([]); axin.set_yticks([])
    for sp in axin.spines.values():
        sp.set_color("white")
    axin.set_title(f"zoom @ GT  ±{zr:.0f} m", fontsize=7.5, color="white", pad=2)
    ax.indicate_inset_zoom(axin, edgecolor="white", alpha=0.55)
    ax.set_title("(b) Dual-route retrieval (max-height U rel-height)", fontsize=11)


def panel_d_iou(rec, ax):
    """RH-IoU:q/db 的 2D yaw_mask 支撑(theta×r,与 rh_full_order 匹配同款)滚动 rh_shift
    后重叠;交集绿、独占灰。"""
    from eval_dualroute_geo import load_yvym                # 与 RH 路同源的 2D yaw_mask
    pay = REPO / f"log/{rec['seq']}/descriptors/relheight_logq90_v3d"
    _, q_ym = load_yvym(pay, "q10", rec["qs"])
    _, db_ym = load_yvym(pay, "db5", rec["ds"])
    qi = rec["chosen"]["qi"]; gt = rec["chosen"]["gt_db_idx"]; sft = rec["chosen"]["rh_shift_gt"]
    qm = np.asarray(q_ym[qi]).astype(bool)
    dm = np.roll(np.asarray(db_ym[gt]).astype(bool), int(sft), axis=0)
    inter, union, iou = iou_overlap(qm, dm, 0)            # dm 已滚动
    rgb = np.zeros((*qm.shape, 3))
    rgb[qm & ~dm] = [0.4, 0.4, 0.4]; rgb[~qm & dm] = [0.4, 0.4, 0.4]
    rgb[qm & dm] = [0.5, 0.78, 0.25]                      # 交集绿
    ax.imshow(np.transpose(rgb, (1, 0, 2)), origin="lower", aspect="auto")
    ax.set_title(f"(d) DR-Geo geometric verdict — common-support overlap (IoU = {iou:.2f}, top-1)",
                 fontsize=11)
    ax.set_xlabel("azimuth theta"); ax.set_ylabel("range r"); ax.set_xticks([]); ax.set_yticks([])


def _cart_idx(pts):
    """点 → 0.5m 体素整数下标 (ix,iy,iz) + 界内掩码 m;与主线 iou3d 同网格。"""
    nx = ny = int(2 * CBB_XY / CVOX); nz = int((CBB_ZHI - CBB_ZLO) / CVOX)
    ix = ((pts[:, 0] + CBB_XY) / CVOX).astype(np.int32)
    iy = ((pts[:, 1] + CBB_XY) / CVOX).astype(np.int32)
    iz = ((pts[:, 2] - CBB_ZLO) / CVOX).astype(np.int32)
    m = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny) & (iz >= 0) & (iz < nz)
    return ix, iy, iz, m, (nx, ny, nz)


def _cart_occ(pts):
    """点云 → (NX,NY,NZ) bool occupancy(0.5m 体素)。"""
    ix, iy, iz, m, shape = _cart_idx(pts)
    g = np.zeros(shape, bool); g[ix[m], iy[m], iz[m]] = True
    return g


def _voxel_centers(g):
    """occupancy grid → 占据体素的中心坐标 (M,3)。"""
    ii = np.argwhere(g)
    return np.column_stack([ii[:, 0] * CVOX - CBB_XY + CVOX / 2,
                            ii[:, 1] * CVOX - CBB_XY + CVOX / 2,
                            ii[:, 2] * CVOX + CBB_ZLO + CVOX / 2])


def panel_d_iou_cloud(rec, ax):
    """RH-IoU 裁决的【点云演示】(matplotlib 3D):q(Avia)+db(Ouster GT)按描述符 yaw 对齐后
    量化到 0.5m 笛卡尔体素(主线裁决同网格),画体素中心点——交集绿(大,两传感器都覆盖)、
    query 独占青、db 独占橙(淡小,Ouster 360°覆盖广故多,弱化以突出交集)。
    用体素中心而非原始点:密度对称,不被 Ouster 稠密点淹没。IoU=主线裁决的 3D voxel IoU
    (零平移=对齐后原始重叠)。返回 iou。"""
    DEG = 360.0 / 60.0
    q = load_submap_by_ts(rec["seq"], "delta10", rec["qs"], rec["chosen"]["q_ts"])
    db = load_submap_by_ts(rec.get("dseq", rec["seq"]), "delta5", rec["ds"], rec["chosen"]["gt_ts"])
    db = (_rot_z(rec["chosen"]["rh_shift_gt"] * DEG) @ db[:, :3].T).T

    def crop(p):
        m = (np.abs(p[:, 0]) <= CBB_XY) & (np.abs(p[:, 1]) <= CBB_XY) & \
            (p[:, 2] >= CBB_ZLO) & (p[:, 2] <= CBB_ZHI)
        return p[m]
    q, db = crop(q), crop(db)
    qg, dg = _cart_occ(q), _cart_occ(db)
    inter = qg & dg
    iou = float(inter.sum()) / max(1, int((qg | dg).sum()))
    cd, cq, ci = _voxel_centers(dg & ~qg), _voxel_centers(qg & ~dg), _voxel_centers(inter)
    ax.scatter(cd[:, 0], cd[:, 1], cd[:, 2], color=D_DBONLY, s=3, alpha=0.16,
               label=f"db-only ({len(cd)})", depthshade=False, edgecolors="none")
    ax.scatter(cq[:, 0], cq[:, 1], cq[:, 2], color=D_QONLY, s=10, alpha=0.85,
               label=f"query-only ({len(cq)})", depthshade=False, edgecolors="none")
    ax.scatter(ci[:, 0], ci[:, 1], ci[:, 2], color=D_INTER, s=20,
               label=f"intersection ({len(ci)})", depthshade=False, edgecolors="none")
    ax.view_init(elev=42, azim=-60)
    ax.set_box_aspect((1, 1, 0.32))
    ax.set_xlabel("x (m)", fontsize=8); ax.set_ylabel("y (m)", fontsize=8)
    ax.set_zticks([])
    ax.set_title(f"(d) DR-Geo geometric verdict on point clouds — 0.5 m voxels (IoU = {iou:.2f})",
                 fontsize=10)
    ax.legend(loc="upper left", fontsize=7.5, markerscale=1.4, framealpha=0.5)
    return iou


def panel_d_iou_split(rec):
    """RH-IoU 裁决的【左右分开点云演示】:左=Ouster(db)、右=Avia(query),各自显示真实
    submap 点云;落在【共同占据体素】(0.5m,yaw 对齐后)的点统一标绿——一眼看出每个传感器
    各自扫到什么、哪些是两者重叠的。IoU=共同体素/并集。返回 (img_db, img_q, iou)。"""
    DEG = 360.0 / 60.0
    q = load_submap_by_ts(rec["seq"], "delta10", rec["qs"], rec["chosen"]["q_ts"])
    db = load_submap_by_ts(rec.get("dseq", rec["seq"]), "delta5", rec["ds"], rec["chosen"]["gt_ts"])
    db = (_rot_z(rec["chosen"]["rh_shift_gt"] * DEG) @ db[:, :3].T).T

    def crop(p):
        m = (np.abs(p[:, 0]) <= CBB_XY) & (np.abs(p[:, 1]) <= CBB_XY) & \
            (p[:, 2] >= CBB_ZLO) & (p[:, 2] <= CBB_ZHI)
        return p[m]
    q, db = crop(q), crop(db)
    qg, dg = _cart_occ(q), _cart_occ(db)
    inter = qg & dg
    iou = float(inter.sum()) / max(1, int((qg | dg).sum()))

    def colorize(p, own_rgb):
        ix, iy, iz, m, shape = _cart_idx(p)
        ix = np.clip(ix, 0, shape[0] - 1); iy = np.clip(iy, 0, shape[1] - 1)
        iz = np.clip(iz, 0, shape[2] - 1)
        on_inter = inter[ix, iy, iz] & m                  # 该点落在共同占据体素
        c = np.tile(np.asarray(own_rgb, float), (len(p), 1))
        c[on_inter] = list(D_INTER)                       # 共同=绿(三视图统一)
        return c
    from cross_lidar_pr.viz.partition_render import default_view
    view = default_view(np.vstack([q, db]), elev_deg=68.0, dist_factor=1.5)  # 两图共享准俯视
    img_db = _o3d_panel(db, colorize(db, list(D_DBONLY)), ps=2.0, view=view)  # Ouster 稠密→点小
    img_q = _o3d_panel(q, colorize(q, list(D_QONLY)), ps=4.0, view=view)      # Avia 稀疏→点大
    return img_db, img_q, iou


def panel_d_iou_bev(rec, ax):
    """RH-IoU 的【2D 俯视 BEV 叠合】:q/db 点云 yaw 对齐后量化到 0.5m 笛卡尔体素,沿 z 压成
    BEV occupancy,按共同占据上色——交集绿、query-only 青、db-only 橙、空黑。比 3D 点云干净
    (无遮挡堆叠)、比 θ×r 热图直观(真实 x-y 空间)。IoU 标 BEV 2D 占据 IoU(所见即所得;主线
    裁决用 3D voxel IoU,见 caption)。返回 iou。"""
    DEG = 360.0 / 60.0
    q = load_submap_by_ts(rec["seq"], "delta10", rec["qs"], rec["chosen"]["q_ts"])
    db = load_submap_by_ts(rec.get("dseq", rec["seq"]), "delta5", rec["ds"], rec["chosen"]["gt_ts"])
    db = (_rot_z(rec["chosen"]["rh_shift_gt"] * DEG) @ db[:, :3].T).T

    def crop(p):
        m = (np.abs(p[:, 0]) <= CBB_XY) & (np.abs(p[:, 1]) <= CBB_XY) & \
            (p[:, 2] >= CBB_ZLO) & (p[:, 2] <= CBB_ZHI)
        return p[m]
    q, db = crop(q), crop(db)
    qg3, dg3 = _cart_occ(q), _cart_occ(db)
    iou = float((qg3 & dg3).sum()) / max(1, int((qg3 | dg3).sum()))   # 3D voxel IoU(裁决口径,三视图统一)
    qb, dbb = qg3.any(axis=2), dg3.any(axis=2)            # BEV 投影(可视化)
    inter = qb & dbb
    rgb = np.zeros((*qb.shape, 3))
    rgb[qb & ~dbb] = D_QONLY                              # query-only 青
    rgb[~qb & dbb] = D_DBONLY                             # db-only 橙
    rgb[inter] = D_INTER                                  # 交集绿(最后,覆盖)
    ax.imshow(np.transpose(rgb, (1, 0, 2)), origin="lower",
              extent=[-CBB_XY, CBB_XY, -CBB_XY, CBB_XY])
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=D_INTER, label="intersection (both)"),
                       Patch(color=D_QONLY, label="query-only"),
                       Patch(color=D_DBONLY, label="db-only")],
              loc="upper right", fontsize=7.5, framealpha=0.6)
    ax.set_title(f"(d) DR-Geo geometric verdict — BEV view (3D voxel IoU = {iou:.2f})", fontsize=11)
    ax.set_xlabel("x (m)", fontsize=9); ax.set_ylabel("y (m)", fontsize=9)
    return iou


def _save_img_fig(img, title, out, plt):
    """把一张已渲染的 RGB 图(o3d panel)单独存成带标题的图。"""
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.imshow(img); ax.axis("off"); ax.set_title(title, fontsize=11)
    fig.tight_layout(); fig.savefig(out, dpi=200, bbox_inches="tight"); plt.close(fig)
    print(f"[saved] {out}")


def _save_ax_fig(draw_fn, rec, out, plt):
    """把一个画到 ax 的 panel(BEV/热图)单独存图。标题由 panel 函数自己设(含 IoU 等动态值)。"""
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    draw_fn(rec, ax)
    fig.tight_layout(); fig.savefig(out, dpi=200, bbox_inches="tight"); plt.close(fig)
    print(f"[saved] {out}")


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rec = json.loads(ROUTES_JSON.read_text())
    ctx = f"Avia→Ouster @ kaist04 (GT: SC rank {rec['chosen']['rank_sc_gt']} " \
          f"→ RH rank {rec['chosen']['rank_rh_gt']})"
    OUTDIR.mkdir(parents=True, exist_ok=True)
    # 4 张独立图(不合成大图)
    _save_img_fig(panel_a_descriptor(rec), "(a) Descriptor — polar partition",
                  OUTDIR / f"{STEM}_a_descriptor.png", plt)
    _save_ax_fig(panel_b_bev, rec, OUTDIR / f"{STEM}_b_dualroute.png", plt)
    _save_img_fig(panel_c_yaw(rec), "(c) Yaw alignment — descriptor-estimated",
                  OUTDIR / f"{STEM}_c_yaw.png", plt)
    _save_ax_fig(panel_d_iou_bev, rec, OUTDIR / f"{STEM}_d_bev.png", plt)  # panel d=点云 BEV(替代旧热图)
    print(f"[done] 4 separate panels under {OUTDIR}  | context: {ctx}")


def render_panel_b(routes_json, out_png, plt=None):
    """单独出 panel(b) 方形大图(BEV 适合方形;intra/inter 共用)。标题下补一行 context
    标明 传感器对 + session 对 + intra/inter,便于跨时段版与同序列版并排对比。
    纯 matplotlib(不触发 open3d),anaconda 3.12 亦可跑。"""
    if plt is None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    rec = json.loads(Path(routes_json).read_text())
    qseq = rec.get("qseq", rec.get("seq", "?")); dseq = rec.get("dseq", rec.get("seq", "?"))
    kind = "inter-session" if rec.get("inter", qseq != dseq) else "intra-session"
    sub = f"{rec['qs']}→{rec['ds']}   |   {qseq}→{dseq}   ({kind})"
    fig, ax = plt.subplots(figsize=(5.4, 5.2))
    panel_b_bev(rec, ax)
    ax.set_title(f"{ax.get_title()}\n{sub}", fontsize=10.5)
    fig.tight_layout(); fig.savefig(out_png, dpi=200, bbox_inches="tight"); plt.close(fig)
    print(f"[saved] {out_png}  ({kind}: {rec['qs']}->{rec['ds']}, {qseq}->{dseq})")


def render_panel_d_views(routes_json, out_prefix, plt=None):
    """出 panel(d) IoU 三视图(2D BEV / 3D 体素 / 左右分开),同 case、同配色、同 3D voxel IoU 口径。
    生成 <out_prefix>_d_bev.png / _d_cloud.png / _d_split.png(同一次匹配的三个角度,论文可并排)。"""
    if plt is None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (注册 3d 投影)
    rec = json.loads(Path(routes_json).read_text())
    fig, ax = plt.subplots(figsize=(5.2, 5.0)); ax.set_facecolor("black")
    panel_d_iou_bev(rec, ax)
    fig.tight_layout(); fig.savefig(f"{out_prefix}_d_bev.png", dpi=200, bbox_inches="tight"); plt.close(fig)
    fig = plt.figure(figsize=(5.4, 4.8)); ax = fig.add_subplot(111, projection="3d")
    panel_d_iou_cloud(rec, ax)
    fig.tight_layout(); fig.savefig(f"{out_prefix}_d_cloud.png", dpi=200, bbox_inches="tight"); plt.close(fig)
    img_db, img_q, iou = panel_d_iou_split(rec)
    fig, (axl, axr) = plt.subplots(1, 2, figsize=(9.6, 4.8))
    axl.imshow(img_db); axl.axis("off")
    axl.set_title(f"{rec['ds']} (db)\norange=db-only   green=shared", fontsize=9)
    axr.imshow(img_q); axr.axis("off")
    axr.set_title(f"{rec['qs']} (query)\ncyan=query-only   green=shared", fontsize=9)
    fig.suptitle(f"(d) DR-Geo geometric verdict — split view (3D voxel IoU = {iou:.2f})", fontsize=11)
    fig.tight_layout(); fig.savefig(f"{out_prefix}_d_split.png", dpi=200, bbox_inches="tight"); plt.close(fig)
    print(f"[saved] {out_prefix}_d_{{bev,cloud,split}}.png  (3D voxel IoU={iou:.3f})")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel-b", action="store_true",
                    help="只出 panel(b)方形大图(用 --routes/--out)")
    ap.add_argument("--panel-d", action="store_true",
                    help="只出 panel(d) IoU 三视图 bev/cloud/split(用 --routes/--out 作前缀)")
    ap.add_argument("--routes", default=str(ROUTES_JSON), help="routes JSON")
    ap.add_argument("--out", default="", help="输出路径(空=按 routes 名自动);panel-d 时作前缀")
    a = ap.parse_args()
    if a.panel_b:
        OUTDIR.mkdir(parents=True, exist_ok=True)
        out = a.out or str(OUTDIR / (Path(a.routes).stem.replace("routes_", "fig_pipeline_")
                                     + "_b_dualroute.png"))
        render_panel_b(a.routes, out)
    elif a.panel_d:
        OUTDIR.mkdir(parents=True, exist_ok=True)
        prefix = a.out or str(OUTDIR / Path(a.routes).stem.replace("routes_", "fig_pipeline_"))
        render_panel_d_views(a.routes, prefix)
    else:
        raise SystemExit(main())
