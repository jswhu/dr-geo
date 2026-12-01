"""Show the existing rejected candidate with an explicit shared structural crop."""
from pathlib import Path
import csv
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

from plot_paths import plot_paths
paths = plot_paths(__doc__)
ROOT = paths.output

from audit_panel_alignment import require_matplotlib_panel_alignment

BLUE, ORANGE = '#166E9C', '#D17732'
INK, MUTED, RULE, REJECT = '#243746', '#617381', '#DCE4E9', '#99586A'
width_mm = 183
W, H = width_mm, 145
PW = 54
FULL = [-10, 110, -40, 40]
ROI = [15, 65, -5, 32]


def project(points):
    a = np.deg2rad(35.0)
    return np.column_stack((points[:, 0], points[:, 1] * np.sin(a) + points[:, 2] * np.cos(a),
                            -points[:, 1] * np.cos(a) + points[:, 2] * np.sin(a)))


def mask(points, bounds):
    x0, x1, y0, y1 = bounds
    return ((points[:, 0] >= x0) & (points[:, 0] <= x1) &
            (points[:, 1] >= y0) & (points[:, 1] <= y1))


def text(fig, x, y, value, **kwargs):
    return fig.text(x / W, y / H, value, va='center',
                    fontsize=kwargs.pop('fontsize', 7.5), color=kwargs.pop('color', INK), **kwargs)


def line(fig, x0, x1, y, **kwargs):
    fig.add_artist(Line2D([x0 / W, x1 / W], [y / H, y / H],
                         transform=fig.transFigure, **kwargs))


def main():
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'],
                         'font.size': 7.5, 'pdf.fonttype': 42, 'svg.fonttype': 'none',
                         'savefig.facecolor': 'white'})
    figures, qa = ROOT / 'figures', ROOT / 'qa'
    figures.mkdir(exist_ok=True)
    qa.mkdir(exist_ok=True)
    cases = json.loads((paths.input / 'data/cases.json').read_text())
    case = next(c for c in cases if c['qi'] == 284)
    evidence = json.loads((paths.input / 'data/reject_audit_evidence.json').read_text())
    assert case['di'] == 27 and case['decision'] == 'Reject' and not case['correct']
    assert evidence['case'] == case
    assert evidence['ordered_identity_verified'] and evidence['saved_points_identical_to_figure']
    with np.load(paths.input / 'data/pointcloud_cases.npz') as z:
        q = z['q284_query'].copy()
        db = z['q284_database'].copy()
        aligned = z['q284_database_aligned'].copy()
    assert len(q) == 8094 and len(db) == 6147
    transform = np.asarray(evidence['frozen_frontend_db_to_query'])
    expected = db @ transform[:3, :3].T + transform[:3, 3]
    np.testing.assert_allclose(expected, aligned, atol=1e-10)
    q_pose = np.asarray(evidence['gt_pose_query'])
    db_pose = np.asarray(evidence['gt_pose_database'])
    xy_distance = float(np.linalg.norm(q_pose[:2, 3] - db_pose[:2, 3]))
    assert np.isclose(xy_distance, case['gt_xy_distance_m'], atol=1e-8)
    assert xy_distance > evidence['correct_place_rule']['max_xy_m']
    clouds = {'query': project(q), 'database_aligned': project(aligned)}
    for cloud in clouds.values():
        assert mask(cloud, FULL).all()
    counts = {key: dict(full=len(p), crop=int(mask(p, ROI).sum()),
                        excluded_from_crop=int((~mask(p, ROI)).sum())) for key, p in clouds.items()}
    fig = plt.figure(figsize=(W / 25.4, H / 25.4))
    text(fig, 4, 139, 'Rejected Top-1 candidate', fontsize=10, weight='bold', color=REJECT)
    text(fig, 179, 139, f'Confidence  {case["confidence"]:.4f}', fontsize=8,
         weight='bold', ha='right')
    line(fig, 4, 180, 134.5, color=RULE, linewidth=0.65)
    for x, title, subtitle, color in zip([31, 92, 153],
            ['Query', 'Retrieved Top-1', 'Alignment overlay'],
            ['Aeva', 'Avia · transformed', 'Frozen front-end transform'], [BLUE, ORANGE, INK]):
        text(fig, x, 129, title, fontsize=8.5, weight='bold', ha='center', color=color)
        text(fig, x, 124, subtitle, fontsize=7, ha='center', color=MUTED)
    text(fig, 4, 116.5, 'a   Full submaps', fontsize=8, weight='bold')
    text(fig, 179, 116.5, 'Outlined region enlarged below', fontsize=7, ha='right', color=MUTED)
    text(fig, 4, 65.5, 'b   Structural close-up', fontsize=8, weight='bold')
    text(fig, 179, 65.5, '2.4× linear magnification', fontsize=7, ha='right', color=MUTED)

    axes, panels = [], []
    layers = [[('query', BLUE)], [('database_aligned', ORANGE)],
              [('query', BLUE), ('database_aligned', ORANGE)]]
    for row, (bounds, top) in enumerate([(FULL, 112), (ROI, 60)]):
        x0, x1, y0, y1 = bounds
        mm_per_m = PW / (x1 - x0)
        height = (y1 - y0) * mm_per_m
        for col, layer in enumerate(layers):
            ax = fig.add_axes([(4 + 61 * col) / W, (top - height) / H, PW / W, height / H])
            axes.append(ax)
            ax.set_xlim(x0, x1)
            ax.set_ylim(y0, y1)
            ax.set_aspect('equal', adjustable='box')
            ax.axis('off')
            if col == 2:
                ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes,
                                       facecolor='#F4F7F9', edgecolor='none', zorder=-5))
            # The crop is explicit and shared; no point is sampled within it.
            selected = [(key, color, clouds[key][mask(clouds[key], bounds)]) for key, color in layer]
            xyz = np.vstack([p for _, _, p in selected])
            colors = np.concatenate([np.repeat(color, len(p)) for _, color, p in selected])
            order = np.argsort(xyz[:, 2], kind='stable')
            ax.scatter(xyz[order, 0], xyz[order, 1], c=colors[order],
                       s=0.34 if row == 0 else 0.55, marker='o', alpha=0.88,
                       linewidths=0, rasterized=True, zorder=2)
            if row == 0:
                ax.add_patch(Rectangle((ROI[0], ROI[2]), ROI[1] - ROI[0], ROI[3] - ROI[2],
                                       facecolor='none', edgecolor='#536A7C', linewidth=0.85,
                                       linestyle=(0, (4, 2.5)), zorder=5))
            panels.append(dict(id=f'{chr(97 + row)}{col + 1}', row=row, column=col,
                               n_points=len(xyz), source_arrays=[key for key, _ in layer],
                               bounds_uv_m=bounds, mm_per_m=mm_per_m))
        scale_m = 20 if row == 0 else 10
        scale_y = 72 if row == 0 else 15
        scale_mm = scale_m * mm_per_m
        line(fig, 4, 4 + scale_mm, scale_y, color=INK, linewidth=1.6)
        text(fig, 4 + scale_mm + 2.5, scale_y, f'{scale_m} m', fontsize=7)
    line(fig, 4, 180, 68.8, color=RULE, linewidth=0.65)
    text(fig, 4, 5.8, f'GT XY separation  {xy_distance:.1f} m', fontsize=7.5)
    text(fig, 179, 5.8, f'Geometry score  {case["score"]:.6f}', fontsize=7.5, ha='right')
    fig.canvas.draw()
    for ax, panel in zip(axes, panels):
        p0, px, py = ax.transData.transform([[0, 0], [10, 0], [0, 10]])
        dx, dy = np.linalg.norm(px - p0), np.linalg.norm(py - p0)
        assert np.isclose(dx, dy)
        assert np.isclose(dx / fig.dpi * 25.4, 10 * panel['mm_per_m'])
    report = require_matplotlib_panel_alignment(
        fig, axes=axes, panel_ids=[p['id'] for p in panels],
        row_groups=[['a1', 'a2', 'a3'], ['b1', 'b2', 'b3']],
        column_groups=[['a1', 'b1'], ['a2', 'b2'], ['a3', 'b3']],
        tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=True,
        json_out=qa / 'panel_alignment.json', overlay_svg=qa / 'panel_alignment.svg')
    fig.savefig(figures / 'fig_reject_closeup.pdf', dpi=600)
    fig.savefig(figures / 'fig_reject_closeup.svg', dpi=600)
    fig.savefig(figures / 'fig_reject_closeup.png', dpi=600)
    fig.savefig(figures / 'fig_reject_closeup.tiff', dpi=600,
                pil_kwargs={'compression': 'tiff_lzw'})
    fig.savefig(figures / 'fig_reject_closeup_preview.png', dpi=300)
    plt.close(fig)
    metadata = dict(size_mm=[W, H], png_dpi=600, preview_dpi=300,
                    full_bounds_uv_m=FULL, crop_bounds_uv_m=ROI,
                    crop_linear_magnification=2.4, counts=counts, panels=panels,
                    crop_selection='Fixed visible structural region, qualitative illustration; no similarity maximization.',
                    projection='u=x; v=y*sin(35 degrees)+z*cos(35 degrees)',
                    database_panels='Saved frozen front-end transform into query frame in every panel.',
                    extra_sampling=False, icp_or_new_alignment=False,
                    gt_xy_distance_recomputed_m=xy_distance, confidence=case['confidence'],
                    geometry_score=case['score'], alignment_verdict=report['verdict'])
    (ROOT / 'rendering.json').write_text(json.dumps(metadata, indent=2) + '\n')
    with (ROOT / 'data/crop_counts.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=['cloud', 'full', 'crop', 'excluded_from_crop'])
        writer.writeheader()
        writer.writerows(dict(cloud=key, **value) for key, value in counts.items())
    print(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()
