"""Render frozen place-association cases with an explicit pending state."""
from pathlib import Path
import csv
import hashlib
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
INK, MUTED, RULE = '#243746', '#617381', '#DCE4E9'
STATE_COLORS = ['#247D6B', '#98752B', '#99586A']
DISPLAY_STATES = {'Accept': 'Accept', 'Verify': 'Pending verification', 'Reject': 'Reject'}
width_mm = 183
W, H = width_mm, 181
PANEL_W = 54
MM_PER_M = PANEL_W / 120
XLIM = [-10, 110]
YLIMS = [[-30, 60], [-60, 40], [-40, 40]]
POINT_SIZE, ALPHA = 0.34, 0.88


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def project(points):
    angle = np.deg2rad(35.0)
    return np.column_stack((points[:, 0],
                            points[:, 1] * np.sin(angle) + points[:, 2] * np.cos(angle),
                            -points[:, 1] * np.cos(angle) + points[:, 2] * np.sin(angle)))


def text(fig, x, y, value, **kwargs):
    return fig.text(x / W, y / H, value, va='center', color=kwargs.pop('color', INK),
                    fontsize=kwargs.pop('fontsize', 7.5), **kwargs)


def line(fig, x0, x1, y, **kwargs):
    fig.add_artist(Line2D([x0 / W, x1 / W], [y / H, y / H],
                         transform=fig.transFigure, **kwargs))


def main():
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'], 'font.size': 7.5,
        'pdf.fonttype': 42, 'svg.fonttype': 'none',
        'savefig.facecolor': 'white', 'axes.linewidth': 0.6,
    })
    figures, qa = ROOT / 'figures', ROOT / 'qa'
    figures.mkdir(exist_ok=True)
    qa.mkdir(exist_ok=True)
    cases = json.loads((paths.input / 'data/cases.json').read_text())
    frozen = json.loads((paths.input / 'data/original_rendering_grid.json').read_text())
    validation = json.loads((paths.input / 'data/original_validation.json').read_text())
    assert [c['decision'] for c in cases] == ['Accept', 'Verify', 'Reject']
    assert [c['qi'] for c in cases] == [171, 1802, 284]
    assert validation['verifier_executed'] is False
    assert validation['identity_and_frozen_labels_pass']
    with np.load(paths.input / 'data/pointcloud_cases.npz') as z:
        points = {key: z[key].copy() for key in z.files if z[key].ndim == 2}
    for case in cases:
        qi = case['qi']
        query, database = points[f'q{qi}_query'], points[f'q{qi}_database']
        assert len(query) == case['n_query_points']
        assert len(database) == case['n_database_points']
        angle = np.deg2rad(case['yaw_deg'])
        rotation = np.array([[np.cos(angle), -np.sin(angle), 0],
                             [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
        expected = database @ rotation.T + [case['shift_x_m'], case['shift_y_m'], 0]
        np.testing.assert_allclose(expected, points[f'q{qi}_database_aligned'], atol=1e-10)
        p = case['confidence']
        tier = ('Accept' if p >= validation['tau_accept'] else
                'Verify' if p >= validation['tau_verify'] else 'Reject')
        assert tier == case['decision']
    projected = {key: project(value) for key, value in points.items()}
    fig = plt.figure(figsize=(183 / 25.4, 181 / 25.4))
    centers = [31, 92, 153]
    for x, title, subtitle, color in zip(
            centers, ['Query', 'Retrieved Top-1', 'Alignment overlay'],
            ['Aeva', 'Avia', 'Query + database'], [BLUE, ORANGE, INK]):
        text(fig, x, 175.5, title, ha='center', fontsize=9, weight='bold', color=color)
        text(fig, x, 170.5, subtitle, ha='center', fontsize=7, color=MUTED)

    axes, panels = [], []
    top = 156.0
    for row, case in enumerate(cases):
        qi = case['qi']
        height = np.diff(YLIMS[row])[0] * MM_PER_M
        bottom = top - height
        head_y = top + 5.7
        text(fig, 4, head_y, f'{chr(97 + row)}   {DISPLAY_STATES[case["decision"]]}',
             fontsize=9.2, weight='bold', color=STATE_COLORS[row])
        text(fig, 66, head_y, f'Overlap score  {case["score"]:.6f}', fontsize=7)
        text(fig, 179, head_y, f'Confidence  {case["confidence"]:.4f}',
             ha='right', fontsize=8, weight='bold')
        line(fig, 4, 180, top + 2.1, color=RULE, linewidth=0.6)
        line(fig, 4, 29, top + 2.1, color=STATE_COLORS[row], linewidth=1.5)
        layers = [[(f'q{qi}_query', BLUE)], [(f'q{qi}_database', ORANGE)],
                  [(f'q{qi}_query', BLUE), (f'q{qi}_database_aligned', ORANGE)]]
        for col, layer in enumerate(layers):
            ax = fig.add_axes([(4 + col * 61) / W, bottom / H, PANEL_W / W, height / H])
            axes.append(ax)
            ax.set_xlim(XLIM)
            ax.set_ylim(YLIMS[row])
            ax.set_aspect('equal', adjustable='box')
            ax.axis('off')
            if col == 2:
                ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes,
                                       facecolor='#F4F7F9', edgecolor='none', zorder=-5))
            xyz = np.vstack([projected[key] for key, _ in layer])
            colors = np.concatenate([np.repeat(color, len(projected[key])) for key, color in layer])
            order = np.argsort(xyz[:, 2], kind='stable')
            ax.scatter(xyz[order, 0], xyz[order, 1], c=colors[order],
                       s=POINT_SIZE, marker='o', linewidths=0, alpha=ALPHA,
                       rasterized=True, zorder=2)
            inside = bool(np.all((xyz[:, 0] > XLIM[0]) & (xyz[:, 0] < XLIM[1]) &
                                 (xyz[:, 1] > YLIMS[row][0]) & (xyz[:, 1] < YLIMS[row][1])))
            assert inside
            prior = frozen['panels'][row * 3 + col]
            assert len(xyz) == prior['n_points']
            assert prior['source_arrays'] == [key for key, _ in layer]
            panels.append(dict(id=f'{chr(97 + row)}{col + 1}', row=row, column=col,
                               decision=case['decision'],
                               display_decision=DISPLAY_STATES[case['decision']], n_points=len(xyz),
                               source_arrays=[key for key, _ in layer],
                               xlim=XLIM, ylim=YLIMS[row], all_points_inside_axes=inside))
        top = bottom - 11.0

    # One physically calibrated scale for all nine panels.
    scale_x, scale_y = 4, 5.2
    line(fig, scale_x, scale_x + 20 * MM_PER_M, scale_y, color=INK, linewidth=1.7)
    text(fig, scale_x + 20 * MM_PER_M + 2.5, scale_y, '20 m', fontsize=7)
    fig.canvas.draw()
    scales, panel_scales = [], []
    projection_matrix = project(np.eye(3))[:, :2].T
    np.testing.assert_allclose(projection_matrix @ projection_matrix.T, np.eye(2), atol=1e-12)
    for panel, ax in zip(panels, axes):
        origin, px, py = ax.transData.transform([[0, 0], [20, 0], [0, 20]])
        dx, dy = np.linalg.norm(px - origin), np.linalg.norm(py - origin)
        assert np.isclose(dx, dy)
        assert not ax.get_autoscalex_on() and not ax.get_autoscaley_on()
        scales.append(dx / fig.dpi * 25.4)
        box = ax.get_window_extent()
        sx, sy = dx / fig.dpi * 25.4 / 20, dy / fig.dpi * 25.4 / 20
        np.testing.assert_allclose([sx, sy], [MM_PER_M, MM_PER_M], atol=1e-12)
        panel_scales.append(dict(
            id=panel['id'], projection='u=x; v=y*sin(35 deg)+z*cos(35 deg)',
            display_coordinates_unit='metre',
            x_mm_per_m=float(sx), y_mm_per_m=float(sy),
            width_mm=float(box.width / fig.dpi * 25.4),
            height_mm=float(box.height / fig.dpi * 25.4),
            x_limits_m=list(ax.get_xlim()), y_limits_m=list(ax.get_ylim()),
            x_autoscale=False, y_autoscale=False))
    np.testing.assert_allclose(scales, [20 * MM_PER_M] * 9, atol=1e-10)
    (qa / 'shared_projection_scale.json').write_text(json.dumps(dict(
        projection_matrix_uv=projection_matrix.tolist(),
        orthonormal_projection_axes=True, all_panels_same_mm_per_m=True,
        scale_bar_m=20, expected_scale_bar_mm=20 * MM_PER_M,
        panels=panel_scales), indent=2) + '\n')
    alignment = require_matplotlib_panel_alignment(
        fig, axes=axes, panel_ids=[p['id'] for p in panels],
        row_groups=[[f'{letter}{col}' for col in [1, 2, 3]] for letter in 'abc'],
        column_groups=[[f'{letter}{col}' for letter in 'abc'] for col in [1, 2, 3]],
        json_out=qa / 'panel_alignment.json', overlay_svg=qa / 'panel_alignment.svg',
        tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=True)
    stem = figures / 'fig_three_state_clean'
    fig.savefig(figures / 'fig_three_state_clean.pdf', dpi=600)
    fig.savefig(figures / 'fig_three_state_clean.svg', dpi=600)
    fig.savefig(figures / 'fig_three_state_clean.png', dpi=600)
    fig.savefig(figures / 'fig_three_state_clean.tiff', dpi=600,
                pil_kwargs={'compression': 'tiff_lzw'})
    fig.savefig(figures / 'fig_three_state_clean_preview.png', dpi=300)
    # Row crops are QA views of the same figure, not separate scientific exports.
    from matplotlib.transforms import Bbox
    row_bounds = [(114, 165), (58, 114), (11, 58)]
    for label, (low, high) in zip('abc', row_bounds):
        fig.savefig(qa / f'row_{label}.png', dpi=300,
                    bbox_inches=Bbox.from_extents(0, low / 25.4, W / 25.4, high / 25.4))
    plt.close(fig)
    render = dict(size_mm=[W, H], png_dpi=600, preview_dpi=300,
                  point_size_pt2=POINT_SIZE, marker='o', alpha=ALPHA,
                  colors=dict(query=BLUE, database=ORANGE), projection=frozen['projection'],
                  common_mm_per_m=MM_PER_M, scale_bar_m=20, scale_bar_mm=20 * MM_PER_M,
                  panels=panels, extra_sampling=False, all_saved_points_visible=True,
                  alignment_verdict=alignment['verdict'],
                  transforms=frozen['transforms'], verification_executed=False,
                  confidence_target='correctness of the Top-1 place association',
                  score_display_label='Overlap score',
                  display_states=DISPLAY_STATES,
                  original_source_hashes={name: sha(paths.input / 'data' / name) for name in
                      ['cases.json', 'cases.csv', 'pointcloud_cases.npz',
                       'original_rendering_grid.json', 'original_validation.json']})
    (ROOT / 'rendering.json').write_text(json.dumps(render, indent=2) + '\n')
    with (ROOT / 'data/panel_counts.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=['id', 'decision', 'column', 'n_points'])
        writer.writeheader()
        writer.writerows({key: p[key] for key in writer.fieldnames} for p in panels)
    print(json.dumps(dict(figure=str(stem), alignment=alignment['verdict'],
                         panel_counts=[p['n_points'] for p in panels],
                         all_points_visible=True), indent=2))


if __name__ == '__main__':
    main()
