"""Render all six complete database scenes in a common top-down orientation."""
from pathlib import Path
import argparse
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable

from plot_paths import plot_paths
paths = plot_paths(__doc__)
OUT = paths.output

from audit_panel_alignment import require_matplotlib_panel_alignment

ENVIRONMENTS = ['KAIST', 'DCC', 'Riverside', 'Roundabout', 'Town', 'Bridge']
HEIGHT_CMAP = LinearSegmentedColormap.from_list('scene_height',
    ['#D5E1E7', '#7197AD', '#34747D', '#2E566A', '#B88D48'])
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'],
                     'font.size': 7, 'pdf.fonttype': 42, 'svg.fonttype': 'none',
                     'savefig.facecolor': 'white', 'axes.linewidth': .6})


def projection(xyz, azimuth, elevation):
    a, e = np.deg2rad([azimuth, elevation])
    u = xyz[:, 0] * np.cos(a) - xyz[:, 1] * np.sin(a)
    across = xyz[:, 0] * np.sin(a) + xyz[:, 1] * np.cos(a)
    v = across * np.sin(e) + xyz[:, 2] * np.cos(e)
    depth = -across * np.cos(e) + xyz[:, 2] * np.sin(e)
    return np.column_stack([u, v]), depth


def projected_image(uv, depth, heights, limits, width_px, height_px):
    """Orthographic z-buffer: all voxel centroids participate in visibility."""
    x0, x1, y0, y1 = limits
    ix = np.floor((uv[:, 0] - x0) / (x1 - x0) * width_px).astype(np.int32)
    iy = np.floor((uv[:, 1] - y0) / (y1 - y0) * height_px).astype(np.int32)
    assert ((ix >= 0) & (ix < width_px) & (iy >= 0) & (iy < height_px)).all()
    pixels = iy.astype(np.int64) * width_px + ix
    nearest = np.full(height_px * width_px, -np.inf)
    np.maximum.at(nearest, pixels, depth)
    visible = depth == nearest[pixels]
    rgba = np.zeros((height_px * width_px, 4), dtype=np.float32)
    rgba[pixels[visible]] = HEIGHT_CMAP(heights[visible])
    return rgba.reshape(height_px, width_px, 4), int(visible.sum())


def render():
    width_mm, height_mm = 183, 130
    fig, axes = plt.subplots(2, 3, figsize=(width_mm / 25.4, height_mm / 25.4))
    fig.subplots_adjust(left=.015, right=.985, bottom=.08, top=.947, wspace=.07, hspace=.22)
    folder = OUT / 'figures'
    folder.mkdir(exist_ok=True)
    stem = folder / 'six_environments_global'
    records = []
    for i, (env, ax) in enumerate(zip(ENVIRONMENTS, axes.flat)):
        with np.load(paths.input / 'data' / f'{env}_global.npz') as z:
            xyz = z['xyz'].copy()
            input_bounds = z['input_bounds'].copy()
        origin = (xyz.min(axis=0) + xyz.max(axis=0)) / 2
        points = xyz - origin
        uv, depth = projection(points, 0, 90)
        lo, hi = input_bounds[:, :2] - origin[:2]
        center = (lo + hi) / 2
        # Fixed physical axes rectangles and equal metric scaling in both screen directions.
        panel_ratio = (ax.get_position().width * width_mm) / (ax.get_position().height * height_mm)
        span = max((hi[0] - lo[0]) * 1.08, (hi[1] - lo[1]) * panel_ratio * 1.17)
        height = span / panel_ratio
        ax.set_xlim(center[0] - span / 2, center[0] + span / 2)
        ax.set_ylim(center[1] - height / 2 - .025 * height, center[1] + height / 2 - .025 * height)
        ax.set_aspect('equal', adjustable='box')
        ax.set_axis_off()
        zmin, zmax = float(xyz[:, 2].min()), float(xyz[:, 2].max())
        relative_height = (xyz[:, 2] - zmin) / (zmax - zmin)
        x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
        width_px = int(np.ceil(ax.get_position().width * width_mm / 25.4 * 650))
        height_px = int(np.ceil(ax.get_position().height * height_mm / 25.4 * 650))
        rgba, visible_count = projected_image(uv, depth, relative_height,
            (x0, x1, y0, y1), width_px, height_px)
        ax.imshow(rgba, origin='lower', extent=(x0, x1, y0, y1), interpolation='none', aspect='equal')
        ax.text(0, 1.04, chr(97 + i), transform=ax.transAxes, ha='left', va='bottom',
                fontsize=9, weight='bold', color='#182E39')
        ax.text(.09, 1.04, env, transform=ax.transAxes, ha='left', va='bottom',
                fontsize=8.5, weight='bold', color='#182E39')
        scale = max(v for v in [5, 10, 20, 50, 100, 200, 500, 1000] if v < span * .27)
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        bx, by = x0 + .07 * span, y0 + .065 * height
        ax.plot([bx, bx + scale], [by, by], color='#182E39', lw=1.25, solid_capstyle='butt')
        ax.text(bx + scale / 2, by - .018 * height, f'{scale:g} m', ha='center', va='top',
                fontsize=6.5, color='#182E39')
        records.append(dict(environment=env, points=len(xyz), visible_voxel_centroids=visible_count,
                            image_shape_px=[height_px, width_px], color_elevation_minmax_m=[zmin,zmax],
                            color_mapping='Linear per-panel minimum/maximum elevation; shared palette, not shared altitude.',
                            azimuth_deg=0, elevation_deg=90, scale_m=scale,
                            full_input_extent_in_view=True, spatial_crop=None,
                            projected_limits_m=[list(ax.get_xlim()), list(ax.get_ylim())]))
    cax = fig.add_axes([.42, .025, .17, .01])
    cb = fig.colorbar(ScalarMappable(norm=Normalize(0,1), cmap=HEIGHT_CMAP), cax=cax, orientation='horizontal')
    cb.set_ticks([]); cb.outline.set_visible(False)
    fig.text(.409, .030, 'Low', ha='right', va='center', fontsize=6.5, color='#344957')
    fig.text(.601, .030, 'High', ha='left', va='center', fontsize=6.5, color='#344957')
    fig.text(.5, .052, 'Relative elevation within each panel', ha='center', va='center', fontsize=6.5, color='#344957')
    require_matplotlib_panel_alignment(fig, json_out=str(stem) + '.alignment.json',
        overlay_svg=str(stem) + '.alignment.svg', exclude_axes=[cax], require_panel_labels=True, strict=True)
    fig.savefig(str(stem) + '.pdf', dpi=600)
    fig.savefig(str(stem) + '.svg', dpi=600)
    fig.savefig(str(stem) + '.png', dpi=600)
    fig.savefig(str(stem) + '.tiff', dpi=600, pil_kwargs={'compression': 'tiff_lzw'})
    fig.savefig(str(stem) + '_preview.png', dpi=300)
    (folder / 'rendering.json').write_text(json.dumps(records, indent=2))
    plt.close(fig)
    print(stem, flush=True)


if __name__ == '__main__':
    render()
