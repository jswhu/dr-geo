"""Six heterogeneous-pair ablation heatmaps with a shared asinh color scale."""
from pathlib import Path
import hashlib
import json
import string

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, FuncNorm
import numpy as np
import pandas as pd

from plot_fonts import figure_font
from plot_paths import plot_paths

FONT_FAMILY = figure_font()
paths = plot_paths(__doc__)
ROOT = paths.output

from audit_panel_alignment import require_matplotlib_panel_alignment

SENSORS = ["Ouster", "Velodyne", "Avia", "Aeva"]
CODES = ["O", "V", "Av", "Ae"]
ENVIRONMENTS = ["KAIST", "DCC", "Riverside", "Roundabout", "Town", "Bridge"]
MODES = ["retrieval_only", "polar_only", "rh_only", "full_grid", "no_multiyaw", "zero_translation"]
NAMES = ["Retrieval ranking only", "Polar candidates only", "RH candidates only", "Without common-support handling", "Without extra yaw", "Zero translation"]
PAIRS = [f"{query}_to_{database}" for query in SENSORS for database in SENSORS if query != database]
DATABASE_CODES = [code for query in SENSORS for database, code in zip(SENSORS, CODES) if query != database]
WIDTH, HEIGHT = 183, 158


def configure_fonts():
    sources = []
    for weight in ["normal", "bold"]:
        path = Path(font_manager.findfont(font_manager.FontProperties(family=FONT_FAMILY, weight=weight), fallback_to_default=False))
        assert font_manager.get_font(path).family_name == FONT_FAMILY
        sources.append(dict(weight=weight, path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": [FONT_FAMILY], "font.size": 7,
        "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.linewidth": 0.5, "axes.edgecolor": "#697478",
        "xtick.major.size": 0, "ytick.major.size": 0,
        "xtick.major.pad": 3, "ytick.major.pad": 3,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "figure.facecolor": "white", "savefig.facecolor": "white",
        "legend.frameon": False,
    })
    (ROOT / "FONT_SOURCES.json").write_text(json.dumps(sources, indent=2) + "\n")


def prepare_data():
    data = pd.read_csv(paths.input / "data/sensor_pair_details_576.csv", float_precision="round_trip")
    original = pd.read_csv(paths.input / "data/original_paired_differences_672.csv", float_precision="round_trip")
    metrics = pd.read_csv(paths.input / "data/source_metrics_768.csv", float_precision="round_trip")
    verification = json.loads((paths.input / "data/FROZEN_STRIDE1_VERIFICATION.json").read_text())
    assert hashlib.sha256((paths.input / "data/source_metrics_768.csv").read_bytes()).hexdigest() == verification["outputs_sha256"]["stride1_metrics_768.csv"]
    key = ["mode", "environment", "cell"]
    assert len(data) == 576 and len(original) == 672 and len(metrics) == 768
    assert not data.duplicated(key).any()
    assert set(data["mode"]) == set(MODES)
    reference = original.set_index(key).reindex(data.set_index(key).index)
    assert np.array_equal(data.delta_r1_pp, reference.delta_r1_pp)
    assert ((data.full_r1 - data.variant_r1) * 100 - data.delta_r1_pp).abs().max() < 1e-10
    assert (data.full_correct / data.n_gt - data.full_r1).abs().max() < 1e-12
    assert (data.variant_correct / data.n_gt - data.variant_r1).abs().max() < 1e-12
    assert np.isfinite(data.delta_r1_pp).all() and data.delta_r1_pp.between(-5, 80).all()
    assert int(data.delta_r1_pp.lt(0).sum()) == 39
    # User-requested scientific subset: remove only same-sensor directions.
    full_data = data.copy()
    data = data[data.cell.isin(PAIRS)].copy()
    excluded = full_data[~full_data.cell.isin(PAIRS)].copy()
    assert len(PAIRS) == 12 and len(data) == 432 and len(excluded) == 144
    assert all(cell.split('_to_')[0] != cell.split('_to_')[1] for cell in data.cell)
    assert all(cell.split('_to_')[0] == cell.split('_to_')[1] for cell in excluded.cell)
    data.to_csv(ROOT / 'data/sensor_pair_details_432.csv', index=False)
    excluded.to_csv(ROOT / 'data/excluded_same_sensor_144.csv', index=False)
    negatives = int(data.delta_r1_pp.lt(0).sum())
    matrices, mapping = [], []
    for mode, name in zip(MODES, NAMES):
        rows = data.loc[data["mode"].eq(mode)]
        matrix = rows.pivot(index="environment", columns="cell", values="delta_r1_pp").loc[ENVIRONMENTS, PAIRS]
        assert matrix.shape == (6, 12) and not matrix.isna().any().any()
        check = metrics.loc[metrics["mode"].eq(mode) & metrics.cell.isin(PAIRS)].set_index(["environment", "cell"])
        observed = rows.set_index(["environment", "cell"]).reindex(check.index)
        assert np.array_equal(observed.variant_correct, check.correct)
        assert np.array_equal(observed.n_gt, check.n_gt)
        assert np.array_equal(observed.full_rescue, check.full_rescue)
        assert np.array_equal(observed.full_damage, check.full_damage)
        matrix.to_csv(ROOT / "data" / f"{mode}_matrix.csv")
        matrices.append(matrix.to_numpy())
        mapping.append(dict(panel=string.ascii_lowercase[len(mapping)], mode=mode, name=name, cells=72, negatives=int((matrix.to_numpy() < 0).sum())))
    (ROOT / "PANEL_INDEX.json").write_text(json.dumps(mapping, indent=2) + "\n")
    (ROOT / "qa/data_integrity.json").write_text(json.dumps(dict(
        status="pass", reference="relative2d/full", stride=1, inference_rerun=False,
        input_cells=576, displayed_cells=sum(m.size for m in matrices), negatives=negatives, zeros=int(data.delta_r1_pp.eq(0).sum()),
        excluded_cells=144, exclusion_rule='query_sensor == database_sensor', exclusion_reason='cross-sensor comparison',
        aggregation="none", no_penalty_omitted="previous explicit user request", original_paired_rows=672,
        identical_to_original_paired_values=True, frozen_metrics_sha256_matches=True,
        formula_max_abs_error=float(((data.full_r1-data.variant_r1)*100-data.delta_r1_pp).abs().max())
    ), indent=2) + "\n")
    return matrices


def make_colormap():
    # A single odd, smooth, monotonic transform expands modest effects for
    # both signs equally. All panels share the exact same mapping. Values,
    # labels and colorbar ticks remain in the original percentage-point unit.
    base = LinearSegmentedColormap.from_list("symmetric_effect", ["#B35E2B", "#F7F7F5", "#145A78"], N=16385)
    limit = float(np.arcsinh(80.0))
    transformed = np.linspace(np.arcsinh(-5.0), limit, 8193)
    colors = base((transformed + limit) / (2 * limit))
    norm = FuncNorm((np.arcsinh, np.sinh), vmin=-5, vmax=80, clip=False)
    probe = np.linspace(-5, 80, 10001)
    assert np.all(np.diff(norm(probe)) > 0)
    assert np.allclose(norm.inverse(norm(probe)), probe, rtol=1e-12, atol=1e-12)
    cmap = ListedColormap(colors, name="shared_asinh_effect")
    ticks = [-5, -2, -1, 0, 1, 2, 5, 10, 20, 40, 80]
    pd.DataFrame({'delta_r1_pp': ticks, 'color_coordinate': norm(ticks),
                  'rgba': [str(cmap(norm(t))) for t in ticks]}).to_csv(ROOT / 'data/color_mapping.csv', index=False)
    (ROOT / 'qa/color_mapping.json').write_text(json.dumps(dict(
        status='pass', transform='asinh(delta_r1_pp / 1.0)', inverse='sinh',
        shared_across_all_panels=True, zero_neutral=True, vmin=-5, vmax=80,
        per_panel_scaling=False, clipped_values=0, monotonic=True,
        inverse_round_trip_pass=True, ticks_original_pp=ticks), indent=2)+'\n')
    return cmap, norm


def render(matrices):
    fig = plt.figure(figsize=(7.204724409448819, 6.220472440944882), dpi=300)
    grid = fig.add_gridspec(3, 2, left=23/WIDTH, right=180/WIDTH, bottom=33/HEIGHT, top=144/HEIGHT,
                           wspace=18/69.5, hspace=15/27)
    cmap, norm = make_colormap()
    axes, annotations = [], []
    for i, (mode, matrix) in enumerate(zip(MODES, matrices)):
        ax = fig.add_subplot(grid[i // 2, i % 2])
        axes.append(ax)
        mesh = ax.pcolormesh(np.arange(13), np.arange(7), matrix, cmap=cmap, norm=norm,
                             edgecolors="white", linewidth=0.45, antialiased=False, shading="flat")
        ax.set_xlim(0, 12)
        ax.set_ylim(6, 0)
        ax.set_xticks(np.arange(12) + 0.5, DATABASE_CODES)
        ax.set_yticks(np.arange(6) + 0.5, ENVIRONMENTS)
        for boundary in [3, 6, 9]:
            ax.axvline(boundary, color="#697478", linewidth=0.65)
        for j, sensor in enumerate(SENSORS):
            ax.text(j * 3 + 1.5, 1.09, sensor, transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=7)
        ax.text(-0.255, 1.09, string.ascii_lowercase[i], transform=ax.transAxes,
                ha="left", va="bottom", fontsize=8, fontweight="bold")
        # Column-major text emission preserves one selectable PDF text object
        # per cell rather than merging neighboring numbers into whole rows.
        for col, row in np.ndindex((matrix.shape[1], matrix.shape[0])):
            value = float(matrix[row, col])
            rgb = np.asarray(cmap(norm(value))[:3])
            linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
            luminance = float(linear @ np.array([0.2126, 0.7152, 0.0722]))
            contrast_black = (luminance + 0.05) / 0.05
            contrast_white = 1.05 / (luminance + 0.05)
            color = "black" if contrast_black >= contrast_white else "white"
            label = f"{value:.1f}".replace("-", "−")
            text = ax.text(col + 0.5, row + 0.5, label, ha="center", va="center", color=color, fontsize=6)
            annotations.append((ax, text, dict(mode=mode, row=row, column=col, value=value,
                label=label, text_color=color, contrast=max(contrast_black, contrast_white))))
    fig.text(101.5/WIDTH, 154/HEIGHT, "Query LiDAR (column groups)", ha="center", va="center", fontsize=8)
    fig.text(101.5/WIDTH, 25.5/HEIGHT, "Database LiDAR", ha="center", va="center", fontsize=8)
    cax = fig.add_axes([41/WIDTH, 15/HEIGHT, 121/ WIDTH, 3/HEIGHT])
    bar = fig.colorbar(mesh, cax=cax, orientation="horizontal", ticks=[-5, -2, -1, 0, 1, 2, 5, 10, 20, 40, 80])
    bar.ax.tick_params(length=2, width=0.5, labelsize=7, pad=2)
    bar.outline.set_linewidth(0.5)
    bar.ax.minorticks_off()
    bar.set_label("R@1 loss after ablation (pp; asinh colour scale)", fontsize=8, labelpad=5)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    annotation_records = []
    for ax, text, record in annotations:
        bbox = text.get_window_extent(renderer)
        cell_width = ax.get_window_extent(renderer).width / 12
        cell_height = ax.get_window_extent(renderer).height / 6
        record.update(horizontal_clearance_pt=(cell_width-bbox.width)/fig.dpi*72,
                      vertical_clearance_pt=(cell_height-bbox.height)/fig.dpi*72)
        assert bbox.width < cell_width and bbox.height < cell_height, record
        assert record["contrast"] >= 4.5
        annotation_records.append(record)
    assert len(annotation_records) == 432
    (ROOT / "qa/cell_annotations.json").write_text(json.dumps(dict(status="pass",
        count=432, font_pt=6, decimals=1, annotations=annotation_records), ensure_ascii=False, indent=2) + "\n")
    require_matplotlib_panel_alignment(fig, axes=axes, panel_ids=MODES,
        json_out=ROOT / "qa/panel_alignment.json", overlay_svg=ROOT / "qa/panel_alignment.svg",
        tolerance_pt=1.5, gutter_tolerance_pt=1.5, require_panel_labels=True, strict=True)
    assert sum(len(ax.collections[0].get_array().flatten()) for ax in axes) == 432
    prefix = ROOT / "figures/module_ablation_heterogeneous_heatmaps"
    fig.savefig(prefix.with_suffix(".pdf"), metadata={"Title": "DR-Geo ablation by heterogeneous directed LiDAR pair and environment"})
    fig.savefig(prefix.with_suffix(".svg"))
    fig.savefig(prefix.with_suffix(".png"), dpi=600)
    fig.savefig(prefix.with_suffix(".tiff"), dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(ROOT / "figures/module_ablation_heterogeneous_heatmaps_preview.png", dpi=300)
    plt.close(fig)
    print("Rendered six heterogeneous heatmaps: 432 numerical labels, 12 directions, one shared asinh color scale.")


if __name__ == "__main__":
    configure_fonts()
    render(prepare_data())
