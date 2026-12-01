# DR-Geo

This repository currently provides the plotting code for the DR-Geo paper. **We will open-source the DR-Geo descriptor implementation after the paper is published.**

本仓库目前提供 DR-Geo 论文的绘图代码。论文正式见刊后，我们将开源 DR-Geo 描述符的源码。

The scripts cover precision–recall curves, retrieval gains, ablations, method diagrams, confidence diagnostics and point-cloud visualizations. A synthetic example is included below. Reproducing a paper figure requires its frozen research inputs.

## Try the PR grid

Tested with Python 3.11. Run from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python plots/demo_pr.py --output output/demo_pr.png
```

This produces a 4 × 4 sensor grid with eight synthetic series. The paper renderer reads the measured coordinates and their SHA-256 manifest.

## Render from frozen inputs

Point `--input` at the package directory listed below. Choose a separate directory for `--output`. The PR renderer writes six scene figures and a combined PDF. Scripts that use Arial fall back to Liberation Sans, then DejaVu Sans when necessary. Font selection can change text spacing.

```bash
python plots/render_pr.py --input /path/to/2026-10-13_pr_larger_text/source --output output/pr
python plots/ablation_cross_sensor.py --input /path/to/paper1_ablation_heterogeneous_heatmaps_20260919 --output output/ablation
python plots/confidence_risk.py --replay /path/to/drgeo_figure2_native100_20260905 --output output/risk
```

| Script in `plots/` | Figure | Input package or directory |
|---|---|---|
| `render_pr.py` | Six scene-specific PR grids, eight methods and 16 directed sensor pairs per scene | `2026-10-13_pr_larger_text/source` |
| `gain_r1.py` | R@1 gain over the best baseline, with separate historical and updated panels | `paper1_r1_gain_heatmap_nature_20260917` |
| `gain_auc_r1pct.py` | PR-AUC and R@1% gains over the best baseline for each pair | `paper1_auc_r1pct_gain_heatmaps_20260917` |
| `ablation_cross_sensor.py` | Six ablations across the 72 cross-sensor scene–pair combinations | `paper1_ablation_heterogeneous_heatmaps_20260919` |
| `ablation_all_pairs.py` | Six ablations across all 96 combinations | `paper1_ablation_six_heatmaps_numbers_20260919` |
| `valid_support.py` | Valid-support and descriptor panels, with a reference cloud | `DRGeo_Fig6_Fig7_valid_support_20260919/source` |
| `yaw_support.py` | Shared support, corrected distance and yaw hypotheses | `DRGeo_relative2d_paper_sync_20260919` |
| `scene_overview.py` | Global point-cloud views of six environments | `paper1_six_environments_global_20260917` |
| `confidence_states.py` | Accept, pending verification and reject cases | `paper1_three_state_clean_20260919` |
| `reject_closeup.py` | Rejected place-association case in detail | `paper1_reject_closeup_20260919` |
| `confidence_reliability.py` | Reliability on the three test environments of the historical exact-26 model | `paper1_reliability_20260917` |
| `confidence_risk.py` | Historical Native100 calibration and risk–coverage plots | `drgeo_figure2_native100_20260905` with `--replay` |

The October PR grids use the **relative2d/full** retrieval results. Confidence figures come from their named archives. In particular, the two historical calibration renderers use an earlier experiment. Use the listed inputs to preserve the distinction when comparing figures.

For PR input, place `input_manifest.json` beside `curve_data/`. Each `<scene>_<query>_to_<database>.npz` contains the ordered `methods` array and arrays `m0_recall`, `m0_precision`, …, `m7_recall`, `m7_precision`. Manifest paths are relative to the input directory. The other scripts read the named package’s existing CSV, JSON, or NPZ layout.

## Render from a research checkout

The six historical renderers in `project_plots/` use the original DR-Geo checkout layout, including its visualization helpers, descriptor caches and candidate records. Set the following paths in its Python environment. The 3D scripts require Open3D and a working offscreen renderer. Raw-scan views also use the sensor readers provided by the checkout.

```bash
export DRGEO_PROJECT=/path/to/cross-lidar-pr
export HELIPR_ROOT=/path/to/HeLiPR
export DRGEO_OUTPUT="$PWD/output/project_plots"
python project_plots/make_pipeline_figure.py --panel-b
```

| Script in `project_plots/` | Figure |
|---|---|
| `make_descriptor_figure.py` | Max height, relative height and support masks |
| `make_descriptor_partition_figure.py` | Polar partitions of a scan or submap |
| `make_submap_accum_figure.py` | Submap accumulation across sensors |
| `make_pipeline_figure.py` | Descriptor, retrieval, yaw alignment and geometric verification stages |
| `make_matching_process_figure.py` | Matching workflow assembled from the archived pipeline panels |
| `make_translation_decomposition_figure.py` | Translation sensitivity and oracle decomposition |
