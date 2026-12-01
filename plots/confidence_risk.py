#!/usr/bin/env python3
"""Reproduce Figure 2 from frozen models or the delivered probability snapshot.

No estimator fitting, threshold selection, retrieval, or point-cloud processing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.special import expit
import scipy
import sklearn
from sklearn.metrics import roc_auc_score

ENVIRONMENTS = ['Roundabout', 'Town', 'Bridge']
SENSORS = ['Ouster', 'Velodyne', 'Avia', 'Aeva']
PLATT = 'native100_score_platt'
EXACT26 = 'native100_original26_logistic'
MODELS = [PLATT, EXACT26]
TAU_ACCEPT = 0.7929742372099579
TOL = 1e-12
STYLES = {
    PLATT: dict(color='#858090', linestyle='--', marker='o', label='Score + Platt'),
    EXACT26: dict(color='#205D91', linestyle='-', marker='s', label='Exact-26'),
}
FROZEN_COLOR = '#BC6A27'
REFERENCE_FILES = {
    'table5.csv': 'table5_existing_platt_vs_exact26_48cells.csv',
    'table6.csv': 'table6_frozen_exact26_48cells.csv',
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read_roundtrip(path):
    return pd.read_csv(path, float_precision='round_trip')


def write_csv(frame, path):
    frame.to_csv(path, index=False, float_format='%.17g', na_rep='')


def safe_copy(source, destination):
    if Path(source).resolve() != Path(destination).resolve():
        shutil.copy2(source, destination)


def reconstruct(test, record):
    x = test[record['features']].to_numpy(dtype=np.float64)
    if record['kind'] == 'logistic':
        medians = np.asarray(record['imputer_median'], dtype=float)
        missing = ~np.isfinite(x)
        x[missing] = np.broadcast_to(medians, x.shape)[missing]
        x = (x - np.asarray(record['scaler_mean'])) / np.asarray(record['scaler_scale'])
    else:
        require(record['kind'] == 'platt', 'Unexpected frozen scalar model kind')
        require(record['features'] == ['top1_score'], 'Platt feature changed')
        require(np.isfinite(x).all(), 'Platt input has missing values; do not invent preprocessing')
    return np.clip(expit(x @ np.asarray(record['coef']) + float(record['intercept'])), 1e-4, 1-1e-4)


def load_inputs(args, out):
    reference = out / 'reference'
    reference.mkdir(parents=True, exist_ok=True)
    sources = {}
    if args.replay:
        origin = args.replay.resolve()
        prior = json.loads((origin / 'QA.json').read_text())
        for rel in ['data/test_predictions.csv', 'reference/table5.csv',
                    'reference/table6.csv', 'reference/calibrator_models.json',
                    'reference/frozen_manifest.json']:
            require(sha256(origin / rel) == prior['output_sha256'][rel], 'Replay input hash mismatch: ' + rel)
        pred = read_roundtrip(origin / 'data/test_predictions.csv')
        for name in ['table5.csv', 'table6.csv', 'calibrator_models.json', 'frozen_manifest.json']:
            safe_copy(origin / 'reference' / name, reference / name)
        sources = prior['input_sha256']
        mode = 'delivered per-query probability snapshot; no reconstruction or fitting'
    else:
        require(args.frozen_root and args.tables_root, 'Provide --frozen-root and --tables-root, or --replay')
        frozen, tables = args.frozen_root, args.tables_root
        manifest_path = frozen / 'manifest.json'
        manifest = json.loads(manifest_path.read_text())
        require(manifest['uses_25m_data_or_models'] is False, 'Unexpected 25 m provenance')
        require(set(manifest['split']['test']) == set(ENVIRONMENTS), 'Test split mismatch')
        require(set(manifest['split']['calibration']) == {'KAIST', 'DCC', 'Riverside'}, 'Calibration split mismatch')
        model_path = frozen / 'calibrator_models.json'
        models = json.loads(model_path.read_text())
        require(len(models[EXACT26]['features']) == 26, 'Expected exact-26 model')
        dataset_path = frozen / 'confidence_dataset_native100_exact26.csv'
        # This parser is intentionally identical to the frozen table-export workflow.
        dataset = pd.read_csv(dataset_path)
        require(len(dataset) == 263700, 'Frozen dataset row count changed')
        test = dataset[dataset.split == 'test'].reset_index(drop=True)
        pred = test[['env', 'qs', 'ds', 'qi', 'has_gt_in_db', 'y_correct']].copy()
        for model in MODELS:
            pred[model] = reconstruct(test, models[model])
        for name, path in [('frozen_dataset', dataset_path), ('frozen_models', model_path),
                           ('frozen_manifest', manifest_path)]:
            sources[name] = sha256(path)
        # Verify these are still the same frozen sources used in the current tables.
        prior = json.loads((tables / 'verification.json').read_text())
        for path in [dataset_path, model_path]:
            expected = prior['source_sha256'].get(str(path.resolve()))
            require(expected is not None and sha256(path) == expected, 'Current table input hash mismatch: ' + path.name)
        for target, original in REFERENCE_FILES.items():
            safe_copy(tables / original, reference / target)
            sources[target] = sha256(tables / original)
        safe_copy(model_path, reference / 'calibrator_models.json')
        safe_copy(manifest_path, reference / 'frozen_manifest.json')
        mode = 'reconstructed from original frozen preprocessing and model coefficients; no fitting'
    require(len(pred) == 174400, 'Expected 174400 test proposals')
    require(not pred.duplicated(['env', 'qs', 'ds', 'qi']).any(), 'Duplicate proposal identity')
    require(set(pred.env) == set(ENVIRONMENTS), 'Unexpected test environment')
    require(set(pred.qs) == set(SENSORS) and set(pred.ds) == set(SENSORS), 'Unexpected sensors')
    require(set(pred.y_correct.unique()) <= {0, 1}, 'Invalid correctness labels')
    require(set(pred.has_gt_in_db.unique()) <= {False, True, 0, 1}, 'Invalid database-positive indicator')
    require((pred.loc[~pred.has_gt_in_db.astype(bool), 'y_correct'] == 0).all(), 'No-positive query marked correct')
    require(np.isfinite(pred[MODELS].to_numpy()).all(), 'Nonfinite probability')
    require(((pred[MODELS] >= 1e-4) & (pred[MODELS] <= 1-1e-4)).all().all(), 'Probability clipping changed')
    expected_keys = {(e, q, d) for e in ENVIRONMENTS for q in SENSORS for d in SENSORS}
    require(set(pred.groupby(['env', 'qs', 'ds']).groups) == expected_keys, 'Expected exactly 48 cells')
    write_csv(pred, out / 'data/test_predictions.csv')
    roundtrip = read_roundtrip(out / 'data/test_predictions.csv')
    require(np.array_equal(roundtrip[MODELS].to_numpy(), pred[MODELS].to_numpy()), 'Probability CSV round-trip changed ties')
    return pred, read_roundtrip(reference / 'table5.csv'), read_roundtrip(reference / 'table6.csv'), sources, mode


def reliability_bins(y, p):
    edges = np.linspace(0.0, 1.0, 11)
    # Same digitize convention as table 5: interior boundary belongs to the right bin.
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, 9)
    rows = []
    for b in range(10):
        mask = idx == b
        n = int(mask.sum())
        mean_p = float(p[mask].mean()) if n else np.nan
        accuracy = float(y[mask].mean()) if n else np.nan
        rows.append(dict(bin_index=b, lower_bound=float(edges[b]), upper_bound=float(edges[b+1]),
                         upper_inclusive=b == 9, n_total=len(y), n_bin=n,
                         n_correct=int(y[mask].sum()), n_incorrect=int(n-y[mask].sum()),
                         mean_probability=mean_p, empirical_accuracy=accuracy,
                         ece10_contribution=n/len(y)*abs(mean_p-accuracy) if n else 0.0))
    return rows


def risk_curve(y, p):
    order = np.argsort(-p, kind='stable')
    values, truth = p[order], y[order]
    group_ends = np.r_[np.flatnonzero(values[:-1] != values[1:]), len(y)-1]
    accepted = group_ends + 1
    correct = np.cumsum(truth, dtype=np.int64)[group_ends]
    errors = accepted - correct
    curve = pd.DataFrame(dict(threshold=values[group_ends], n_total=len(y),
                              n_accepted=accepted, n_correct=correct, n_incorrect=errors,
                              n_newly_accepted=np.diff(np.r_[0, accepted]),
                              coverage=accepted/len(y), risk=errors/accepted,
                              precision=correct/accepted, threshold_kind='observed_probability'))
    # Independent count-by-score aggregation verifies every tied group, not just endpoints.
    unique, inverse, counts = np.unique(p, return_inverse=True, return_counts=True)
    positive_counts = np.bincount(inverse, weights=y, minlength=len(unique)).astype(np.int64)
    require(np.array_equal(curve.threshold, unique[::-1]), 'Unique thresholds mismatch')
    require(np.array_equal(accepted, np.cumsum(counts[::-1])), 'Tied acceptance counts mismatch')
    require(np.array_equal(correct, np.cumsum(positive_counts[::-1])), 'Tied correctness counts mismatch')
    require(int(curve.iloc[-1].n_accepted) == len(y), 'Full coverage missing')
    require(abs(curve.iloc[-1].risk - (1-y.mean())) < TOL, 'Full-coverage risk mismatch')
    # Extra, explicitly labelled empty boundary; missing risk is never drawn as zero.
    empty = pd.DataFrame([dict(threshold=1.0, n_total=len(y), n_accepted=0, n_correct=0,
                               n_incorrect=0, n_newly_accepted=0, coverage=0.0,
                               risk=np.nan, precision=np.nan, threshold_kind='empty_acceptance_boundary')])
    return pd.concat([empty, curve], ignore_index=True)


def compute_and_validate(pred, table5, table6, out):
    require(len(table5) == 96 and len(table6) == 144, 'Reference table row count changed')
    t5 = table5.set_index(['env', 'qs', 'ds', 'model'], verify_integrity=True)
    accept_ref = table6[table6.decision == 'accept'].set_index(
        ['environment', 'query_sensor', 'database_sensor'], verify_integrity=True)
    require(len(accept_ref) == 48, 'Missing table 6 acceptance cell')
    require((accept_ref.tau_accept == TAU_ACCEPT).all(), 'Frozen acceptance threshold differs')
    bins, curves, points, checks, retention = [], [], [], [], []
    for env in ENVIRONMENTS:
        for qs in SENSORS:
            for ds in SENSORS:
                frame = pred[(pred.env == env) & (pred.qs == qs) & (pred.ds == ds)]
                y = frame.y_correct.to_numpy(dtype=int)
                base = dict(environment=env, query_sensor=qs, database_sensor=ds)
                retention.append({**base, 'n_total': len(y),
                                  'n_no_database_positive': int((~frame.has_gt_in_db.astype(bool)).sum()),
                                  'n_correct': int(y.sum())})
                for model in MODELS:
                    p = frame[model].to_numpy(dtype=float)
                    meta = {**base, 'model': model}
                    local_bins = reliability_bins(y, p)
                    reference = t5.loc[(env, qs, ds, model)]
                    require(int(reference['n']) == len(y), 'Table 5 proposal count mismatch')
                    values = dict(ECE10=sum(b['ece10_contribution'] for b in local_bins),
                                  AUROC=float(roc_auc_score(y, p)), Brier=float(np.mean((p-y)**2)))
                    for metric, actual in values.items():
                        error = abs(actual-float(reference[metric]))
                        checks.append({**meta, 'check': 'table5_'+metric, 'expected': float(reference[metric]),
                                       'observed': actual, 'absolute_error': error, 'pass': error < TOL})
                        require(error < TOL, f'Table 5 mismatch: {env}/{qs}/{ds}/{model}/{metric}')
                    bins.extend([{**meta, **b} for b in local_bins])
                    curve = risk_curve(y, p)
                    for key, value in reversed(list(meta.items())):
                        curve.insert(0, key, value)
                    curves.append(curve)
                    if model == EXACT26:
                        selected = p >= TAU_ACCEPT
                        n = int(selected.sum())
                        c = int(y[selected].sum())
                        point = {**meta, 'threshold': TAU_ACCEPT, 'n_total': len(y), 'n_accepted': n,
                                 'n_correct': c, 'n_incorrect': n-c, 'coverage': n/len(y),
                                 'precision': c/n if n else np.nan, 'risk': (n-c)/n if n else np.nan}
                        ref = accept_ref.loc[(env, qs, ds)]
                        for field, column in [('n_total', 'n_total'), ('n_accepted', 'n_proposals'),
                                              ('n_correct', 'n_correct'), ('coverage', 'coverage'),
                                              ('precision', 'precision')]:
                            actual, expected = point[field], float(ref[column])
                            error = abs(actual-expected) if not (np.isnan(actual) and np.isnan(expected)) else 0.0
                            checks.append({**meta, 'check': 'table6_'+field, 'expected': expected,
                                           'observed': actual, 'absolute_error': error, 'pass': error < TOL})
                            require(error < TOL, f'Table 6 mismatch: {env}/{qs}/{ds}/{field}')
                        last = curve[curve.threshold >= TAU_ACCEPT].iloc[-1]
                        require(int(last.n_accepted) == n and int(last.n_correct) == c, 'Frozen point not on threshold curve')
                        if n:
                            require(abs(point['risk']-(1-float(ref.precision))) < TOL, 'Frozen point risk mismatch')
                        points.append(point)
    bins, curves, points = pd.DataFrame(bins), pd.concat(curves, ignore_index=True), pd.DataFrame(points)
    require(len(bins) == 960 and len(points) == 48, 'Output group count mismatch')
    require(bins.loc[bins.n_bin == 0, ['mean_probability', 'empirical_accuracy']].isna().all().all(), 'Empty bins must be missing')
    require(curves.loc[curves.n_accepted == 0, 'risk'].isna().all(), 'Empty risk must be missing')
    for name, data in [('reliability_bins.csv', bins), ('risk_coverage.csv', curves),
                       ('frozen_accept_points.csv', points), ('proposal_retention.csv', pd.DataFrame(retention)),
                       ('table_parity.csv', pd.DataFrame(checks))]:
        write_csv(data, out / 'data' / name)
    # Plot the actual delivered CSVs, not another in-memory implementation.
    bins = read_roundtrip(out / 'data/reliability_bins.csv')
    reloaded = read_roundtrip(out / 'data/risk_coverage.csv')
    require(np.array_equal(reloaded.threshold, curves.threshold), 'Threshold CSV changed unique-score boundaries')
    points = read_roundtrip(out / 'data/frozen_accept_points.csv')
    return bins, reloaded, points, pd.DataFrame(checks), pd.DataFrame(retention)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frozen-root', type=Path)
    parser.add_argument('--tables-root', type=Path)
    parser.add_argument('--replay', type=Path, help='Existing delivered bundle with frozen per-query probabilities')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--dpi', type=int, default=600)
    args = parser.parse_args()
    require(args.dpi >= 300, 'Use at least 300 dpi for the diagnostic PNGs')
    out = args.output.resolve()
    for sub in ['data', 'reference', 'figures']:
        (out / sub).mkdir(parents=True, exist_ok=True)
    pred, table5, table6, sources, mode = load_inputs(args, out)
    bins, curves, points, checks, retention = compute_and_validate(pred, table5, table6, out)
    print(f'PASS: {len(pred)} proposals; 96 cell/model metric comparisons; 48 frozen points.', flush=True)
    print(f'Exported {len(bins)} bins and {len(curves)} risk rows (including 96 empty boundaries).', flush=True)
    figure_checks = draw_figures(bins, curves, points, out, args.dpi)
    qa = dict(status='pass', frontend='Native100-W4-A', probability_source=mode, fitted_any_model=False,
              threshold_reselected=False, models=MODELS, tau_accept=TAU_ACCEPT,
              environment_order=ENVIRONMENTS, query_sensor_order=SENSORS, database_sensor_order=SENSORS,
              n_test=len(pred), n_cells=48, n_no_database_positive=int((~pred.has_gt_in_db.astype(bool)).sum()),
              n_reliability_rows=len(bins), n_empty_bins=int((bins.n_bin == 0).sum()),
              n_risk_rows=len(curves), n_observed_threshold_rows=int((curves.n_accepted > 0).sum()),
              n_empty_boundary_rows=int((curves.n_accepted == 0).sum()), n_frozen_points=len(points),
              table5_cell_model_checks=96, table6_cell_checks=48, tolerance=TOL,
              max_table5_error=float(checks[checks['check'].str.startswith('table5_')].absolute_error.max()),
              max_table6_error=float(checks[checks['check'].str.startswith('table6_')].absolute_error.max()),
              independent_tied_group_count_check='passed at every observed threshold in all 96 curves',
              empty_bin_means='missing; not plotted', empty_acceptance_risk='missing; not plotted',
              smoothing=False, monotonic_risk_enforcement=False, matplotlib_path_simplification=False,
              input_sha256=sources, figures=figure_checks,
              versions=dict(python=sys.version.split()[0], numpy=np.__version__, pandas=pd.__version__,
                            scipy=scipy.__version__, scikit_learn=sklearn.__version__, matplotlib=matplotlib.__version__))
    qa['output_sha256'] = {str(p.relative_to(out)): sha256(p)
                           for sub in ['data', 'reference', 'figures'] for p in sorted((out / sub).glob('*')) if p.is_file()}
    (out / 'QA.json').write_text(json.dumps(qa, indent=2) + '\n')
    print(json.dumps({k: qa[k] for k in ['status', 'n_no_database_positive', 'max_table5_error', 'max_table6_error']}, indent=2))


# Drawing is kept below the data pipeline so the statistical contract is explicit.
def draw_figures(bins, curves, points, out, dpi):
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'],
        'font.size': 7, 'axes.labelsize': 7, 'xtick.labelsize': 6, 'ytick.labelsize': 6,
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .65,
        'xtick.major.width': .6, 'ytick.major.width': .6,
        'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
        'legend.frameon': False, 'pdf.fonttype': 42, 'ps.fonttype': 42,
        'svg.fonttype': 'none', 'path.simplify': False, 'agg.path.chunksize': 0,
        'savefig.facecolor': 'white', 'figure.facecolor': 'white',
    })
    previews = out / 'qa_previews'
    previews.mkdir(exist_ok=True)
    records = []
    for env in ENVIRONMENTS:
        for family in ['reliability', 'risk_coverage']:
            is_rel = family == 'reliability'
            letter = 'a' if is_rel else 'b'
            fig, axes = plt.subplots(4, 4, figsize=(183/25.4, 210/25.4), sharex=True, sharey=True)
            fig.subplots_adjust(left=.162, right=.978, bottom=.118, top=.875, wspace=.19, hspace=.25)
            title = f'Figure 2({letter})  |  ' + ('Confidence reliability' if is_rel else 'Risk–coverage') + f'  |  {env}'
            fig.suptitle(title, x=.55, y=.981, fontsize=10, fontweight='semibold')
            handles = [Line2D([], [], color=STYLES[m]['color'], linestyle=STYLES[m]['linestyle'],
                              marker=STYLES[m]['marker'] if is_rel else None,
                              markerfacecolor='white' if m == PLATT else STYLES[m]['color'],
                              markersize=3.5, linewidth=1, label=STYLES[m]['label']) for m in MODELS]
            if is_rel:
                handles.append(Line2D([], [], color='#939393', linestyle=':', linewidth=.8, label='Ideal: y = x'))
            else:
                handles.append(Line2D([], [], color=FROZEN_COLOR, marker='D', linestyle='None',
                                      markersize=4.5, markeredgecolor='white', markeredgewidth=.4,
                                      label=r'Exact-26 frozen $\tau_A$'))
            fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.555, .949), ncol=3,
                       fontsize=7, handlelength=2.1, columnspacing=1.6)
            fig.text(.575, .907, 'Database sensor', ha='center', fontsize=7.5, color='#404040')
            fig.text(.57, .061, 'Mean predicted probability' if is_rel else 'Accepted coverage', ha='center', fontsize=8)
            fig.text(.027, .497, 'Observed correct-match fraction' if is_rel else 'Accepted error fraction (risk)',
                     ha='center', va='center', rotation=90, fontsize=8)
            foot = ('10 equal-width bins; empty bins omitted.  n: all proposals in this directed pair.' if is_rel else
                    r'All unique thresholds; tied scores enter together.  Frozen $\tau_A$ = 0.7929742372099579.')
            fig.text(.57, .026, foot, ha='center', fontsize=6.3, color='#505050')
            artists = []
            for row, qs in enumerate(SENSORS):
                for col, ds in enumerate(SENSORS):
                    ax = axes[row, col]
                    ax.set_box_aspect(1)
                    ax.set_xlim(-.015, 1.015)
                    ax.set_ylim(-.015, 1.015)
                    ax.set_xticks([0, .5, 1], ['0', '0.5', '1'])
                    ax.set_yticks([0, .5, 1], ['0', '0.5', '1'])
                    ax.grid(axis='both', color='#E9E9E9', linewidth=.4, zorder=0)
                    if row == 0:
                        ax.set_title(ds, fontsize=7.6, pad=7)
                    group = bins if is_rel else curves
                    cell = group[(group.environment == env) & (group.query_sensor == qs) & (group.database_sensor == ds)]
                    n = int(cell.n_total.iloc[0])
                    ax.text(.035, .96, f'n = {n:,}', transform=ax.transAxes, ha='left', va='top',
                            fontsize=5.8, color='#404040', zorder=10,
                            bbox=dict(facecolor='white', edgecolor='none', alpha=.86, pad=.6))
                    if is_rel:
                        ax.plot([0, 1], [0, 1], color='#939393', linestyle=':', linewidth=.65, zorder=1)
                    for model in MODELS:
                        data = cell[cell.model == model]
                        style = STYLES[model]
                        if is_rel:
                            data = data.sort_values('bin_index')
                            # Keep NaN bin entries to break lines across empty bins.
                            artist, = ax.plot(data.mean_probability, data.empirical_accuracy,
                                              color=style['color'], linestyle=style['linestyle'],
                                              marker=style['marker'], markersize=2.7, linewidth=.9,
                                              markerfacecolor='white' if model == PLATT else style['color'],
                                              markeredgewidth=.6, zorder=3 if model == EXACT26 else 2)
                            require(np.count_nonzero(np.isfinite(artist.get_xdata())) == int((data.n_bin > 0).sum()),
                                    'Reliability plot dropped a populated bin or drew an empty bin')
                        else:
                            data = data[data.n_accepted > 0]
                            artist, = ax.plot(data.coverage, data.risk, color=style['color'],
                                              linestyle=style['linestyle'], linewidth=.85,
                                              zorder=3 if model == EXACT26 else 2)
                            require(len(artist.get_xdata()) == len(data), 'Risk plot dropped an observed threshold')
                        artists.append(artist)
                    if not is_rel:
                        point = points[(points.environment == env) & (points.query_sensor == qs) & (points.database_sensor == ds)].iloc[0]
                        if point.n_accepted:
                            ax.scatter([point.coverage], [point.risk], s=20, marker='D', color=FROZEN_COLOR,
                                       edgecolors='white', linewidths=.5, zorder=6)
                        else:
                            ax.text(.05, .13, r'$\tau_A$: no acceptance', fontsize=5.6, transform=ax.transAxes)
            fig.canvas.draw()
            for row, qs in enumerate(SENSORS):
                position = axes[row, 0].get_position()
                fig.text(.094, position.y0 + position.height/2, qs, rotation=90,
                         ha='center', va='center', fontsize=7.6, fontweight='medium')
            fig.text(.094, .901, 'Query', ha='center', fontsize=7.1, color='#404040')
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            # Check nonempty visible labels against the page, at the actual figure geometry.
            texts = [obj for obj in fig.findobj(matplotlib.text.Text) if obj.get_visible() and obj.get_text()]
            for text_artist in texts:
                box = text_artist.get_window_extent(renderer)
                require(box.x0 >= -1 and box.y0 >= -1 and box.x1 <= fig.bbox.width+1 and box.y1 <= fig.bbox.height+1,
                        'Text outside figure bounds: ' + text_artist.get_text())
            stem = f'fig2{letter}_{family}_{env.lower()}'
            pdf, png = out / 'figures' / (stem+'.pdf'), out / 'figures' / (stem+'.png')
            fig.savefig(pdf, metadata={'Title': title, 'Creator': 'Frozen Native100 Figure 2 script',
                                      'CreationDate': None, 'ModDate': None})
            fig.savefig(png, dpi=dpi)
            fig.savefig(previews / (stem+'.png'), dpi=160)
            from PIL import Image
            with Image.open(png) as im:
                pixels, stored_dpi = list(im.size), list(im.info.get('dpi', ()))
            font_check = 'unavailable'
            if shutil.which('pdffonts'):
                info = subprocess.check_output(['pdffonts', str(pdf)], text=True)
                font_rows = [line for line in info.splitlines()[2:] if line.strip()]
                require(font_rows and all('yes' in line for line in font_rows) and 'Type 3' not in info,
                        'PDF font embedding/type check failed')
                font_check = 'embedded TrueType; no Type 3 fonts'
            page_info = ''
            if shutil.which('pdfinfo'):
                info = subprocess.check_output(['pdfinfo', str(pdf)], text=True)
                page_info = next((line.strip() for line in info.splitlines() if line.startswith('Page size:')), '')
                require(any(line.startswith('Pages:') and line.split(':')[1].strip() == '1' for line in info.splitlines()),
                        'Expected a single-page PDF')
            if shutil.which('pdftotext'):
                extracted = subprocess.check_output(['pdftotext', str(pdf), '-'], text=True)
                require(env in extracted and all(sensor in extracted for sensor in SENSORS), 'PDF text extraction failed')
            records.append(dict(environment=env, family=family, pdf=pdf.name, png=png.name,
                                n_subplots=len(fig.axes), n_model_lines=len(artists), size_mm=[183, 210],
                                png_pixels=pixels, png_dpi=stored_dpi, pdf_fonts=font_check,
                                pdf_page_info=page_info, all_visible_text_within_page=True))
            plt.close(fig)
            print(f'Exported {stem}: {pixels[0]} x {pixels[1]} PNG; vector PDF.', flush=True)
    return records


if __name__ == '__main__':
    main()
