"""Render six PR grids with larger text from unchanged frozen coordinates.

Quantitative-grid contract: compare the same eight methods for every directed
sensor pair in each scene; all 16 pairs are retained as comparison strata.
This revision changes typography and spacing only, with no filtering,
interpolation, metric recomputation, or new scientific claim. Export at the
original 183 x 178 mm size with editable PDF/SVG text and 600-dpi PNGs.
"""
from pathlib import Path
import argparse
from types import SimpleNamespace
import hashlib
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from audit_panel_alignment import require_matplotlib_panel_alignment

SENSORS = ('Ouster', 'Velodyne', 'Avia', 'Aeva')

SCENES = (('KAIST', '05', '04'), ('DCC', '06', '04'), ('Riverside', '06', '05'),
          ('Roundabout', '03', '01'), ('Town', '03', '01'), ('Bridge', '03', '02'))

METHODS = ('DR-Geo', 'InLiER', 'HeLiOS', 'BTC', 'RING++', 'SC', 'M2DP', 'SOLiD')

STYLE = {
    'DR-Geo': ('#C9252D', '*', '-', 1.6),
    'InLiER': ('#168A8B', 'P', '-', 1.15),
    'HeLiOS': ('#BD6C96', 'v', '--', 1.1),
    'BTC': ('#E39A32', 'D', '-', 1.0),
    'RING++': ('#7B3FA0', 's', '-', 1.1),
    'SC': ('#1F77B4', '^', '-', 1.15),
    'M2DP': ('#4C9A2A', 'o', '--', 1.0),
    'SOLiD': ('#858585', 'x', ':', 1.1),
}

LABEL={m:m for m in METHODS}
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['DejaVu Sans'],
                     'font.size':9,'svg.fonttype':'none','pdf.fonttype':42,
                     'axes.linewidth':.7,'savefig.facecolor':'white','path.simplify':False})

def draw_scene(lookup, scene, mode):
    env, qseq, dseq = scene
    fig, axes = plt.subplots(4, 4, figsize=(183/25.4, 178/25.4), sharex=True, sharey=True)
    fig.subplots_adjust(left=.125, right=.985, top=.84, bottom=.105, wspace=.20, hspace=.15)
    for ri, q in enumerate(SENSORS):
        for ci, d in enumerate(SENSORS):
            ax = axes[ri, ci]
            for method in METHODS[::-1]:
                c = lookup[(env, q, d, method)]
                order = c[f'{mode}_order']
                recall = c['recall'] if mode == 'shared' else c['retrieval_recall']
                color, marker, ls, lw = STYLE[method]
                ax.plot(recall[order], c['precision'][order], color=color, ls=ls, lw=lw,
                        marker=marker, markersize=4.3 if method == 'DR-Geo' else 2.8,
                        markevery=.15, markerfacecolor='none', markeredgewidth=.7,
                        zorder=20 if method == 'DR-Geo' else 6)
            ax.set_xlim(-.02, 1.02)
            ax.set_ylim(-.025, 1.055)
            ax.set_xticks([0, .25, .5, .75, 1])
            ax.set_yticks([0, .25, .5, .75, 1])
            ax.tick_params(labelsize=8, length=2.2, pad=2, direction='in', top=True, right=True)
            for spine in ax.spines.values():
                spine.set_linewidth(1.4 if q == d else .7)
            if ri == 0:
                ax.set_title(d, fontsize=11, pad=6)
            if ci == 0:
                ax.set_ylabel(q, fontsize=11, labelpad=6)
    handles = []
    for method in METHODS:
        color, marker, ls, lw = STYLE[method]
        handles.append(Line2D([], [], color=color, marker=marker, ls=ls, lw=lw,
                              markersize=4, markerfacecolor='none', label=LABEL[method]))
    fig.legend(handles=handles, ncol=8, loc='upper center', bbox_to_anchor=(.555, .995),
               frameon=True, fancybox=False, edgecolor='black', framealpha=1,
               fontsize=10, columnspacing=.65, handlelength=1.5, handletextpad=.4, borderpad=.5)
    fig.text(.555, .915, f'{env}{qseq} → {dseq}   ·   database sensor →',
             ha='center', va='center', fontsize=11.5)
    fig.text(.020, .475, '← query sensor          Precision', ha='center', va='center',
             rotation=90, rotation_mode='anchor', fontsize=11.5)
    xlabel = 'Recall (shared final-Top1)' if mode == 'shared' else 'Recall (TP / valid queries)'
    fig.text(.555, .042, xlabel, ha='center', fontsize=11.5)
    footer = 'Native100 · overlap ≥ 0.2 & XY ≤ 10 m · 201 measured thresholds · SC: ring-key Top-10'
    fig.text(.555, .018, footer, ha='center', fontsize=7)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fw, fh = fig.bbox.width, fig.bbox.height
    clipped = []
    for t in fig.findobj(matplotlib.text.Text):
        if not t.get_visible() or not t.get_text():
            continue
        box = t.get_window_extent(renderer)
        if box.x0 < -1 or box.y0 < -1 or box.x1 > fw + 1 or box.y1 > fh + 1:
            clipped.append(t.get_text())
    assert not clipped, (env, mode, clipped)
    return fig

b=SimpleNamespace(SENSORS=SENSORS,SCENES=SCENES,METHODS=METHODS,STYLE=STYLE,LABEL=LABEL,draw_scene=draw_scene)

def text_qa(fig):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    clipped = []
    for t in fig.findobj(matplotlib.text.Text):
        if not t.get_visible() or not t.get_text():
            continue
        box = t.get_window_extent(renderer)
        if box.x0 < -1 or box.y0 < -1 or box.x1 > fig.bbox.width+1 or box.y1 > fig.bbox.height+1:
            clipped.append(t.get_text())
    assert not clipped, clipped

def scene_figures(lookup, output):
    output.mkdir(parents=True, exist_ok=True)
    directory = output / 'figures'
    directory.mkdir(exist_ok=True)
    with PdfPages(output / 'paper_pr_six_scenes.pdf') as pages:
        for scene in b.SCENES:
            fig = b.draw_scene(lookup, scene, 'retrieval')
            fig.texts[-1].remove()
            fig.texts[-1].set_text('Recall')
            require_matplotlib_panel_alignment(fig, json_out=output/'qa'/f'{scene[0]}.alignment.json', overlay_svg=output/'qa'/f'{scene[0]}.alignment.svg', tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=True)
            text_qa(fig)
            for ext in ('pdf', 'svg', 'png'):
                fig.savefig(directory / f'fig_pr_{scene[0].lower()}.{ext}', dpi=600)
            fig.savefig(directory / f'fig_pr_{scene[0].lower()}_preview.png', dpi=300)
            pages.savefig(fig)
            plt.close(fig)
            print('Paper figure:', scene[0], flush=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path,
                        help="Directory containing input_manifest.json and curve_data/")
    parser.add_argument("--output", type=Path, default=Path("output/pr_curves"),
                        help="Directory for figures and alignment reports")
    args = parser.parse_args()
    manifest=json.loads((args.input/'input_manifest.json').read_text())
    lookup={}
    for name,record in manifest['files'].items():
        path=args.input/name
        assert hashlib.sha256(path.read_bytes()).hexdigest()==record['sha256'],name
    for env,qs,ds in SCENES:
        for q in SENSORS:
            for d in SENSORS:
                path=args.input/'curve_data'/f'{env}_{q}_to_{d}.npz'
                with np.load(path,allow_pickle=False) as z:
                    assert tuple(z['methods'])==METHODS
                    for mi,m in enumerate(METHODS):
                        r=z[f'm{mi}_recall'].copy(); p=z[f'm{mi}_precision'].copy()
                        lookup[(env,q,d,m)]={'recall':r,'retrieval_recall':r,'precision':p,'retrieval_order':np.arange(len(r))}
    assert len(lookup)==768
    scene_figures(lookup, args.output)
    print('Rendered six updated scenes; legend label is SC.',flush=True)

if __name__=='__main__':main()
