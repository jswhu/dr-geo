"""Latest PR-AUC and R@1% gains, each with its own strongest comparator."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors, font_manager

from plot_fonts import figure_font
from plot_paths import plot_paths

FONT_FAMILY = figure_font()
paths = plot_paths(__doc__)
OUT = paths.output

from audit_panel_alignment import require_matplotlib_panel_alignment

plt.rcParams.update({'font.family': FONT_FAMILY, 'font.size': 8,
                     'axes.linewidth': .55, 'pdf.fonttype': 42, 'ps.fonttype': 42,
                     'svg.fonttype': 'none', 'axes.unicode_minus': True,
                     'savefig.facecolor': 'white'})
ENVS = ['KAIST', 'DCC', 'Riverside', 'Roundabout', 'Town', 'Bridge']
SENSORS = ['Aeva', 'Avia', 'Velodyne', 'Ouster']
ABBR = dict(Aeva='Ae', Avia='Av', Velodyne='V', Ouster='O')
METHOD_CODE = {'InLiER': 'I', 'HeLiOS': 'H', 'RING++': 'R', 'BTC': 'B'}
PAIRS = [(s,s) for s in SENSORS] + [(q,d) for q in SENSORS for d in SENSORS if q != d]
GROUPS = [(0,4,0.), (4,7,4.4), (7,10,7.58), (10,13,10.76), (13,16,13.94)]
CMAP = colors.LinearSegmentedColormap.from_list('muted_orange_neutral_blue',
        ['#AD6D55', '#DEBDAF', '#F7F8F6', '#B6D0DA', '#346C85'], N=1025)
WIDTH_MM, HEIGHT_MM = 183., 103.
INK = '#20272B'
METRICS = {
    'pr_auc': 'DR-Geo − best baseline: ΔPR-AUC × 100',
    'r1pct': 'DR-Geo − best baseline: ΔR@1% (percentage points)',
}


def luminance(value):
    rgb = np.asarray(colors.to_rgb(value))
    lin = np.where(rgb <= .04045, rgb/12.92, ((rgb+.055)/1.055)**2.4)
    return float(lin @ np.array([.2126,.7152,.0722]))


def contrast(a,b):
    x,y=sorted([luminance(a),luminance(b)])
    return (y+.05)/(x+.05)


def gain_label(v):
    if 0 < v < .05:
        return '<0.1'
    if -.05 < v < 0:
        return '>−0.1'
    return f'{v:+.1f}'.replace('-', '−') if v else '0.0'


def verify_data(metric):
    keys=['environment','query_sensor','database_sensor']
    p=paths.input/f'data/{metric}_gain_latest_96.csv'
    g=pd.read_csv(p,float_precision='round_trip').set_index(keys)
    raw=pd.read_csv(paths.input/f'data/{metric}_input_latest_768.csv',float_precision='round_trip')
    w=raw.pivot(index=keys,columns='method',values='metric_value').reindex(g.index)
    assert w.shape==(96,8) and w.notna().all().all() and len(g)==96
    competing=w.drop(columns='DR-Geo')
    np.testing.assert_allclose(g.gain_scaled,100*(w['DR-Geo']-competing.max(axis=1)),rtol=0,atol=1e-12)
    winners=competing.apply(lambda r:'; '.join(r.index[np.isclose(r,r.max(),rtol=0,atol=1e-12)]),axis=1)
    np.testing.assert_array_equal(g.best_baseline_methods,winners)
    assert set(winners).issubset(METHOD_CODE), 'New or tied winners require explicit display handling.'
    values=np.array([[g.loc[(e,q,d),'gain_scaled'] for q,d in PAIRS] for e in ENVS])
    methods=np.array([[g.loc[(e,q,d),'best_baseline_methods'] for q,d in PAIRS] for e in ENVS])
    assert values.shape==(6,16) and np.isfinite(values).all()
    return values,methods,hashlib.sha256(p.read_bytes()).hexdigest()


def draw(metric):
    values,methods,source_sha=verify_data(metric)
    limit=80.
    assert np.max(np.abs(values)) <= limit, 'Do not clip values to the shared colour scale.'
    norm=colors.Normalize(vmin=-limit,vmax=limit)
    # 183 × 103 mm in inches, written explicitly for source preflight.
    fig=plt.figure(figsize=(7.204724409448819,4.055118110236221),dpi=300)
    ax=fig.add_axes([25/WIDTH_MM,34/HEIGHT_MM,151/WIDTH_MM,54/HEIGHT_MM])
    ax.set_xlim(0,16.94)
    ax.set_ylim(6,0)
    ax.set_yticks(np.arange(6)+.5,ENVS,fontsize=8.5)
    ax.tick_params(axis='both',length=0,pad=4)
    for spine in ax.spines.values():
        spine.set_visible(False)
    xpos=[]
    annotations=[]
    contrast_values=[]
    for start,stop,left in GROUPS:
        n=stop-start
        mesh=ax.pcolormesh(np.arange(n+1)+left,np.arange(7),values[:,start:stop],
                          cmap=CMAP,norm=norm,edgecolors='white',linewidth=.6,shading='flat')
        # A subtle outline separates the group from its surrounding white space.
        ax.plot([left,left+n,left+n,left,left],[0,0,6,6,0],color='#53616A',linewidth=.45,clip_on=False)
        xpos.extend(np.arange(n)+left+.5)
        for row in range(6):
            for local,col in enumerate(range(start,stop)):
                value=values[row,col]
                bg=CMAP(norm(value))[:3]
                candidates=['#000000','#FFFFFF']
                number_colour=max(candidates,key=lambda c:contrast(c,bg))
                if value < 0 and contrast('#893C25',bg)>=4.5:
                    number_colour='#893C25'
                method_colour='#566269' if contrast('#566269',bg)>=4.5 else max(candidates,key=lambda c:contrast(c,bg))
                contrast_values += [contrast(number_colour,bg),contrast(method_colour,bg)]
                x=left+local+.5
                num=ax.text(x,row+.34,gain_label(value),fontsize=8.2,color=number_colour,
                            ha='center',va='center')
                code=ax.text(x,row+.77,METHOD_CODE[methods[row,col]],fontsize=7,color=method_colour,
                             ha='center',va='center')
                annotations.append((num,code,left+local,row))
    ax.set_xticks(xpos,[f'{ABBR[q]}→{ABBR[d]}' for q,d in PAIRS],fontsize=7)

    def at_x(x):
        return (25+151*x/16.94)/WIDTH_MM

    fig.text(at_x(2),98/HEIGHT_MM,'Same sensor',ha='center',va='center',fontsize=9,fontweight='bold',color=INK)
    fig.text(at_x((4.4+16.94)/2),98/HEIGHT_MM,'Cross sensor',ha='center',va='center',fontsize=9,fontweight='bold',color=INK)
    fig.text(at_x(2),92/HEIGHT_MM,'4 pairings',ha='center',va='center',fontsize=7.5,color='#505B63')
    for sensor,(_,_,left) in zip(SENSORS,GROUPS[1:]):
        fig.text(at_x(left+1.5),92/HEIGHT_MM,f'{sensor} query',ha='center',va='center',fontsize=8,color=INK)
    fig.text(at_x(16.94/2),25.8/HEIGHT_MM,'Query → database',ha='center',va='center',fontsize=7.5,color=INK)
    cbax=fig.add_axes([58/WIDTH_MM,13.2/HEIGHT_MM,87/WIDTH_MM,2.8/HEIGHT_MM])
    cbar=fig.colorbar(mesh,cax=cbax,orientation='horizontal',ticks=np.arange(-limit,limit+1,20))
    cbar.outline.set_linewidth(.45)
    cbar.outline.set_edgecolor('#64717A')
    cbar.ax.tick_params(labelsize=7,length=2,width=.5,pad=2)
    cbar.ax.set_title(METRICS[metric],fontsize=7.5,pad=5)
    fig.text(.5,3.5/HEIGHT_MM,'Best baseline:  I, InLiER    H, HeLiOS    R, RING++    B, BTC',
             ha='center',va='center',fontsize=7.5,color=INK)

    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    for num,code,x,y in annotations:
        b0=num.get_window_extent(renderer);b1=code.get_window_extent(renderer)
        assert not b0.overlaps(b1), 'Gain and baseline code overlap.'
        corners=ax.transData.transform([[x,y],[x+1,y+1]])
        for box in [b0,b1]:
            assert box.x0>corners[:,0].min() and box.x1<corners[:,0].max()
            assert box.y0>corners[:,1].min() and box.y1<corners[:,1].max()
    assert min(contrast_values)>=4.5
    stem=metric+'_gain_latest'
    require_matplotlib_panel_alignment(fig,json_out=OUT/f'qa/{stem}.alignment.json',
        overlay_svg=OUT/f'qa/{stem}.alignment.svg',exclude_axes=[cbax],
        tolerance_pt=1.5,gutter_tolerance_pt=1.5,strict=True)
    fig.savefig(OUT/f'figures/{stem}.pdf')
    fig.savefig(OUT/f'figures/{stem}.svg')
    fig.savefig(OUT/f'figures/{stem}.png',dpi=600)
    fig.savefig(OUT/f'figures/{stem}.tiff',dpi=600,pil_kwargs={'compression':'tiff_lzw'})
    fig.savefig(OUT/f'figures/{stem}_preview.png',dpi=300)
    report=dict(status='pass',metric=metric,configuration='latest relative2d / core8 full',source_sha256=source_sha,number_of_cells=values.size,excluded_cells=0,
                best_baseline_counts={k:int((methods==k).sum()) for k in METHOD_CODE},
                annotated_gain_and_baseline='all 96 cells',cell_text_bounds='pass',within_cell_text_overlap=False,
                minimum_cell_text_contrast_ratio=min(contrast_values),font=FONT_FAMILY,minimum_font_pt=7,
                width_mm=WIDTH_MM,height_mm=HEIGHT_MM,scale='linear and zero-centred',colour_limits=[-limit,limit])
    (OUT/f'qa/{stem}.render.json').write_text(json.dumps(report,indent=2)+'\n')
    plt.close(fig)
    print(metric,json.dumps(report))


if __name__=='__main__':
    for metric in ['pr_auc','r1pct']:
        draw(metric)
