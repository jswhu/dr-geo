"""Real-data revisions of Figures 4 and 5; all drawing uses matplotlib."""
from pathlib import Path
import json
from copy import copy
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from audit_panel_alignment import require_matplotlib_panel_alignment

from plot_paths import plot_paths
paths = plot_paths(__doc__)
ROOT = paths.output
DATA=paths.input/'data/method_figures';QA=ROOT/'qa'
W=190.;DPI=600
INK='#293743';MUTED='#71808D';TEAL='#258C85';GOLD='#C9A02B';EMPTY='#EDF1F4'
BLUE='#327FA7';PURPLE='#77539E';GREEN='#237F68';ORANGE='#C57C3F';BORDER='#A7B3BD'
SENSORS=['Ouster','Velodyne','Avia','Aeva']
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Liberation Sans','Arial','DejaVu Sans'],
    'font.size':8,'axes.labelsize':8,'xtick.labelsize':7.5,'ytick.labelsize':7.5,
    'pdf.fonttype':42,'svg.fonttype':'none','mathtext.fontset':'dejavusans',
    'text.color':INK,'axes.labelcolor':INK,'xtick.color':MUTED,'ytick.color':MUTED,
    'axes.linewidth':.55,'xtick.major.size':2,'ytick.major.size':2,
    'xtick.major.width':.5,'ytick.major.width':.5,'savefig.facecolor':'white'})

def canvas(h):
    f=plt.figure(figsize=(W/25.4,h/25.4),facecolor='white')
    def axat(x,y,w,hh):return f.add_axes([x/W,1-(y+hh)/h,w/W,hh/h])
    def text(x,y,s,**kw):return f.text(x/W,1-y/h,s,va='top',**kw)
    def hline(y):f.add_artist(Line2D([5/W,185/W],[1-y/h]*2,transform=f.transFigure,color='#DFE5EA',lw=.6))
    return f,axat,text,hline

def heatmap(ax,arr,kind,left=False,bottom=False):
    if kind=='support':cmap=ListedColormap([EMPTY,TEAL])
    elif kind=='joint':cmap=ListedColormap([EMPTY,GOLD])
    else:cmap=copy(plt.get_cmap('magma'));cmap.set_bad(EMPTY)
    im=ax.imshow(arr.T,origin='lower',aspect='auto',interpolation='nearest',
        extent=[0,360,.5,20.5],vmin=0,vmax=1,cmap=cmap,rasterized=True)
    ax.set_xticks([0,180,360] if bottom else [])
    ax.set_yticks([1,10,20] if left else [])
    if bottom:
        ax.get_xticklabels()[0].set_ha('left');ax.get_xticklabels()[-1].set_ha('right')
    for sp in ax.spines.values():sp.set_color(BORDER);sp.set_linewidth(.5)
    return im

def colorbar(f,ax,im):
    cb=f.colorbar(im,cax=ax,orientation='horizontal',ticks=[0,.5,1])
    cb.outline.set_edgecolor(BORDER);cb.outline.set_linewidth(.4)
    cb.ax.tick_params(labelsize=7.5,pad=1.5,length=1.5)
    return cb

def save(f,stem,axes,ids,rows=None,columns=None):
    f.canvas.draw()
    require_matplotlib_panel_alignment(f,axes=axes,panel_ids=ids,row_groups=rows,column_groups=columns,
        json_out=QA/(stem+'.alignment.json'),overlay_svg=QA/(stem+'.alignment.svg'),strict=True)
    rend=f.canvas.get_renderer();bad=[]
    for t in f.findobj(matplotlib.text.Text):
        if not t.get_visible() or not t.get_text():continue
        b=t.get_window_extent(rend)
        if b.width and b.height and (b.x0<-.5 or b.y0<-.5 or b.x1>f.bbox.x1+.5 or b.y1>f.bbox.y1+.5):bad.append(t.get_text())
    assert not bad,bad
    f.savefig(ROOT/(stem+'.pdf'),dpi=600)
    f.savefig(ROOT/(stem+'.svg'),dpi=600)
    f.savefig(ROOT/(stem+'.png'),dpi=600)
    f.savefig(ROOT/(stem+'.tiff'),dpi=600,pil_kwargs={'compression':'tiff_lzw'})
    f.savefig(ROOT/(stem+'_preview.png'),dpi=300)
    plt.close(f)

def figure4():
    m=json.loads((DATA/'Fig4_summary.json').read_text());d=np.load(DATA/'Fig4_matrices.npz')
    f,axat,text,hline=canvas(235)
    text(5,3,'Relative-support correction of the 2D height distance',fontsize=10,fontweight='bold')
    # Reference block retains the original cloud and both unshifted descriptor channels.
    frame=Rectangle((3/W,1-59/235),184/W,48/235,transform=f.transFigure,fc='none',ec='#D6DFE6',lw=.6,zorder=-1)
    f.add_artist(frame)
    text(118,12.5,'Fixed reference: Ouster · KAIST04',ha='center',fontsize=8.5)
    cloud=np.load(DATA/'Fig4_reference_cloud.npz');pts=cloud['points']
    ac=axat(8,18,31,31)
    ic=ac.scatter(pts[:,0],pts[:,1],c=cloud['height_m'],vmin=0,vmax=10,cmap='viridis',s=.18,lw=0,rasterized=True)
    ac.set(xlim=(-102,102),ylim=(-102,102),aspect='equal',xticks=[],yticks=[])
    ac.add_patch(plt.Circle((0,0),100,fill=False,ls=(0,(3,2)),lw=.45,ec=BORDER))
    ac.scatter([0],[0],marker='>',s=24,c=INK,edgecolors='white',linewidths=.5,zorder=4)
    for sp in ac.spines.values():sp.set_color(BORDER)
    text(23.5,51.5,f'Ouster\n{len(pts):,} points',ha='center',fontsize=7.5)
    ca=axat(43,21,1.2,23);cb=f.colorbar(ic,cax=ca,ticks=[0,5,10]);cb.ax.set_yticklabels(['≤0','5','≥10']);cb.outline.set_linewidth(.4)
    cb.ax.tick_params(labelsize=7.5,length=1.5,pad=1.5);text(44,16.5,r'$h$ (m)',ha='center',fontsize=8)
    ar=axat(65,27,52,17);im=heatmap(ar,np.where(d['reference_mask'],d['reference_value'],np.nan),'height',True,True)
    am=axat(129,27,52,17);heatmap(am,d['reference_mask'],'support',False,True)
    text(91,21,r'Height $\overline{U}_c$',ha='center',fontsize=8)
    text(155,21,r'Support $\overline{S}_c$',ha='center',fontsize=8)
    ar.set_ylabel('Radial bin',labelpad=11,fontsize=7.5)
    colorbar(f,axat(71,53,40,1.3),im)
    text(155,52,r'$|\overline{S}_c|=832/1200$',ha='center',fontsize=8)
    text(104,62,'KAIST05 queries · four fixed positive pairs',ha='center',fontsize=8.2,color=MUTED)
    axes=[];ids=[];groups=[[] for _ in range(4)]
    positions=[(75,14),(101,10),(123,14),(155,16)]
    rows=[('mask','support','Query\nsupport'),('aligned_reference_mask','support','Shifted\nreference'),
          ('joint','joint','Joint\nsupport'),('difference','height','Absolute\nheight error')]
    for col,(sensor,r) in enumerate(zip(SENSORS,m)):
        x=25+41*col;cx=x+18
        text(cx,68,sensor,ha='center',fontsize=8.5,fontweight='bold')
        for row,((key,kind,label),(y,hh)) in enumerate(zip(rows,positions)):
            grid=d[sensor+'_'+key]
            if key=='difference':grid=np.where(d[sensor+'_joint'],grid,np.nan)
            ax=axat(x,y,36,hh);im=heatmap(ax,grid,kind,col==0,row==3)
            axes.append(ax);pid=f'{row}_{col}';ids.append(pid);groups[row].append(pid)
            if col==0:text(2,y+hh/2-3,label,fontsize=7.8,linespacing=1.25)
        text(cx,91,r'$|\overline{S}_q|=$'+str(r['query_support'])+'/1200',ha='center',fontsize=8)
        text(cx,113,r'$s_H=$'+f'{r["s_H"]} ({r["yaw_deg"]}°)',ha='center',fontsize=8)
        text(cx,139,r'$n_s=$'+str(r['n_joint'])+r', $n_{\max}=$'+str(r['n_max']),ha='center',fontsize=8)
        text(cx,145,r'$\eta_s=$'+f'{r["eta"]:.4f}',ha='center',fontsize=8.5,color='#9B7920')
        text(cx,185,r'$\overline{d}_s=$'+f'{r["raw_distance"]:.4f}',ha='center',fontsize=8)
        text(cx,191,r'$b_q=$'+f'{r["background"]:.4f}',ha='center',fontsize=8,color=MUTED)
        text(cx,198,r'$d_H^{(2)}=$'+f'{r["corrected_distance"]:.4f}',ha='center',fontsize=9,color=PURPLE)
    text(104,177,'Azimuth θ (°)',ha='center',fontsize=8)
    hline(205)
    for x,c,label in [(6,TEAL,'Valid support'),(51,GOLD,'Joint support'),(96,EMPTY,'Outside support')]:
        f.add_artist(Rectangle((x/W,1-213/235),2.4/W,2.4/235,transform=f.transFigure,fc=c,ec=BORDER,lw=.4))
        text(x+4,210,label,fontsize=7.5)
    text(168,207,'Absolute difference',ha='center',fontsize=7.5)
    colorbar(f,axat(150,212,35,1.4),im)
    text(95,220,r'$\eta_s=n_s/n_{\max}\qquad d_H^{(2)}=\eta_s\overline{d}_s+(1-\eta_s)b_q$',ha='center',fontsize=9)
    text(95,229,'Background: full database, all non-empty shifts. Zero shared support: invalid.',ha='center',fontsize=7.7,color=MUTED)
    save(f,'Fig4_corrected',axes,ids,rows=groups,columns=[])

def style(ax):
    ax.spines[['top','right']].set_visible(False)
    for side in ['left','bottom']:ax.spines[side].set_color(BORDER)
    ax.grid(axis='y',lw=.45,color='#E6EAEE',zorder=0);ax.set_axisbelow(True)
    ax.set_xlim(-.8,59.8)

def figure5():
    m=json.loads((DATA/'Fig5_summary.json').read_text());d=np.load(DATA/'Fig5_curves.npz')
    cp=d['CP'];raw=d['raw'];ch=d['corrected'];order=(np.arange(60)+45)%60
    xpos=lambda s:(np.asarray(s)-45)%60
    x=np.arange(60);ref=float(xpos(m['pose_reference_yaw_deg']/6))
    gx={h['s']:h['g'] for h in m['hypotheses']}
    f,axat,text,hline=canvas(183)
    text(5,4,'a',fontsize=10,fontweight='bold');text(18,4,'Polar yaw hypotheses',fontsize=9.5,fontweight='bold')
    text(18,13,f'Initial: {m["sP"]*6}°  ·  g = {gx[m["sP"]]:.4f}',fontsize=8,color=BLUE)
    text(110,13,f'Selected: {m["selected_bin"]*6}°  ·  g = {m["g"]:.4f}',fontsize=8,color=GREEN)
    ax=axat(18,29,168,42);style(ax)
    ax.set_ylabel(r'$C_P(s)$',labelpad=4,fontsize=9)
    localx=xpos(m['s0']);ax.axvspan(localx-3.5,localx+3.5,fc='#EAF2F8',ec='none',zorder=0)
    ax.axvline(localx,color=BLUE,lw=.7,ls=(0,(1,2)))
    ax.axvline(ref,color=GREEN,lw=.9,ls=(0,(4,3)))
    ax.plot(x,cp[order],color='#828D96',lw=1.15,zorder=3)
    ax.plot(xpos(m['LP']),cp[m['LP']],ls='none',marker='o',ms=5.5,mfc='white',mec=ORANGE,mew=1.05,zorder=5)
    ax.plot(xpos(m['sP']),cp[m['sP']],ls='none',marker='x',ms=7,color=BLUE,mew=1.6,zorder=6)
    ax.plot(xpos(m['selected_bin']),cp[m['selected_bin']],ls='none',marker='*',ms=10,mfc=GREEN,mec='white',mew=.6,zorder=7)
    ax.set_ylim(.535,.835);ax.set_yticks([.55,.60,.65,.70,.75,.80]);ax.set_xticks([])
    sec=ax.secondary_xaxis('top');sec.set_xticks([0,15,30,45,59],labels=['270','0','90','180','264'])
    sec.tick_params(labelsize=7.5);sec.spines['top'].set_color(BORDER)
    text(186,20,'Yaw angle (°)',ha='right',fontsize=7.5,color=MUTED)
    text(5,80,'b',fontsize=10,fontweight='bold');text(18,80,'Relative-height distance: raw and corrected',fontsize=9.3,fontweight='bold')
    text(18,89,'RH rerank position 105 exceeds the top-30 budget: only its initial yaw is tested.',fontsize=7.8,color=MUTED)
    ah=axat(18,99,168,38);style(ah)
    ah.axvline(ref,color=GREEN,lw=.9,ls=(0,(4,3)))
    ah.axhline(m['background'],color='#9A7F60',lw=.8,ls=(0,(3,2)),zorder=1)
    ah.plot(x,raw[order],color='#A1A8AE',lw=.9,ls=(0,(3,2)),zorder=2)
    ah.plot(x,ch[order],color=PURPLE,lw=1.4,zorder=3)
    ah.plot(xpos(m['LH']),ch[m['LH']],ls='none',marker='o',ms=5.2,mfc='white',mec=ORANGE,mew=1.05,zorder=5)
    ah.plot(xpos(m['sH']),ch[m['sH']],ls='none',marker='x',ms=7,color=BLUE,mew=1.6,zorder=6)
    lo=min(raw.min(),ch.min());hi=max(raw.max(),ch.max(),m['background']);span=hi-lo
    ah.set_ylim(lo-.12*span,hi+.15*span)
    ah.set_ylabel(r'RH distance $C_H(s)$',labelpad=4,fontsize=8.5)
    ticks=[0,5,15,25,35,45,55,59];ah.set_xticks(ticks,[str(int(order[t])) for t in ticks])
    ah.set_xlabel('Circular shift s (axis wraps at 0)',labelpad=3,fontsize=8)
    hline(149)
    def seg(x,y,c,ls='-'):
        f.add_artist(Line2D([x/W,(x+7)/W],[1-y/183]*2,transform=f.transFigure,color=c,lw=1.1,ls=ls))
    for xx,c,ls,lab in [(9,'#A1A8AE',(0,(3,2)),'Raw mean difference'),(76,PURPLE,'-','Corrected distance'),(135,'#9A7F60',(0,(3,2)),'Background '+f'{m["background"]:.4f}')]:
        seg(xx,155,c,ls);text(xx+9,153.5,lab,fontsize=7.5)
    for xx,marker,c,lab in [(9,'o',ORANGE,'Top-5 distance positions'),(76,'x',BLUE,'Initial yaw'),(135,'*',GREEN,'Geometry-selected yaw')]:
        f.add_artist(Line2D([xx/W],[1-162/183],transform=f.transFigure,ls='none',marker=marker,ms=6,
                    mfc='white' if marker=='o' else c,mec=c,mew=1))
        text(xx+5,160.5,lab,fontsize=7.5)
    seg(9,169,GREEN,(0,(4,3)));text(18,167.5,'Pose reference: '+f'{m["pose_reference_yaw_deg"]:.2f}° (display only)',fontsize=7.5)
    text(112,167.5,'All 60 RH shifts have shared support.',fontsize=7.5,color=MUTED)
    text(9,177,'Blue shading: Polar local search.',fontsize=7.5,color=MUTED)
    text(185,177,'Fixed candidate · '+f'final rank {m["final_candidate_rank"]}',ha='right',fontsize=7.5,color=MUTED)
    save(f,'Fig5_corrected',[ax,ah],['a','b'],rows=[],columns=[['a','b']])

if __name__=='__main__':
    assert json.loads((paths.input/'qa/method_figures/data_verification.json').read_text())['status']=='PASS'
    figure4();figure5();print('Rendered corrected Figures 4 and 5.')
