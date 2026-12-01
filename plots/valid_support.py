"""Publication layouts for four-sensor values and pairwise joint support."""
from pathlib import Path
from copy import copy
from decimal import Decimal, ROUND_HALF_UP
import io
import json
import argparse

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
try:
    from matplotlib.colors import TwoSlopeNorm
except ImportError:
    from matplotlib.colors import DivergingNorm as TwoSlopeNorm
from matplotlib.patches import Rectangle
from matplotlib.transforms import Bbox
from matplotlib import patheffects
from PIL import Image
from audit_panel_alignment import require_matplotlib_panel_alignment

from plot_paths import plot_paths
args = plot_paths(__doc__, panels=True)
HERE = args.input
OUT = args.output
WIDTH=190.
DPI=600
SENSORS=('Ouster','Velodyne','Avia','Aeva')
TEAL,GOLD,EMPTY,BORDER='#238C83','#CCA027','#EDF0F3','#8C99A5'


def setup():
    plt.rcParams.update({'font.family':'Liberation Sans','font.size':8,
                        'pdf.fonttype':42,'svg.fonttype':'none',
                        'mathtext.fontset':'custom','mathtext.rm':'Liberation Sans',
                        'mathtext.it':'Liberation Sans:italic','mathtext.bf':'Liberation Sans:bold',
                        'mathtext.cal':'Liberation Sans','text.color':'#242424',
                        'axes.labelsize':7,'xtick.labelsize':7,'ytick.labelsize':7,
                        'axes.linewidth':.55,'xtick.major.width':.45,'ytick.major.width':.45,
                        'xtick.major.size':1.8,'ytick.major.size':1.8,
                        'xtick.major.pad':1.8,'ytick.major.pad':1.8,
                        'savefig.facecolor':'white'})


def canvas(height):
    fig=plt.figure(figsize=(WIDTH/25.4,height/25.4),facecolor='white')
    def axat(x,y,w,h):
        return fig.add_axes([x/WIDTH,1-(y+h)/height,w/WIDTH,h/height])
    def text(x,y,s,**kwargs):
        return fig.text(x/WIDTH,1-y/height,s,va='top',**kwargs)
    return fig,axat,text


def heatmap(ax,grid,kind,left=False,bottom=False):
    if kind=='polar': cmap=copy(plt.get_cmap('RdBu_r'));lo,hi=-5.,15.
    elif kind=='support': cmap=ListedColormap([EMPTY,TEAL]);lo,hi=0.,1.
    elif kind=='joint': cmap=ListedColormap([EMPTY,GOLD]);lo,hi=0.,1.
    else: cmap=copy(plt.get_cmap('magma'));lo,hi=0.,1.
    cmap.set_bad(EMPTY)
    scale={'norm':TwoSlopeNorm(vmin=-5.,vcenter=0.,vmax=15.)} if kind=='polar' else {'vmin':lo,'vmax':hi}
    im=ax.imshow(grid.T,origin='lower',aspect='auto',interpolation='nearest',
                 extent=[0.,360.,.5,20.5],cmap=cmap,rasterized=True,**scale)
    ax.set_xlim(0.,360.);ax.set_ylim(.5,20.5)
    ax.set_yticks([1,10,20] if left else [])
    ax.set_xticks([0,180,360] if bottom else [])
    if bottom:
        ax.get_xticklabels()[0].set_ha('left')
        ax.get_xticklabels()[-1].set_ha('right')
    for spine in ax.spines.values(): spine.set_color(BORDER);spine.set_linewidth(.55)
    return im


def mark_zero_sectors(ax,grid):
    zero=np.flatnonzero(np.linalg.norm(grid,axis=1)==0)
    if len(zero):
        ax.vlines((zero+.5)*6.,-.11,-.035,transform=ax.get_xaxis_transform(),
                  clip_on=False,colors='#4B4F56',linewidth=.65)
    return zero


def colorbar(fig,ax,im,ticks):
    cb=fig.colorbar(im,cax=ax,orientation='horizontal',ticks=ticks)
    cb.outline.set_linewidth(.35);cb.outline.set_edgecolor(BORDER)
    cb.ax.tick_params(labelsize=7,length=1.5,width=.4,pad=1.5)
    return cb


def box(ax):
    ax.set_xticks([]);ax.set_yticks([])
    for spine in ax.spines.values(): spine.set_color('#A8B2BB');spine.set_linewidth(.55)
    ax.set_zorder(-1)


def reference_cloud(ax, cloud):
    points, height = cloud['points'], cloud['height_m']
    im=ax.scatter(points[:,0], points[:,1], c=height, cmap='viridis',
                  vmin=0, vmax=10, s=.20, linewidths=0, rasterized=True)
    ax.set(xlim=(-102,102), ylim=(-102,102), aspect='equal', xticks=[], yticks=[])
    circle=plt.Circle((0,0),100,fill=False,edgecolor='#929EAA',linewidth=.45,
                      linestyle=(0,(3.0,2.4)),zorder=3)
    ax.add_patch(circle)
    ax.scatter([0],[0],marker='>',s=48,facecolor='#303A43',edgecolor='white',linewidth=.9,zorder=6)
    for spine in ax.spines.values():
        spine.set_edgecolor(BORDER);spine.set_linewidth(.65)
    bar,=ax.plot([-87,-37],[-85,-85],color='#303A43',lw=1.0,zorder=6)
    bar.set_path_effects([patheffects.withStroke(linewidth=2.4,foreground='white')])
    label=ax.text(-62,-77,'50 m',ha='center',va='bottom',fontsize=6.4,color='#303A43',zorder=6)
    label.set_path_effects([patheffects.withStroke(linewidth=1.8,foreground='white')])
    return im


def export_region(fig, region, stem):
    renderer=fig.canvas.get_renderer()
    box_px=region.get_window_extent(renderer)
    bounds=box_px.transformed(fig.dpi_scale_trans.inverted())
    state=[]
    for artist in list(fig.axes)+list(fig.texts):
        state.append((artist,artist.get_visible()))
        bb=artist.get_window_extent(renderer)
        artist.set_visible(artist.get_visible() and box_px.contains(bb.x0,bb.y0) and box_px.contains(bb.x1,bb.y1))
    for ext in ('png','pdf','svg'):
        fig.savefig(OUT/(stem+'.'+ext),dpi=DPI,bbox_inches=bounds.padded(.015))
    for artist,visible in state: artist.set_visible(visible)


def save(fig,stem,legend_axes,legend_frame,matrices):
    fig.canvas.draw();r=fig.canvas.get_renderer()
    selected=[a for a in fig.axes if (a.get_gid() or '').startswith(('grid_', 'reference_'))]
    nrows=3 if stem.startswith('Fig6') else 4
    rows=[[f'grid_{rr}_{cc}' for cc in range(4)] for rr in range(nrows)]
    columns=[[f'grid_{rr}_{cc}' for rr in range(nrows)] for cc in range(4)]
    if nrows==4: rows.append(['reference_value','reference_mask'])
    exemptions=[{'panels':[f'grid_{rr}_{cc}' for rr in range(nrows) for cc in range(4)],
                 'checks':['vertical-gutter'], 'reason':'Original rows reserve different heights for count and shift annotations.'}]
    require_matplotlib_panel_alignment(fig,axes=selected,row_groups=rows,column_groups=columns,
        exemptions=exemptions,json_out=OUT/'qa'/(stem+'.alignment.json'),
        overlay_svg=OUT/'qa'/(stem+'.alignment.svg'),strict=True)

    outside=[]
    for t in fig.findobj(matplotlib.text.Text):
        if not t.get_visible() or not t.get_text(): continue
        b=t.get_window_extent(r)
        if b.width and b.height and (b.x0<-.5 or b.y0<-.5 or b.x1>fig.bbox.x1+.5 or b.y1>fig.bbox.y1+.5):
            outside.append(t.get_text())
    assert not outside,outside
    legend_bounds=legend_frame.get_window_extent(r)
    for ax in legend_axes:
        for t in ax.findobj(matplotlib.text.Text):
            if not t.get_visible() or not t.get_text(): continue
            b=t.get_window_extent(r)
            assert legend_bounds.contains(b.x0,b.y0) and legend_bounds.contains(b.x1,b.y1),t.get_text()
    fig.savefig(OUT/(stem+'.pdf'),dpi=DPI)
    fig.savefig(OUT/(stem+'.svg'),dpi=DPI)
    fig.savefig(OUT/(stem+'.png'),dpi=DPI)
    b=io.BytesIO();fig.savefig(b,format='png',dpi=DPI);b.seek(0)
    with Image.open(b) as im:
        im.convert('RGB').save(str(OUT/(stem+'.tiff')),compression='tiff_lzw',dpi=(DPI,DPI))
    fig.savefig(OUT/(stem+'_preview.png'),dpi=300)
    for ax in fig.axes: ax.set_visible(ax in legend_axes)
    for t in fig.texts: t.set_visible(False)
    bbox=legend_bounds.transformed(fig.dpi_scale_trans.inverted()).padded(.025)
    for ext in ('png','pdf','svg'):
        fig.savefig(OUT/(stem+'_legend.'+ext),dpi=DPI,bbox_inches=bbox)
    plt.close(fig)
    for name,grid,kind,title in matrices:
        single=plt.figure(figsize=(70/25.4,35/25.4),facecolor='white')
        ax=single.add_axes([.13,.26,.80,.52])
        heatmap(ax,grid,kind,left=True,bottom=True)
        if kind=='polar':
            mark_zero_sectors(ax,grid)
            ax.tick_params(axis='x',pad=5.2)
        ax.set_title(title,fontsize=8,pad=5)
        ax.set_xlabel(r'Azimuth $\theta$ (°)',labelpad=2)
        ax.set_ylabel('Radial bin',labelpad=2)
        (OUT/'elements').mkdir(exist_ok=True)
        for ext in ('png','pdf','svg'):
            single.savefig(OUT/'elements'/(name+'.'+ext),dpi=DPI)
        plt.close(single)
    return {'text_outside_canvas':outside,'matrix_count':len(matrices),
            'legend_content_inside_frame':True,'width_mm':WIDTH,'dpi':DPI}


def panel_b(data,meta):
    fig,axat,text=canvas(120.)
    images={};matrices=[]
    text(104.,1.5,'KAIST05 query submaps',ha='center',fontsize=8)
    rows=[('polar','polar','Polar\nmax z'),
          ('value','height','Relative\nheight'),
          ('mask','support','Valid support\nmask')]
    ys=[20.,49.,73.]
    for c,(sensor,m) in enumerate(zip(SENSORS,meta['sensors'])):
        x=20.+42.*c
        text(x+20,8.,sensor,ha='center',fontsize=8.5)
        text(x+20,13.,f'Submap {m["query_native_index"]}',ha='center',fontsize=7.2)
        for row,(key,kind,label) in enumerate(rows):
            y=ys[row]
            grid=data[sensor+'_'+key]
            if key=='value': grid=np.where(data[sensor+'_mask'],grid,np.nan)
            ax=axat(x,y,40.,16.)
            ax.set_gid(f'grid_{row}_{c}')
            im=heatmap(ax,grid,kind,left=c==0,bottom=row in (0,2))
            images[kind]=im
            if key=='polar':
                z=mark_zero_sectors(ax,grid)
                ax.tick_params(axis='x',pad=5.2)
                text(x+20.,44.,f'Zero-norm sectors: {len(z)}/60',ha='center',fontsize=6.8)
            if c==0: text(1.,y+4.3,label,ha='left',fontsize=7.5,linespacing=1.25)
            title=sensor+' · '+{'polar':'Polar max z','value':r'Relative height $\overline{U}$','mask':r'Valid support mask $\overline{S}$'}[key]
            matrices.append((f'fig6_{sensor}_{key}',grid,kind,title))
        pct=(Decimal(m['query_support_bins'])*100/1200).quantize(Decimal('.1'),rounding=ROUND_HALF_UP)
        text(x+20.,94.,r'$|\overline{S}|=$ '+f'{m["query_support_bins"]}/1200 ({pct}%)',ha='center',fontsize=7.2)
    text(2.,100.,'Vertical: radial bin',fontsize=7.2)
    text(104.,100.,r'Azimuth $\theta$ (°)',ha='center',fontsize=7.5)
    frame=axat(2.,106.,186.,12.)
    frame.set_xlim(0,186);frame.set_ylim(0,12);box(frame)
    frame.text(23.,8.5,r'Polar max $z$ (m)',ha='center',fontsize=7.2)
    frame.text(71.,8.5,r'Normalized $\overline{U}$',ha='center',fontsize=7.2)
    ca=axat(8.,111.,36.,1.5)
    pc=colorbar(fig,ca,images['polar'],[-5,0,5,15])
    pc.ax.set_xticklabels(['≤−5','0','5','≥15'])
    cb=axat(59.,111.,28.,1.5);colorbar(fig,cb,images['height'],[0,.5,1])
    for yy,color,label in [(8.1,TEAL,'Valid support'),(3.3,EMPTY,'No valid support')]:
        frame.add_patch(Rectangle((97.,yy-1.),2.4,2.4,fc=color,ec=BORDER,lw=.35))
        frame.text(101.,yy+.1,label,va='center',fontsize=7.2)
    frame.plot([140.,140.],[7.,10.],color='#4B4F56',lw=.7)
    frame.text(144.,8.5,'Zero-norm sector',va='center',fontsize=7.2)
    frame.text(140.,3.3,'Zero-norm: excluded',va='center',fontsize=7.2)
    result=save(fig,'Fig6_dual_route',[frame,ca,cb],frame,matrices)
    result.update(height_mm=120.,polar_zero_centered=True,polar_display_range_m=[-5,15])
    return result


def panel_c(data,meta):
    fig,axat,text=canvas(186.)
    offset=62.
    matrices=[];last=None
    # An explicit, unshifted reference makes the two Ouster acquisitions distinct.
    ref_frame=axat(2.,1.,186.,55.)
    ref_frame.set_xlim(0,186);ref_frame.set_ylim(0,55);box(ref_frame)
    text(122.,3.5,'Fixed reference: Ouster · KAIST04',ha='center',fontsize=8.5)
    with np.load(HERE/'reference_cloud.npz') as cloud:
        cp=axat(8.,8.,36.,36.)
        im_cloud=reference_cloud(cp,cloud)
        n_points=len(cloud['points'])
    text(26.,46.,f'Ouster\n({n_points:,} points)',ha='center',fontsize=7.2,linespacing=1.15)
    ch=axat(48.,15.,1.4,22.)
    cb=fig.colorbar(im_cloud,cax=ch,orientation='vertical',ticks=[0,5,10])
    cb.ax.set_yticklabels(['≤0','5','≥10'])
    cb.ax.tick_params(labelsize=7,length=1.5,width=.4,pad=1.5)
    cb.outline.set_linewidth(.35);cb.outline.set_edgecolor(BORDER)
    text(49.,10.,r'$h$ (m)',ha='center',fontsize=7.2)

    h_ref=np.where(data['reference_mask'],data['reference_value'],np.nan)
    text(95.,11.,r'Normalized height $\overline{U}_c$',ha='center',fontsize=7.6)
    rh_ax=axat(70.,18.,50.,20.);rh_ax.set_gid('reference_value')
    rh_im=heatmap(rh_ax,h_ref,'height',left=True,bottom=True)
    text(62.,28.,'Radial bin',ha='center',rotation=90,rotation_mode='anchor',fontsize=6.8)
    text(95.,43.,r'Azimuth $\theta$ (°)',ha='center',fontsize=7.2)
    rh_bar=axat(75.,49.,40.,1.3)
    colorbar(fig,rh_bar,rh_im,[0,.5,1])
    text(157.,11.,r'Valid support mask $\overline{S}_c$',ha='center',fontsize=7.6)
    mask_ax=axat(132.,18.,50.,20.);mask_ax.set_gid('reference_mask')
    heatmap(mask_ax,data['reference_mask'],'support',bottom=True)
    text(157.,43.,r'Azimuth $\theta$ (°)',ha='center',fontsize=7.2)
    text(157.,49.,r'$|\overline{S}_c|=$ '+str(int(data['reference_mask'].sum()))+'/1200',ha='center',fontsize=7.2)
    matrices.extend([
        ('fig7_reference_Ouster_value',h_ref,'height','KAIST04 Ouster reference · Relative height'),
        ('fig7_reference_Ouster_mask',data['reference_mask'],'support','KAIST04 Ouster reference · Valid support mask')])
    text(104.,58.,r'KAIST05 queries · GT-positive pairs ($d_{\mathrm{pos}}=10$ m)',ha='center',fontsize=7.8)
    rows=[('mask','support','Query\nmask'),
          ('aligned_reference_mask','support','Shifted ref.\nmask'),
          ('joint','joint','Joint\nsupport'),
          ('difference','difference','Height\ndifference')]
    for c,(sensor,m) in enumerate(zip(SENSORS,meta['sensors'])):
        assert sensor==m['sensor']
        x=20.+42.*c
        text(x+20.,offset+1.6,sensor,ha='center',fontsize=8.5)
        for row,(key,kind,label) in enumerate(rows):
            y=offset+[8.,32.,49.6,73.6][row]
            grid=data[sensor+'_'+key]
            if key=='difference': grid=np.where(data[sensor+'_joint'],grid,np.nan)
            ax=axat(x,y,40.,9.6 if row==1 else 16.)
            ax.set_gid(f'grid_{row}_{c}')
            last=heatmap(ax,grid,kind,left=c==0,bottom=row==3)
            if c==0: text(1.,y+(1.1 if row==1 else 4.3),label,fontsize=7.5,linespacing=1.25)
            title=sensor+' · '+{'mask':'Query support mask','aligned_reference_mask':'Shifted reference support mask',
                               'joint':'Joint support','difference':'Height difference'}[key]
            matrices.append((f'fig7_{sensor}_{key}',grid,kind,title))
        text(x+20,offset+25.3,r'$|\overline{S}_q|=$ '+str(m['query_support_bins'])+'/1200',ha='center',fontsize=7.2)
        text(x+20,offset+42.9,r'$s_H=$ '+f'{m["yaw_shift_bins"]} ({m["yaw_deg"]}°)',ha='center',fontsize=7.2)
        pct=(Decimal(m['joint_bins'])*100/1200).quantize(Decimal('.1'),rounding=ROUND_HALF_UP)
        text(x+20,offset+66.9,r'$|J_s^{(2)}|=$ '+f'{m["joint_bins"]}/1200 ({pct}%)',ha='center',fontsize=7.2)
        text(x+20,offset+96.,r'$d_H^{(2)}=$ '+f'{m["joint_distance"]:.4f}',ha='center',fontsize=7.5)
    text(2.,offset+102.,'Vertical: radial bin',fontsize=7.2)
    text(104.,offset+102.,r'Azimuth $\theta$ (°)',ha='center',fontsize=7.5)
    frame=axat(2.,offset+108.,186.,14.)
    frame.set_xlim(0,186);frame.set_ylim(0,14);box(frame)
    for x,color,label in [(6.,TEAL,r'Valid support $\overline{S}$'),(44.,GOLD,'Joint valid support'),(86.,EMPTY,'No valid support')]:
        frame.add_patch(Rectangle((x,9.2),2.4,2.4,fc=color,ec=BORDER,lw=.35))
        frame.text(x+4.,10.3,label,va='center',fontsize=7.2)
    frame.scatter([7.],[3.1],marker='>',s=34,facecolor='#303A43',edgecolor='white',linewidth=.65,zorder=4)
    frame.text(11.,3.1,'Anchor and +x',va='center',fontsize=7.2)
    frame.plot([43.,50.],[3.1,3.1],color='#929EAA',lw=.6,linestyle=(0,(3.,2.4)))
    frame.text(52.,3.1,r'$\rho_{\max}=100$ m',va='center',fontsize=7.2)
    frame.text(88.,3.1,r'$n_{\min}=120$',va='center',fontsize=7.5)
    frame.text(155.,10.6,r'$|\overline{U}_q-\mathrm{roll}_{\theta}(\overline{U}_c,s_H)|$',ha='center',va='center',fontsize=7.7)
    ca=axat(142.,offset+114.5,38.,1.5);colorbar(fig,ca,last,[0,.5,1])
    fig.canvas.draw()
    export_region(fig,ref_frame,'Fig7_reference_Ouster_KAIST04')
    result=save(fig,'Fig7_joint_support',[frame,ca],frame,matrices)
    result.update(height_mm=186.,reference_points=n_points,
                  explicit_unshifted_reference=True,reference_display_height_range_m=[0,10],shifted_reference_height_ratio=.6)
    return result


def export_reference_cloud():
    fig=plt.figure(figsize=(62/25.4,66/25.4),facecolor='white')
    ax=fig.add_axes([.06,.23,.76,.714])
    with np.load(HERE/'reference_cloud.npz') as cloud:
        im=reference_cloud(ax,cloud);n=len(cloud['points'])
    ca=fig.add_axes([.86,.42,.025,.40])
    cb=fig.colorbar(im,cax=ca,orientation='vertical',ticks=[0,5,10])
    cb.ax.set_yticklabels(['≤0','5','≥10']);cb.ax.tick_params(labelsize=7,length=2,width=.4,pad=2)
    cb.outline.set_edgecolor(BORDER);cb.outline.set_linewidth(.4)
    ca.set_title(r'$h$ (m)',fontsize=7.5,pad=7)
    fig.text(.44,.175,f'Ouster ({n:,} points)',ha='center',fontsize=8)
    fig.text(.44,.115,'KAIST04 · Fixed database reference',ha='center',fontsize=7.5)
    (OUT/'elements').mkdir(exist_ok=True)
    for ext in ('png','pdf','svg'):
        fig.savefig(OUT/'elements'/('fig7_reference_Ouster_cloud.'+ext),dpi=DPI)
    plt.close(fig)


def main():
    setup()
    meta=json.loads((HERE/'provenance.json').read_text())
    qa=json.loads((OUT/'render_qa.json').read_text()) if (OUT/'render_qa.json').exists() else {}
    with np.load(HERE/'figure_data.npz') as data:
        if args.panel in ('all','6'): qa['6']=panel_b(data,meta)
        if args.panel in ('all','7'):
            qa['7']=panel_c(data,meta)
            export_reference_cloud()
        qa.update({
            'sensor_order':list(SENSORS),'polar_color_range_m':[-5,15],'polar_neutral_center_m':0,
            'relative_height_and_difference_range':[0,1],
            'data_interpolation':'nearest; original 60 by 20 cells',
            'c_reference':'fixed KAIST04 Ouster index 727',
            'numeric_data_changed_for_display':False})
    (OUT/'render_qa.json').write_text(json.dumps(qa,indent=2)+'\n')
    print('Rendered requested panels and their separately reusable components.')


if __name__=='__main__': main()
