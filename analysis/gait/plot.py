"""Regenerate the study figures using the portable reduced tables only."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np

from reduce import read

NAVY, TEAL, RED, GOLD, GREY, VIOLET = '#173450','#007D73','#C64836','#DA941A','#8A9DAE','#7057A6'
PALETTE = [TEAL, RED, VIOLET, GOLD, NAVY, '#E0E6EC']
STATES = ['in','anti','intermediate','periodic','drift','unresolved']
LABELS = ['In-phase','Anti-phase','Intermediate','Periodic','Phase slip','Unresolved']
W = r'Natural angular frequency  $\omega_0/\pi$  (rad/s)'
PSI = r'Phase difference $\psi$ (rad)'
plt.rcParams.update({'font.size':10, 'axes.spines.top':False, 'axes.spines.right':False,
                     'axes.edgecolor':'#A2AFBA','axes.labelcolor':NAVY,'text.color':NAVY,
                     'xtick.color':NAVY, 'ytick.color':NAVY, 'legend.frameon':False,
                     'axes.axisbelow':True, 'pdf.fonttype':42,
                     'axes.grid':True, 'grid.color':'#E6ECF0'})


def page(rows=1, cols=1, height=3.1, **kwargs):
    fig, axes = plt.subplots(rows, cols, figsize=(8.5, height), **kwargs)
    fig.subplots_adjust(left=.1, right=.98, bottom=.24, top=.97, wspace=.24, hspace=.46)
    return fig, axes


def save(pdf, folder, fig, name):
    """Keep the full layout for the README and the multi-page preview."""
    fig.savefig(folder/(name+'.png'), dpi=200, bbox_inches='tight')
    fig.savefig(folder/(name+'.pdf'), bbox_inches='tight')
    pdf.savefig(fig, bbox_inches='tight')


def panels(folder, fig, name, suffixes, *, xlabel=W, ylabel=None, columns=0,
           handles=None, legend_title=None, wide=False):
    """Render the original axes one at a time, with fixed margins for TeX alignment."""
    dest = folder/'panels'
    dest.mkdir(exist_ok=True)
    rows = 0
    if columns:
        count = len(handles[1]) if handles else max(len(ax.get_legend_handles_labels()[1])
                                                   for ax in fig.axes)
        rows = (count+columns-1)//columns
    for item in [*fig.texts, *fig.legends, *fig.axes]:
        item.set_visible(False)
    for ax, suffix in zip(fig.axes, suffixes, strict=True):
        ax.set_visible(True)
        if ax.get_legend() is not None:
            ax.get_legend().remove()
        ax.set_xlabel(xlabel)
        if ylabel is not None:
            ax.set_ylabel(ylabel, rotation=90, labelpad=4, va='bottom', fontsize=10)
        ax.tick_params(labelbottom=True, labelleft=True, labelsize=9, length=3, pad=3)
        labels = handles if handles is not None else ax.get_legend_handles_labels()
        top = .12
        bottom = .55 + .20*rows + (.20 if legend_title else 0)
        width = 8.5 if wide else 4.2
        left = .91 if wide else .77
        height = .2*len(ax.get_yticks())+.2 if wide else 2.1
        fig.set_size_inches(width, height+bottom+top)
        ax.set_position([left/width, bottom/fig.get_figheight(),
                         (width-left-.20)/width, height/fig.get_figheight()])
        if columns:
            legend = fig.legend(*labels, ncol=columns, loc='lower center',
                                fontsize=9, title=legend_title, title_fontsize=9,
                                columnspacing=.9, handlelength=1.4, handletextpad=.35,
                                labelspacing=.3, borderaxespad=0)
        for ext in ('pdf','png'):
            fig.savefig(dest/f'{name}_{suffix}.{ext}', dpi=200)
        if columns:
            legend.remove()
        ax.set_visible(False)
    plt.close(fig)


def phase_ticks(axis, *, positive=False, endpoints=False):
    ticks = np.arange(-2, 3) * (np.pi / 2)
    labels = [r'$-\pi$', r'$-\pi/2$', '0', r'$\pi/2$', r'$\pi$']
    indices = slice(2 if positive else 0, None, 2 if endpoints else 1)
    axis.set_ticks(ticks[indices], labels[indices])


def phase_label(multiple):
    if multiple == 0:
        return '0'
    if multiple == -1:
        return r'$-\pi$'
    return rf'{multiple:g}$\pi$'


def select(rows, **conditions):
    return [r for r in rows if all((r[k] == v if isinstance(v,str) else float(r[k]) == v)
                                   for k,v in conditions.items())]


def xy(rows,x,y):
    return np.array(sorted((float(r[x]),float(r[y])) for r in rows)).reshape(-1,2).T


def matrix(ax, arr, ws, ys, colors, label='{:g}'.format):
    ax.grid(False)
    ax.imshow(arr,origin='lower',aspect='auto',cmap=ListedColormap(colors),vmin=-.5,vmax=len(colors)-.5)
    ax.set_xticks(range(len(ws)), [f'{w:g}' for w in ws])
    ax.set_yticks(range(len(ys)), [label(v) for v in ys])
    ax.set_xlabel(W)


def legend(fig, colors, labels):
    handles = [Patch(facecolor=c, label=l) for c,l in zip(colors,labels)]
    fig.legend(handles=handles, ncol=len(handles), loc='lower center', bbox_to_anchor=(.52,-.015),
               fontsize=9, handlelength=1.3, columnspacing=1.6)
    return handles, labels


def branches(pdf, out, closed, roots, slopes):
    fig, axes = page(1,2,sharey=True)
    fig.subplots_adjust(wspace=.08, bottom=.30)
    ax = axes[0]
    for grid, marker, color in [('fine','o',TEAL),('long','+',NAVY)]:
        rows = select(closed,grid=grid)
        for r in rows:
            if r['state'] not in STATES[:3]:
                continue
            seeded = abs(float(r['psi0'])) in (0,1)
            ax.scatter(float(r['w']),float(r['mean_pi'])*np.pi,marker='x' if seeded else marker,
                       s=21 if seeded else 38,color=GREY if seeded else color, zorder=2 if seeded else 3)
    for m,c,l in [('o',TEAL,'120 s'), ('+',NAVY,'480 s'), ('x',GREY,'Symmetry seed')]:
        ax.scatter([],[],marker=m,color=c,label=l)
    ax.set_ylabel(r'Circular mean $\bar{\psi}$ (rad)')
    ax.legend(loc='lower center',bbox_to_anchor=(.5,-.43),fontsize=8,ncol=3,columnspacing=.9,handletextpad=.2)
    ax = axes[1]
    sub = [r for r in select(slopes,k=.03) if 2.2 <= float(r['w']) <= 2.9]
    for phase,col in [(0,'in_slope'),(np.pi,'anti_slope'),(-np.pi,'anti_slope')]:
        for r in sub:
            stable = float(r[col]) < 0
            ax.scatter(float(r['w']),phase,marker='o' if stable else 'x',
                       color=TEAL if stable else RED, s=35)
    inner = select(roots,grid='open_fine')
    for sign, color, marker in [(1, RED, 'x'), (-1, TEAL, 'o')]:
        x,y = xy([r for r in inner if sign*float(r['slope'])>0],'w','psi_pi')
        ax.scatter(x,y*np.pi,color=color,marker=marker,s=34)
    ax.scatter([],[],color=TEAL,label='Predicted attracting')
    ax.scatter([],[],color=RED,marker='x',label='Predicted repelling')
    ax.legend(loc='lower center',bbox_to_anchor=(.5,-.43),fontsize=8,ncol=2,handletextpad=.2)
    for ax in axes:
        ax.set(xlim=(2.17,2.93),ylim=(-1.12*np.pi,1.12*np.pi),xlabel=W)
    phase_ticks(axes[0].yaxis)
    save(pdf,out,fig,'01_branches')
    axes[1].set_ylabel(PSI)
    panels(out,fig,'01_branches',['closed','open'],columns=3)


def basins(pdf,out,closed):
    fig,axs = page(2,1,height=5.0,gridspec_kw={'height_ratios':[16,5]})
    fig.subplots_adjust(bottom=.19,hspace=.10)
    for ax,grid in zip(axs,['fine','long']):
        rows = select(closed,grid=grid)
        ws = sorted({float(r['w']) for r in rows})
        ps = sorted({float(r['psi0']) for r in rows})
        arr = np.full((len(ps),len(ws)),np.nan)
        for r in rows:
            arr[ps.index(float(r['psi0'])),ws.index(float(r['w']))] = STATES.index(r['state'])
        matrix(ax,arr,ws,ps,PALETTE,phase_label)
        ax.set_ylabel(r'$\psi_0$ (rad)')
        ax.tick_params(axis='y',labelsize=8)
    axs[0].set_xticks([])
    axs[0].set_xlabel('')
    handles = legend(fig, PALETTE, LABELS)
    save(pdf,out,fig,'02_basins')
    axs[0].set_xticks(axs[1].get_xticks(), [t.get_text() for t in axs[1].get_xticklabels()])
    panels(out,fig,'02_basins',['fine','long'],columns=6,handles=handles,wide=True)


def time_series(pdf,out,folder):
    fig,axs = page(1,3,sharey=True)
    fig.subplots_adjust(bottom=.3,wspace=.14)
    with np.load(folder/'traces.npz') as f:
        for ax,w in zip(axs,[2.2,2.5,2.8]):
            ax.axvspan(360,480,color='#EEF3F6')
            for psi,c in zip([.05,.25,.5,.75,.95],[NAVY,TEAL,GOLD,VIOLET,RED]):
                t,y=f[f'{w}_{psi}'].T
                ax.plot(t,y,color=c,lw=1.6,label=phase_label(psi))
            ax.set(xlim=(0,480), xticks=[0,120,240,360,480],xlabel='Time (s)',ylim=(-.06*np.pi,1.08*np.pi))
    phase_ticks(axs[0].yaxis,positive=True)
    axs[0].set_ylabel(PSI)
    fig.legend(*axs[0].get_legend_handles_labels(),ncol=5,loc='lower center',bbox_to_anchor=(.51,-.02))
    save(pdf,out,fig,'03_time_series')
    panels(out,fig,'03_time_series',['w22','w25','w28'],xlabel='Time (s)',ylabel=PSI,columns=3)


def maps(pdf,out,rows):
    fig,axs = page(2,3,height=4.5,sharex=True,sharey='row')
    fig.subplots_adjust(bottom=.22,hspace=.13,wspace=.15)
    for i,w in enumerate([2.2,2.5,2.8]):
        ax,bx=axs[:,i]
        ax.plot([-np.pi,np.pi],[-np.pi,np.pi],ls='--',color=GREY,lw=1.3)
        bx.axhline(0,color=GREY,lw=1.)
        for name,c,label,style in [('rest',RED,'Rest','-'),('driven',TEAL,'Driven','-'),('perturbed',NAVY,'Driven + perturbation','--')]:
            r=select(rows,w=w,state=name)
            x,y=xy(r,'psi','P')
            ax.plot(x*np.pi,y,color=c,lw=1.5,ls=style,label=label)
            x,delta=xy(r,'psi','F')
            bx.plot(x*np.pi,delta,color=c,lw=1.5,ls=style)
        bx.set_xlabel(r'$\psi_n$ (rad)')
        ax.set(ylim=(-1.1*np.pi,1.1*np.pi),xlim=(-np.pi,np.pi))
        bx.set_ylim(-.072,.245)
    phase_ticks(axs[0,0].yaxis)
    phase_ticks(axs[1,0].xaxis)
    axs[0,0].set_ylabel(r'$P(\psi_n)$ (rad)')
    axs[1,0].set_ylabel(r'$F(\psi_n)$  (rad)')
    fig.legend(*axs[0,0].get_legend_handles_labels(),ncol=3,loc='lower center',bbox_to_anchor=(.5,-.01))
    save(pdf,out,fig,'04_return_map')
    for row in axs:
        for ax in row:
            ax.set_ylabel(row[0].get_ylabel())
    suffixes = [f'{value}_w{w}' for value in ('P','F') for w in (22,25,28)]
    panels(out,fig,'04_return_map',suffixes,xlabel=r'$\psi_n$ (rad)',columns=3,
           handles=axs[0,0].get_legend_handles_labels())


def coupling(pdf,out,opened):
    coarse = [1.5,2.,2.5,3.,4.]
    cases = [(0.,'open_coarse',coarse), (.01,'open_coarse',coarse),
             (.03,'open_fine',[2.2,2.4,2.5,2.6,2.8])]
    fig,axs=page(1,3,height=3.5)
    fig.set_figwidth(12.5)
    fig.subplots_adjust(left=.07,bottom=.35,wspace=.3)
    for ax,(k,grid,ws) in zip(axs,cases,strict=True):
        ax.axhline(0,color=GREY,lw=1)
        for w,c in zip(ws,[NAVY,TEAL,GOLD,VIOLET,RED]):
            x,y=xy(select(opened,grid=grid,k=k,w=w),'psi0','gamma')
            ax.plot(np.r_[x,1]*np.pi,np.r_[y,y[0]],'o-',ms=3,lw=1.6,color=c,label=f'{w:g}')
        ax.set(xlim=(-np.pi,np.pi),xlabel=PSI)
        phase_ticks(ax.xaxis)
        ax.legend(title=r'$\omega_0/\pi$',fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.26),ncol=5, columnspacing=1., handlelength=1.5)
    axs[0].set_ylabel(r'Interaction  $\Gamma(\psi)$')
    save(pdf,out,fig,'05_coupling')
    panels(out,fig,'05_coupling',['k0','k001','k003'],xlabel=PSI,ylabel=axs[0].get_ylabel(),
           columns=5,legend_title=r'$\omega_0/\pi$')


def distribution(pdf,out,closed,slopes):
    fig,axs=page(2,1,height=4)
    fig.subplots_adjust(bottom=.24,hspace=.31)
    ks=sorted({float(r['k']) for r in slopes})
    colors=[TEAL, RED, VIOLET, '#E0E6EC']
    for i,rows in enumerate([slopes,select(closed,grid='coarse',sigma=5.)]):
        ws=sorted({float(r['w']) for r in rows})
        arr=np.full((len(ks),len(ws)),3.)
        for j,k in enumerate(ks):
            for l,w in enumerate(ws):
                match=select(rows,k=k,w=w)
                if not match:
                    continue
                if i==0:
                    a,b=[float(match[0][v]) < 0 for v in ['in_slope','anti_slope']]
                else:
                    a,b=[any(r['state']==v for r in match) for v in ['in','anti']]
                arr[j,l] = 2 if a and b else 0 if a else 1 if b else 3
        matrix(axs[i],arr,ws,ks,colors)
        axs[i].set_ylabel(r'$k_p$  (N·m/rad)')
        if i==0:
            axs[i].set_xticks(range(0,len(ws),5),[f'{w:g}' for w in ws[::5]])
            axs[i].set_xlabel('')
    handles = legend(fig,colors,['In-phase only','Anti-phase only','Both','Neither resolved'])
    save(pdf,out,fig,'06_distribution')
    panels(out,fig,'06_distribution',['open','closed'],columns=4,handles=handles,wide=True)


def paths(pdf,out,closed):
    fig,axs=page(1,2,height=3.65,sharey=True)
    fig.subplots_adjust(bottom=.42,wspace=.1)
    for ax,keys in zip(axs,[['path_0.1_120','path_0.05_120','path_0.05_360'],
                            ['kick_240','kick_480']]):
        for key,style,marker in zip(keys,['-', '--',':'],['o','s','^']):
            for direction,c in [('up',TEAL),('down',RED)]:
                rows=select(closed,grid=key,direction=direction)
                x,y=xy(rows,'w','final_pi')
                step=.1 if key=='path_0.1_120' else .05
                ax.plot(x,abs(y)*np.pi,color=c,ls=style,marker=marker,ms=4,markerfacecolor='white',
                        label=f'{direction.capitalize()} · {step:g}π · {key.split("_")[-1]} s')
        ax.set(xlabel=W,ylim=(-.06*np.pi,1.07*np.pi))
        ax.legend(loc='upper center',bbox_to_anchor=(.5,-.25),fontsize=8,ncol=2,columnspacing=1.)
    phase_ticks(axs[0].yaxis,positive=True)
    axs[0].set_ylabel(r'Final $|\mathrm{wrap}(\psi)|$ (rad)')
    save(pdf,out,fig,'07_history')
    panels(out,fig,'07_history',['exact','offset'],ylabel=axs[0].get_ylabel(),columns=2)


def agreement(pdf,out,rows):
    fig,axs=page(1,2)
    for ax,key in zip(axs,['coarse','weak']):
        r=select(rows,grid=key,sigma=.1)
        x,y=xy(r,'predicted','measured')*1000
        lim=max(abs(x).max(),abs(y).max())*1.08
        ax.plot([-lim,lim],[-lim,lim],color=GREY,ls='--')
        ax.scatter(x,y,s=24,alpha=.75,color=TEAL)
        ax.set(xlim=(-lim,lim),ylim=(-lim,lim),xlabel='Predicted drift (mrad/s)')
    axs[0].set_ylabel('Measured drift (mrad/s)')
    save(pdf,out,fig,'08_agreement')
    panels(out,fig,'08_agreement',['coarse','weak'],xlabel=axs[0].get_xlabel(),
           ylabel=axs[0].get_ylabel())


def local_response(pdf,out,rows):
    fig,axs=page(1,2,sharey=True)
    fig.subplots_adjust(bottom=.30,wspace=.1)
    for ax,branch in zip(axs,['in','anti']):
        ax.axhline(0,color=GREY,lw=1)
        for gain,c in zip([.1,1.,3.,5.],[NAVY,TEAL,GOLD,RED]):
            r=select(rows,grid='probes',branch=branch,sigma=gain)
            x,y=xy(r,'w','rate')
            ax.plot(x,y/gain,marker='o',ms=3,color=c,label=f'σ = {gain:g}')
        x,y=xy(select(rows,grid='probes_half',branch=branch),'w','rate')
        ax.scatter(x,y/5,marker='x',s=26,color=NAVY,label='σ = 5, half offset')
        ax.set_xlabel(W)
    axs[0].set_ylabel(r'Log separation rate / $\sigma$ (1/s)')
    fig.legend(*axs[0].get_legend_handles_labels(),ncol=5,loc='lower center',bbox_to_anchor=(.5,-.02))
    save(pdf,out,fig,'09_growth')
    panels(out,fig,'09_growth',['in','anti'],ylabel=axs[0].get_ylabel(),columns=3)


def examples(pdf,out,folder):
    fig,axs=page(1,3,height=2.8)
    fig.subplots_adjust(wspace=.37)
    with np.load(folder/'traces.npz') as f:
        for ax,key,t0 in zip(axs,['0.1_1.0','5.0_3.5','5.0_0.5'],[60,116,60]):
            t,y=f['case_'+key].T
            mask=t>=t0
            ax.plot(t[mask],y[mask],color=TEAL,lw=1.3)
            ax.set(xlim=(t0,120),xlabel='Time (s)')
            ax.ticklabel_format(useOffset=False)
    axs[0].set_ylabel(PSI)
    save(pdf,out,fig,'10_modulation')
    axs[1].set_xticks(range(116,121))
    panels(out,fig,'10_modulation',['transient','small','large'],xlabel='Time (s)',ylabel=PSI)


def all_branches(pdf,out,closed):
    fig,axs = page(6,4,height=5.1,sharex=True,sharey=True)
    fig.subplots_adjust(left=.15,hspace=.28,wspace=.15,bottom=.16)
    ks, gains = [0,.001,.003,.01,.03,.1], [.1,1.,3.,5.]
    for i,k in enumerate(ks):
        for j,sigma in enumerate(gains):
            ax=axs[i,j]
            if not j:
                ax.set_ylabel(f'{k:g}',rotation=0,labelpad=16,va='center',fontsize=9)
            r=select(closed,grid='coarse',k=k,sigma=sigma)
            for state,label,color,marker in zip(STATES, LABELS, PALETTE, ['o','o','o','s','^','x']):
                subset=select(r,state=state)
                x,y=xy(subset,'w','final_pi' if state in ('unresolved','drift') else 'mean_pi')
                ax.scatter(x,y*np.pi,s=10,color=GREY if state=='unresolved' else color,marker=marker,
                           zorder=2 if state=='unresolved' else 3,linewidths=.7,
                           label=label)
            ax.set(xlim=(.25,5.25),ylim=(-1.25*np.pi,1.25*np.pi),xticks=[1,2,3,4,5])
            ax.tick_params(labelsize=7,pad=1,length=2)
    phase_ticks(axs[0,0].yaxis,endpoints=True)
    fig.supylabel(r'$\psi$ (rad)',y=.56,fontsize=11)
    fig.supxlabel(W,y=.075,fontsize=10)
    fig.legend(*axs[0,0].get_legend_handles_labels(),ncol=6,loc='lower center',
               bbox_to_anchor=(.52,-.015),fontsize=9,handletextpad=.2,markerscale=1.5)
    save(pdf,out,fig,'11_coarse')
    suffixes = [f'k{k:g}_sigma{sigma:g}' for k in ks for sigma in gains]
    panels(out,fig,'11_coarse',suffixes,ylabel=PSI,columns=3)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    def table(name):
        return [r for r in read(a.data/(name+'.csv')) if not r.get('warning')]
    closed,slopes=table('closed'),table('slopes')
    with PdfPages(a.out/'gait.pdf') as pdf:
        branches(pdf,a.out,closed,table('interior'),slopes)
        basins(pdf,a.out,closed)
        time_series(pdf,a.out,a.data)
        maps(pdf,a.out,table('map'))
        coupling(pdf,a.out,table('open'))
        distribution(pdf,a.out,closed,slopes)
        paths(pdf,a.out,closed)
        agreement(pdf,a.out,table('comparison'))
        local_response(pdf,a.out,table('growth'))
        examples(pdf,a.out,a.data)
        all_branches(pdf,a.out,closed)


if __name__ == '__main__':
    main()
