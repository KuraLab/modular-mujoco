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
PSI = r'Phase difference  $\psi/\pi$'
CASE = r'$k_p=0.03$ N·m/rad   ·   $\sigma=5$'
plt.rcParams.update({'font.size':10, 'axes.spines.top':False, 'axes.spines.right':False,
                     'axes.edgecolor':'#A2AFBA','axes.labelcolor':NAVY,'text.color':NAVY,
                     'xtick.color':NAVY, 'ytick.color':NAVY, 'legend.frameon':False,
                     'axes.titleweight':'bold', 'axes.titlepad':10, 'axes.axisbelow':True,
                     'pdf.fonttype':42, 'axes.grid':True, 'grid.color':'#E6ECF0'})


def page(title, subtitle, rows=1, cols=1, **kwargs):
    fig, axes = plt.subplots(rows, cols, figsize=(11.5, 6.7), **kwargs)
    fig.subplots_adjust(left=.092, right=.962, bottom=.215, top=.805, wspace=.2, hspace=.46)
    fig.text(.065,.92,title, fontsize=19, weight='bold')
    fig.text(.066,.862,subtitle, fontsize=11, color='#435F73')
    return fig, axes


def save(pdf, folder, fig, name, caption):
    fig.text(.066,.048,caption, fontsize=9.5, color='#3A566B', linespacing=1.5)
    fig.savefig(folder/(name+'.png'), dpi=155)
    pdf.savefig(fig)
    plt.close(fig)


def select(rows, **conditions):
    return [r for r in rows if all((r[k] == v if isinstance(v,str) else float(r[k]) == v)
                                   for k,v in conditions.items())]


def xy(rows,x,y):
    return np.array(sorted((float(r[x]),float(r[y])) for r in rows)).reshape(-1,2).T


def matrix(ax, arr, ws, ys, colors):
    ax.grid(False)
    ax.imshow(arr,origin='lower',aspect='auto',cmap=ListedColormap(colors),vmin=-.5,vmax=len(colors)-.5)
    ax.set_xticks(range(len(ws)), [f'{w:g}' for w in ws])
    ax.set_yticks(range(len(ys)), [f'{v:g}' for v in ys])
    ax.set_xlabel(W)


def legend(fig, colors, labels, y=.11):
    handles = [Patch(facecolor=c, label=l) for c,l in zip(colors,labels)]
    fig.legend(handles=handles, ncol=len(handles), loc='lower center', bbox_to_anchor=(.52,y),
               fontsize=9, handlelength=1.3, columnspacing=1.6)


def branches(pdf, out, closed, roots, slopes):
    fig, axes = page('01   Frequency-dependent phase locking', CASE+'   ·   Independent starts and weak-coupling estimates', 1,2, sharey=True)
    fig.subplots_adjust(bottom=.31)
    ax = axes[0]
    for grid, marker, color in [('fine','o',TEAL),('long','+',NAVY)]:
        rows = select(closed,grid=grid)
        for r in rows:
            if r['state'] not in STATES[:3]:
                continue
            seeded = abs(float(r['psi0'])) in (0,1)
            ax.scatter(float(r['w']),float(r['mean_pi']),marker='x' if seeded else marker,
                       s=21 if seeded else 38,color=GREY if seeded else color, zorder=2 if seeded else 3)
    for m,c,l in [('o',TEAL,'120 s'), ('+',NAVY,'480 s'), ('x',GREY,'Symmetry seed')]:
        ax.scatter([],[],marker=m,color=c,label=l)
    ax.set_title('Closed loop  /  settled runs only')
    ax.set_ylabel(r'Circular mean  $\bar{\psi}/\pi$')
    ax.legend(loc='lower center',bbox_to_anchor=(.5,-.35),fontsize=9,ncol=3)
    ax = axes[1]
    sub = [r for r in select(slopes,k=.03) if 2.2 <= float(r['w']) <= 2.9]
    for phase,col in [(0,'in_slope'),(1,'anti_slope'),(-1,'anti_slope')]:
        for r in sub:
            stable = float(r[col]) < 0
            ax.scatter(float(r['w']),phase,marker='o' if stable else 'x',
                       color=TEAL if stable else RED, s=35)
    for sign in (-1,1):
        inner = [r for r in select(roots,grid='open_fine') if sign*float(r['psi_pi'])>0]
        ax.scatter(*xy([r for r in inner if float(r['slope'])>0],'w','psi_pi'),color=RED,marker='x',s=34)
        ax.scatter(*xy([r for r in inner if float(r['slope'])<0],'w','psi_pi'),color=TEAL,marker='o',s=34)
    ax.scatter([],[],color=TEAL,label='Predicted attracting')
    ax.scatter([],[],color=RED,marker='x',label='Predicted repelling')
    ax.legend(loc='lower center',bbox_to_anchor=(.5,-.35),fontsize=9,ncol=2)
    ax.set_title(r'Open loop  /  zeros of $\Gamma$')
    for ax in axes:
        ax.set(xlim=(2.17,2.93),ylim=(-1.12,1.12),yticks=[-1,-.5,0,.5,1],xlabel=W)
    save(pdf,out,fig,'01_branches','Both signs of π denote the same state. Exact symmetry seeds do not establish attraction. Overlapping outcomes share a marker.\nRight panel: local slopes use ±0.025π probes. Interior estimates use sign changes on the 16-phase grid, not a closed-loop multiplier.')


def basins(pdf,out,closed):
    fig,axs = page('02   Outcomes by initial phase',CASE+'   ·   Top: 60–120 s window   ·   Bottom: 360–480 s window',
                   2,1,gridspec_kw={'height_ratios':[16,5]})
    fig.subplots_adjust(bottom=.25,top=.825,hspace=.15)
    for ax,grid in zip(axs,['fine','long']):
        rows = select(closed,grid=grid)
        ws = sorted({float(r['w']) for r in rows})
        ps = sorted({float(r['psi0']) for r in rows})
        arr = np.full((len(ps),len(ws)),np.nan)
        for r in rows:
            arr[ps.index(float(r['psi0'])),ws.index(float(r['w']))] = STATES.index(r['state'])
        matrix(ax,arr,ws,ps,PALETTE)
        ax.set_ylabel(r'$\psi_0/\pi$')
        ax.tick_params(axis='y',labelsize=8)
    axs[0].set_xticks([])
    axs[0].set_xlabel('')
    legend(fig, PALETTE, LABELS,.095)
    save(pdf,out,fig,'02_basins','Unresolved cells include slow transients. A trajectory starting exactly at 0 or −π may stay near a repelling state.')


def time_series(pdf,out,folder):
    fig,axs = page('03   Convergence from different starts',CASE+'   ·   Lifted phase difference   ·   480 s validation runs',1,3,sharey=True)
    fig.subplots_adjust(bottom=.265,wspace=.12)
    with np.load(folder/'traces.npz') as f:
        for ax,w in zip(axs,[2.2,2.5,2.8]):
            ax.axvspan(360,480,color='#EEF3F6')
            for psi,c in zip([.05,.25,.5,.75,.95],[NAVY,TEAL,GOLD,VIOLET,RED]):
                t,y=f[f'{w}_{psi}'].T
                ax.plot(t,y/np.pi,color=c,lw=1.6,label=f'{psi:g}π')
            ax.set(xlim=(0,480), xticks=[0,120,240,360,480],xlabel='Time (s)',ylim=(-.06,1.08))
            ax.set_title(r'$\omega_0/\pi=$'+str(w))
    axs[0].set_ylabel(PSI)
    fig.legend(*axs[0].get_legend_handles_labels(),ncol=5,loc='lower center',bbox_to_anchor=(.51,.1))
    save(pdf,out,fig,'03_time_series','Colors indicate the initial phase difference. Shading marks the final 120 s used for the convergence check.')


def maps(pdf,out,rows):
    fig,axs = page('04   One-cycle response depends on mechanical state',CASE+'   ·   64 phase offsets at each frequency   ·   Positive crossings of oscillator 1',2,3)
    fig.subplots_adjust(bottom=.205,top=.76,hspace=.30,wspace=.24)
    for i,w in enumerate([2.2,2.5,2.8]):
        ax,bx=axs[:,i]
        ax.plot([-1,1],[-1,1],ls='--',color=GREY,lw=1.3)
        bx.axhline(0,color=GREY,lw=1.)
        for name,c,label,style in [('rest',RED,'Rest','-'),('driven',TEAL,'Driven','-'),('perturbed',NAVY,'Driven + perturbation','--')]:
            r=select(rows,w=w,state=name)
            x,y=xy(r,'psi','P')
            ax.plot(x,y/np.pi,color=c,lw=1.5,ls=style,label=label)
            bx.plot(*xy(r,'psi','F'),color=c,lw=1.5,ls=style)
        ax.set_title(r'$\omega_0/\pi=$'+str(w),fontsize=11)
        bx.set_xlabel(r'$\psi_n/\pi$')
        ax.set(ylim=(-1.1,1.1),xlim=(-1,1))
        bx.set(ylim=(-.072,.245),xlim=(-1,1))
    axs[0,0].set_ylabel(r'$P(\psi_n)/\pi$')
    axs[1,0].set_ylabel(r'$F(\psi_n)$  (rad)')
    fig.legend(*axs[0,0].get_legend_handles_labels(),ncol=3,loc='lower center',bbox_to_anchor=(.5,.095))
    save(pdf,out,fig,'04_return_map','Differences are lifted before subtraction. The curves disagree at matched phases, so no scalar stability multiplier is assigned.')


def coupling(pdf,out,opened):
    fig,axs=page('05   The phase interaction changes with frequency',r'Open loop   ·   $\sigma=0$   ·   Whole-cycle averages of $Z(\phi_2)S_2-Z(\phi_1)S_1$',1,2)
    fig.subplots_adjust(bottom=.29)
    for ax,k,grid,ws in [(axs[0],.01,'open_coarse',[1.5,2.,2.5,3.,4.]),(axs[1],.03,'open_fine',[2.2,2.4,2.5,2.6,2.8])]:
        ax.axhline(0,color=GREY,lw=1)
        for w,c in zip(ws,[NAVY,TEAL,GOLD,VIOLET,RED]):
            x,y=xy(select(opened,grid=grid,k=k,w=w),'psi0','gamma')
            ax.plot(np.r_[x,1],np.r_[y,y[0]],'o-',ms=3,lw=1.6,color=c,label=f'{w:g}')
        ax.set(xlim=(-1,1),xlabel=PSI)
        ax.set_title(r'$k_p=$'+str(k)+' N·m/rad')
        ax.legend(title=r'$\omega_0/\pi$',fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.17),ncol=5, columnspacing=1.3)
    axs[0].set_ylabel(r'Interaction  $\Gamma(\psi)$')
    save(pdf,out,fig,'05_coupling','Markers are measured averages. The interval closes periodically at +π. A downward zero crossing predicts attraction for weak positive feedback.')


def distribution(pdf,out,closed,slopes):
    fig,axs=page('06   Stiffness shifts the stability boundaries','Top: weak-coupling slope signs   ·   Bottom: constant phase locks from four starts at σ = 5',2,1)
    fig.subplots_adjust(bottom=.25,top=.80,hspace=.40)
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
    legend(fig,colors,['In-phase only','Anti-phase only','Both','Neither resolved'],.09)
    save(pdf,out,fig,'06_distribution','Rows are categorical. The two grids have different resolutions. Unresolved trials do not exclude a coexisting attractor.')


def paths(pdf,out,closed):
    fig,axs=page('07   Frequency history and symmetry trapping',CASE+'   ·   Independent upward and downward starts at 0.5π',1,2,sharey=True)
    for ax,keys,title in [(axs[0],['path_0.1_120','path_0.05_120','path_0.05_360'],'Exact state transfer'),
                          (axs[1],['kick_240','kick_480'],'Diagnostic with a 0.03 rad phase offset')]:
        for key,style,marker in zip(keys,['-', '--',':'],['o','s','^']):
            for direction,c in [('up',TEAL),('down',RED)]:
                rows=select(closed,grid=key,direction=direction)
                x,y=xy(rows,'w','final_pi')
                step=.1 if key=='path_0.1_120' else .05
                ax.plot(x,abs(y),color=c,ls=style,marker=marker,ms=4,markerfacecolor='white',
                        label=f'{direction.capitalize()} · {step:g}π · {key.split("_")[-1]} s')
        ax.set(xlabel=W,ylim=(-.06,1.07))
        ax.set_title(title,fontsize=11)
        ax.legend(loc='center',fontsize=8,ncol=2 if ax==axs[0] else 1,facecolor='white',frameon=True,framealpha=.9)
    axs[0].set_ylabel(r'Final $|\mathrm{wrap}(\psi)|/\pi$')
    save(pdf,out,fig,'07_history','The left panel passes all states unchanged. The right panel adds +0.03 rad upward or −0.03 rad downward to oscillator 2 between points.\nA separation of the exact paths alone cannot establish static hysteresis.')


def agreement(pdf,out,rows):
    fig,axs=page('08   Weak-feedback prediction versus measured drift',r'$\sigma=0.1$   ·   Complete post-transient cycles   ·   Positive drift increases $\phi_2-\phi_1$',1,2)
    for ax,key,title in zip(axs,['coarse','weak'],['Coarse grid  /  all stiffness values','Long runs  /  0.03 N·m/rad']):
        r=select(rows,grid=key,sigma=.1)
        x,y=xy(r,'predicted','measured')*1000
        lim=max(abs(x).max(),abs(y).max())*1.08
        ax.plot([-lim,lim],[-lim,lim],color=GREY,ls='--')
        ax.scatter(x,y,s=24,alpha=.75,color=TEAL)
        ax.set(xlim=(-lim,lim),ylim=(-lim,lim),xlabel='Predicted drift (mrad/s)')
        ax.set_title(title,fontsize=11)
    axs[0].set_ylabel('Measured drift (mrad/s)')
    save(pdf,out,fig,'08_agreement','The prediction averages σΓ along the measured section phases. This tests the direction and magnitude of local drift, not eventual locking.')


def local_response(pdf,out,rows):
    fig,axs=page('09   Growth of nearby phase differences',r'$k_p=0.03$ N·m/rad   ·   Paired closed-loop starts   ·   Positive values indicate separation',1,2,sharey=True)
    for ax,branch,title in zip(axs,['in','anti'],['Near in-phase','Near anti-phase']):
        ax.axhline(0,color=GREY,lw=1)
        for gain,c in zip([.1,1.,3.,5.],[NAVY,TEAL,GOLD,RED]):
            r=select(rows,grid='probes',branch=branch,sigma=gain)
            x,y=xy(r,'w','rate')
            ax.plot(x,y/gain,marker='o',ms=3,color=c,label=f'σ = {gain:g}')
        x,y=xy(select(rows,grid='probes_half',branch=branch),'w','rate')
        ax.scatter(x,y/5,marker='x',s=26,color=NAVY,label='σ = 5, half offset')
        ax.set_title(title)
        ax.set_xlabel(W)
    axs[0].set_ylabel(r'Log separation rate divided by $\sigma$  (1/s)')
    fig.legend(*axs[0].get_legend_handles_labels(),ncol=5,loc='lower center',bbox_to_anchor=(.5,.092))
    save(pdf,out,fig,'09_growth','Fits start at 15 s and stop at 60 s or a gap of 0.25 rad. These finite-time probes are not Floquet multipliers.')


def examples(pdf,out,folder):
    fig,axs=page('10   Slow transients and periodic modulation',r'$k_p=0$ N·m/rad   ·   $\psi_0=-0.875\pi$   ·   Unwrapped traces, with separate vertical scales',1,3)
    fig.subplots_adjust(wspace=.37,bottom=.20,top=.75)
    with np.load(folder/'traces.npz') as f:
        for ax,key,t0,title in zip(axs,['0.1_1.0','5.0_3.5','5.0_0.5'],[60,116,60],
                                  ['Unresolved','Small modulation','Large modulation']):
            gain,w=key.split('_')
            t,y=f['case_'+key].T
            mask=t>=t0
            ax.plot(t[mask],y[mask]/np.pi,color=TEAL,lw=1.3)
            ax.set_title(title+'\n'+r'$\sigma=$'+gain+r', $\omega_0/\pi=$'+w,fontsize=10)
            ax.set(xlim=(t0,120),xlabel='Time (s)')
            ax.ticklabel_format(useOffset=False)
    axs[0].set_ylabel(PSI)
    save(pdf,out,fig,'10_modulation','A nearly constant section value can coexist with a large phase excursion during each cycle. The center panel zooms into the last 4 s.')


def all_branches(pdf,out,closed):
    fig,axs = page('11   All coarse-grid outcomes', 'Columns show feedback gain. Rows show stiffness in N·m/rad. Four starts are overlaid at each frequency.',
                   6,4,sharex=True,sharey=True)
    fig.subplots_adjust(left=.12,right=.95,hspace=.28,wspace=.15,bottom=.245,top=.78)
    for i,k in enumerate([0,.001,.003,.01,.03,.1]):
        for j,sigma in enumerate([.1,1.,3.,5.]):
            ax=axs[i,j]
            if not i:
                ax.set_title(f'σ = {sigma:g}',fontsize=10,pad=5)
            if not j:
                ax.set_ylabel(f'{k:g}',rotation=0,labelpad=16,va='center',fontsize=9)
            r=select(closed,grid='coarse',k=k,sigma=sigma)
            for state,color,marker in zip(STATES, PALETTE, ['o','o','o','s','^','x']):
                subset=select(r,state=state)
                x,y=xy(subset,'w','final_pi' if state in ('unresolved','drift') else 'mean_pi')
                ax.scatter(x,y,s=10,color=GREY if state=='unresolved' else color,marker=marker,
                           zorder=2 if state=='unresolved' else 3,linewidths=.7)
            ax.set(xlim=(.25,5.25),ylim=(-1.25,1.25),xticks=[.5,1,2,3,4,5],yticks=[-1,0,1])
            ax.tick_params(labelsize=7,pad=1,length=2)
    fig.text(.025,.495,r'$\psi/\pi$',rotation=90,fontsize=11)
    fig.text(.52,.174,W,ha='center',fontsize=10)
    legend(fig,PALETTE[:-1]+[GREY],LABELS,.088)
    save(pdf,out,fig,'11_coarse','Circles show settled circular means. Squares show periodic means. Gray crosses show final samples of unresolved runs, not branches.')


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
