"""Paired figure sets. Numeric values are read only from this analysis."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import pandas as pd
import numpy as np
from summarize import D, HERE, PARTS
from plot import line, band, zero, BLUE, TEAL, ORANGE, INK, PURPLE, GRAY, X

OUT=HERE/'figures'
H=pd.read_csv(D/'harmonics.csv')
C=pd.read_csv(D/'crossings.csv')
B=pd.read_csv(D/'bistable.csv')
T=pd.read_csv(D/'trials.csv').query('ip==0')
M=pd.read_csv(D/'mass.csv').query('pose==0')
P=pd.read_csv(D/'projection.csv')
colors=[BLUE,'#ba8e28',ORANGE,TEAL,PURPLE,'#a04969','#778d9e',INK]
style={'a1':(INK,'o',r'$a_1 = 0$'),'s0':(BLUE,'^',r"$\Gamma'(0)=0$"),
       'spi':(ORANGE,'v',r"$\Gamma'(\pi)=0$")}


def save(fig,number,name,title,subtitle):
    height=fig.get_figheight()
    fig.suptitle(title+'   /   '+label,x=.04,y=.993,ha='left',fontsize=14)
    fig.text(.04,.993-.32/height,subtitle,ha='left',va='top',color=GRAY,fontsize=9)
    fig.tight_layout(rect=[.01,0,.99,1-.62/height],h_pad=1.1)
    for ext in ['png','pdf']:
        fig.savefig(OUT/f'{axis}_{number:02}_{name}.{ext}',bbox_inches='tight',dpi=160)
    plt.close(fig)


def parameter(ax):
    ax.set_xticks(np.arange(len(keys)),labels)
    ax.set_xlabel(symbol+'   (sampled settings)')
    ax.set_xlim(-.35,len(keys)-.65)


def curves(number,name,title,cols,frame=H):
    fig,axes=plt.subplots(len(cols),1,figsize=(10,2.95*len(cols)+1.3),squeeze=False,sharex=True)
    for ax,(col,y) in zip(axes[:,0],cols):
        band(ax)
        zero(ax)
        for j,k in enumerate(keys):
            r=frame[frame.key==k].sort_values('x')
            valid=r.status.eq('ok') if 'status' in r else r.steady.eq(1)
            c=palette[j]
            line(ax,r.x,r[col],color=c,ls=':',lw=1.25,alpha=.75)
            line(ax,r.x,r[col].where(valid),color=c,lw=2.3 if k=='base' else 1.4,label=labels[j])
        ax.set_ylabel(y)
    axes[0,0].legend(loc='upper left',bbox_to_anchor=(1,1),title=symbol,fontsize=8,ncol=2)
    axes[-1,0].set_xlabel(X)
    save(fig,number,name,title,'Dotted segments failed the settling or signal check. Gold marks the original transition band.')


def stability():
    fig,ax=plt.subplots(figsize=(10.6,5.4))
    x=np.linspace(.5,5,1351)
    rows=[]
    for k in keys:
        r=H[H.key==k]
        a,b=[np.interp(x,r.x,r[c]) for c in ('s0','spi')]
        v=(a<0).astype(int)+2*(b<0)
        v[np.interp(x,r.x,r.status.eq('weak').astype(int))>1e-8]=4
        v[np.interp(x,r.x,r.status.eq('unsettled').astype(int))>1e-8]=5
        rows.append(v)
    cs=['#cca4d4','#4683ba','#df7942','#258d79','#efce70','#e3e8ed']
    names=['Other','In-phase','Anti-phase','Both','Weak','Unsettled']
    ax.grid(False)
    ax.imshow(rows,extent=(.5,5,-.5,len(keys)-.5),aspect='auto',origin='lower',
              cmap=ListedColormap(cs),vmin=0,vmax=5,interpolation='nearest')
    for i,k in enumerate(keys):
        r=C.query("key==@k and status=='ok' and metric=='a1'")
        ax.scatter(r.x.to_numpy(),np.full(len(r),i),s=22,color=INK,edgecolor='white',lw=.6)
        ax.axhline(i+.5,color='white',lw=.7)
    ax.set_yticks(range(len(keys)),labels)
    ax.set_ylabel(symbol)
    ax.set_xlabel(X)
    ax.legend(handles=[Patch(color=c,label=n) for c,n in zip(cs,names)],ncol=6,loc='upper center',
              bbox_to_anchor=(.5,-.14))
    save(fig,4,'map','Stability of the two symmetric locks',
         'Negative slopes indicate attraction for positive weak feedback. Dots mark resolved first-harmonic crossings.')


def branches():
    fig,ax=plt.subplots(figsize=(10,5.1))
    for j,key in enumerate(keys):
        r=B.query("method=='Fourier' and key==@key and valid==1")
        for b in r.itertuples():
            ax.fill_between([j-.38,j+.38],b.lo,b.hi,color='#abe2d2',alpha=.85)
    for metric,(c,mark,name) in style.items():
        sub=C[(C.metric==metric)&C.key.isin(keys)]
        ok=sub[sub.status=='ok']
        i=[keys.index(k) for k in ok.key]
        ax.scatter(i,ok.x.to_numpy(),marker=mark,s=44,c=c,label=name,zorder=5)
        seq=[g.x.iloc[0] if len(g)==1 else np.nan for g in [ok[ok.key==k] for k in keys]]
        ax.plot(range(len(keys)),seq,color=c,lw=1.2)
        bad=sub[sub.status!='ok']
        ax.scatter([keys.index(k) for k in bad.key],bad.x.to_numpy(),c=c,marker='x',s=16,lw=.75)
    parameter(ax)
    ax.set_ylabel(X)
    ax.legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,-.16))
    save(fig,5,'boundaries','Three definitions of transition frequency',
         'Green spans resolved bistability at each setting. Crosses indicate unconfirmed zeros. Lines only guide the eye.')
    fig,ax=plt.subplots(figsize=(9.6,4.4))
    for j,method in enumerate(['Fourier','direct']):
        r=B.query('method==@method and valid==1 and censored==0 and key in @keys')
        ax.bar([keys.index(k)+(j-.5)*.34 for k in r.key],r.width.to_numpy(),.33,
               label=['Seven harmonics','Local difference'][j],color=[TEAL,PURPLE][j])
    ax.set_ylabel(r'Width in $\omega/\pi$ ($s^{-1}$)')
    parameter(ax)
    ax.legend()
    save(fig,6,'width','Bistable interval width','Each bar requires a bounded and resolved interval. Gaps do not imply zero width.')


def budget():
    cols=[p+'1' for p in PARTS]+['a1']
    labels_tau=['Fluid','Bias','Yaw inertia','Paddle inertia','Constraint','Drive inertia','Clipping','Sum']
    n=(len(keys)+2)//3
    fig,axes=plt.subplots(n,3,figsize=(12,2.32*n+1.2),sharex=True)
    for i,ax in enumerate(axes.flat):
        if i>=len(keys):
            ax.axis('off')
            continue
        k=keys[i]
        r=H[H.key==k]
        band(ax)
        zero(ax)
        for j,col in enumerate(cols):
            c=colors[j]
            lw=1.75 if j in (0,2,7) else 1
            line(ax,r.x,r[col],color=c,lw=1,ls=':',alpha=.6)
            line(ax,r.x,r[col].where(r.status.eq('ok')),color=c,lw=lw,label=labels_tau[j])
        ax.set_title(symbol+' = '+labels[i],fontsize=10)
        ax.tick_params(labelsize=8)
        if i%3==0:
            ax.set_ylabel(r'$a_1$ terms')
        if i>=len(keys)-3:
            ax.set_xlabel(X)
    fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='lower center',ncol=8,fontsize=8)
    fig.subplots_adjust(bottom=.1)
    for ax in axes[-1]:
        ax.set_xlabel(ax.get_xlabel()+'\n\n')
    save(fig,7,'budget','Signed contributions to the first harmonic',
         'Panels have individual vertical scales. Dots flag uncertain values. Torque signs follow the passive joint equation.')
    fig,axs=plt.subplots(2,1,figsize=(10,6.7),sharex=True)
    r=H[H.x==2.5].set_index('key').loc[keys]
    for col,c,name in [('fluid1',BLUE,'Fluid'),('yaw_inertia1',ORANGE,'Yaw inertia'),('a1',INK,'All terms')]:
        axs[0].plot(range(len(keys)),r[col].where(r.status=='ok').to_numpy(),'o-',label=name,color=c)
    axs[0].set_ylabel(r'Contribution to $a_1$')
    for j,(name,c) in enumerate([('fluid',BLUE),('yaw_inertia',ORANGE)]):
        t=P.query('x==2.5 and term==@name and valid==1').set_index('key').reindex(keys)
        for col,marker in [('amplitude','o'),('phase','^')]:
            axs[1].plot(np.arange(len(keys))+(j-.5)*.1,t[col].to_numpy(),marker,color=c,
                        mfc=c if col=='phase' else 'white',label=name.replace('_',' ')+' / '+col)
    axs[1].set_ylabel(r'Change from baseline $\Delta a_1$')
    for ax in axs:
        zero(ax)
        ax.legend(loc='upper left',bbox_to_anchor=(1,1))
    parameter(axs[-1])
    save(fig,8,'projection','Fluid and yaw terms at a fixed frequency',
         'At ω/π = 2.5 the shift from baseline separates exactly into amplitude and phase projections. Only settled trials are shown.')


def comparison():
    g=pd.read_csv(D/'growth.csv')
    sub=[k for k in keys if k in g.key.unique()]
    fig,axes=plt.subplots(len(sub),2,figsize=(10,2.25*len(sub)+1.35),squeeze=False)
    for i,k in enumerate(sub):
        h=H[H.key==k]
        for j,branch in enumerate(['anti','in']):
            ax=axes[i,j]
            y=['spi','s0'][j]
            t=g[(g.key==k)&(g.branch==branch)].sort_values('x')
            if t.empty:
                ax.axis('off')
                continue
            lo,hi=t.x.min()-.025,t.x.max()+.025
            r=h[(h.x>=lo-.08)&(h.x<=hi+.08)]
            band(ax,lo,hi)
            zero(ax)
            line(ax,r.x,r[y],color=INK,label='Open slope')
            for sigma,c,m in [(.1,BLUE,'o'),(5,ORANGE,'^')]:
                s=t[t.sigma==sigma]
                line(ax,s.x,s.rate_over_gain,marker=m,ms=4,color=c,lw=1,label=f'σ = {sigma:g}')
            ax.set_title(('Anti-phase' if j==0 else 'In-phase')+'   /   '+symbol+' = '+labels[keys.index(k)])
            if not j:
                ax.set_ylabel('Rate / σ')
            if i==len(sub)-1:
                ax.set_xlabel(r'Command $\omega_0/\pi$ ($s^{-1}$)')
    axes[0,0].legend(fontsize=8)
    save(fig,10,'feedback','Open-loop slopes and closed-loop growth',
         'Negative rates indicate local decay over the fitted time window. Fast departures can leave too few samples for a fit.')


if __name__=='__main__':
    for axis,symbol,label in [('rho',r'$\lambda_\rho$','Fluid density'),('J',r'$\lambda_J$','Yaw inertia')]:
        m=M[M.J==1].sort_values(['rho','mu']) if axis=='rho' else M[(M.rho==1)].sort_values('J')
        keys=list(m.key)
        labels=['dry' if r.key=='dry' else f'{getattr(r,axis):g}' for r in m.itertuples()]
        palette=[INK if k=='base' else plt.cm.turbo(v) for k,v in zip(keys,np.linspace(.05,.93,len(keys)))]
        curves(1,'a1','First sine harmonic',[('a1',r'$a_1$')])
        curves(2,'a2','Second sine harmonic',[('a2',r'$a_2$')])
        curves(3,'slopes','Slopes of the phase coupling function',[('s0',r"$\Gamma\prime(0)$"),('spi',r"$\Gamma\prime(\pi)$")])
        stability()
        branches()
        budget()
        curves(9,'yaw','Yaw response for opposite drive phases',[('yaw_v_amp','Speed (rad/s)'),
               ('yaw_a_amp','Acceleration (rad/s²)')],T)
        comparison()
