"""Render paired PDF/PNG plots with measured and extrapolated values distinguished."""
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import ScalarFormatter
from settings import D, HERE, DK, DJ, C, tag
from regression import BASE, FREQ
from plot import plt, line, zero, BLUE, TEAL, ORANGE, PURPLE, GRAY, INK

OUT=HERE/'figures'
X=r'$\omega/\pi$  (s$^{-1}$)'
Z=r'$\Omega=\omega\sqrt{J/k}$'
AXES=[r'$\lambda_k$  ($\lambda_J=1$)',r'$\lambda_J$  ($\lambda_k=1$)',r'$\lambda_k=\lambda_J$']
style={'a1':(INK,'o',r'$a_1=0$'),'spi':(ORANGE,'v','Anti-phase stabilization'),
       's0':(BLUE,'^','In-phase destabilization')}
L=[1,1.5,2,3,5,10]
palette=[INK,BLUE,TEAL,'#c3942d',ORANGE,PURPLE]


def save(fig,name,title,sub,legend=0):
    h=fig.get_figheight()
    fig.suptitle(title,x=.045,y=.99,ha='left',fontsize=14)
    fig.text(.045,.99-.34/h,sub,ha='left',va='top',fontsize=9.5,color=GRAY)
    fig.tight_layout(rect=(.01,.01+legend/h,.99,1-.63/h),h_pad=1.1,w_pad=1.2)
    for ext in ['png','pdf']:
        fig.savefig(OUT/(name+'.'+ext),dpi=175,bbox_inches='tight')
    plt.close(fig)


def axis_data(i):
    col='lj' if i==1 else 'lk'
    r=d[d.experiments.str.contains('ABC'[i])].sort_values(col)
    return r,r[col].to_numpy()


def branches(i):
    r,x=axis_data(i)
    fig,axs=plt.subplots(2,1,figsize=(9,6.8),sharex=True,gridspec_kw={'height_ratios':[2,1]})
    ax=axs[0]
    z=np.geomspace(x.min(),x.max(),200)
    for m,(c,marker,name) in style.items():
        ok=r[m+'_quality'].eq('ok')
        line(ax,x,r[m].where(ok),color=c,marker=marker,lw=1.7,label=name,ms=5)
        line(ax,x,r[m].where(~ok),color=c,marker='x',ls='none',ms=7)
        ax.plot(z,base[m]*z**[.5,-.5,0][i],ls='--',lw=1.3,color=c,alpha=.7)
        line(axs[1],x,(100*(r[m]/(base[m]*x**[.5,-.5,0][i])-1)).where(ok),
             color=c,marker=marker,lw=1.7,ms=4)
    ax.set_ylabel(X)
    ax.legend(fontsize=8,loc='best')
    zero(axs[1])
    axs[1].set_ylabel('Measured / theory\nminus one (%)')
    axs[1].set_xlabel(AXES[i])
    axs[1].set_xscale('log')
    axs[1].set_xticks(x,[f'{n:g}' for n in x])
    axs[1].minorticks_off()
    title=['Changing stiffness alone','Changing yaw inertia alone','Equal scaling of stiffness and inertia'][i]
    save(fig,['01_stiffness','02_inertia','03_equal'][i],title,
         'Dashed lines use the baseline square-root prediction. Crosses fail quality checks. Multiple roots are tabulated separately.')


def scatter():
    fig,axes=plt.subplots(1,3,figsize=(13,4.8),sharey=True,sharex=True)
    xx=np.sqrt(d.k/d.J)
    for ax,m in zip(axes,FREQ):
        ok=d[m+'_quality'].eq('ok')
        fit=models.query("region=='all' and model=='M1' and metric==@m").iloc[0]
        ax.scatter(xx[ok].to_numpy(),d.loc[ok,m].to_numpy()*np.pi,c=np.log2(d.loc[ok,'lj'].to_numpy()),
                   cmap='viridis',vmin=0,vmax=np.log2(10),s=23,zorder=3)
        ax.scatter(xx[~ok].to_numpy(),d.loc[~ok,m].to_numpy()*np.pi,color=GRAY,marker='x',s=20)
        grid=np.linspace(0,xx.max(),100)
        ax.plot(grid,grid*fit.C_dimensionless,color=ORANGE,label=f'C = {fit.C_dimensionless:.3f}')
        ax.set_title(style[m][2])
        ax.set_xlabel(r'$\sqrt{k/J}$  (s$^{-1}$)')
        ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)
        ax.legend(loc='upper left')
    axes[0].set_ylabel(r'$\omega$  (rad/s)')
    save(fig,'04_origin','All distinct settings against the mechanical frequency scale',
         'Origin-constrained least squares. Dark to light indicates increasing yaw inertia. Gray crosses were excluded.')


def heat(errors):
    fig,axes=plt.subplots(1,3,figsize=(13,6.6),sharey=True)
    sub=d[d.experiments.str.contains('D')]
    values=[]
    for m in FREQ:
        v=sub[m] if not errors else 100*(base[m]*np.sqrt(sub.lk/sub.lj)/sub[m]-1)
        values.append(sub.assign(value=v.where(sub[m+'_quality']=='ok')).pivot(
            index='lk',columns='lj',values='value').loc[DK,DJ].to_numpy())
    mn,mx=np.nanmin(values),np.nanmax(values)
    if errors:
        norm=TwoSlopeNorm(vmin=min(mn,-1),vcenter=0,vmax=max(mx,1))
        cmap=plt.cm.RdBu_r
    else:
        norm=plt.Normalize(mn,mx)
        cmap=plt.cm.viridis
    for ax,m,V in zip(axes,FREQ,values):
        ax.grid(False)
        ax.set_facecolor('#e6ebee')
        im=ax.imshow(V,cmap=cmap,norm=norm,origin='lower',aspect='auto')
        ax.set_xticks(range(len(DJ)),[f'{n:g}' for n in DJ])
        ax.set_yticks(range(len(DK)),[f'{n:g}' for n in DK])
        ax.set_xlabel(r'$\lambda_J$')
        ax.set_title(style[m][2])
        for ratio in [.25,.5,1,2]:
            j=np.linspace(1,4,300)
            sel=(j*ratio>=DK[0])&(j*ratio<=DK[-1])
            ax.plot(np.interp(j[sel],DJ,np.arange(len(DJ))),np.interp(j[sel]*ratio,DK,np.arange(len(DK))),
                    lw=2 if ratio==1 else 1,color='white' if not errors else INK,
                    alpha=.5 if ratio==1 else .32,ls='-' if ratio==1 else '--')
        for (i,j),v in np.ndenumerate(V):
            c=GRAY if np.isnan(v) else ('white' if np.mean(cmap(norm(v))[:3])<.49 else INK)
            val='–' if np.isnan(v) else (f'{v:+.0f}' if errors else f'{v:.2f}')
            ax.text(j,i,val,color=c,ha='center',va='center',fontsize=8.4,fontweight='bold')
    axes[0].set_ylabel(r'$\lambda_k$')
    fig.subplots_adjust(bottom=.22,top=.83,left=.07,right=.99,wspace=.13)
    cax=fig.add_axes([.3,.08,.4,.024])
    cax.grid(False)
    cb=fig.colorbar(im,cax=cax,orientation='horizontal')
    cb.set_label('Prediction error (%)' if errors else X)
    fig.suptitle('Baseline prediction error by setting' if errors else 'Transition frequencies across the full factorial grid',
                 x=.045,y=.985,ha='left')
    fig.text(.045,.90,('Error = 100 × (prediction / measured − 1). ' if errors else 'Blank cells have no unique accepted crossing. ')+
             'Solid line marks equal multipliers. Dashed lines mark ratios 0.25, 0.5 and 2.',color=GRAY,fontsize=9)
    for ext in ['png','pdf']:
        name='07_relative_error' if errors else '05_frequency_map'
        fig.savefig(OUT/(name+'.'+ext),dpi=175,bbox_inches='tight')
    plt.close(fig)


def predictions():
    fig,axes=plt.subplots(1,3,figsize=(12,4.6))
    p=pd.read_csv(D/'predictions.csv').query("region=='all'")
    for ax,m in zip(axes,FREQ):
        r=p[p.metric==m]
        edge=max(r.fit.max(),r.measured.max())/np.pi*1.06
        ax.plot([0,edge],[0,edge],color=GRAY,ls='--',lw=1)
        for mod,color,mark in [('M4',ORANGE,'o'),('M2',BLUE,'+')]:
            u=r[r.model==mod]
            ax.scatter(u.fit.to_numpy()/np.pi,u.measured.to_numpy()/np.pi,s=25,
                       marker=mark,color=color,alpha=.8,label=mod)
        ax.set(xlim=(0,edge),ylim=(0,edge),xlabel='Predicted '+X)
        ax.set_title(style[m][2])
    axes[0].set_ylabel('Measured '+X)
    axes[0].legend()
    save(fig,'06_prediction','Prediction versus simulation',
         'M4 uses only the baseline and the proposed exponents. M2 shows the two-exponent fit to the full accepted sample.')


def legend(fig):
    items=[Line2D([],[],color=c,label=f'× {k:g}') for k,c in zip(L,palette)]
    fig.legend(handles=items,ncol=len(L),loc='lower center')


def collapse(slopes):
    cols=['s0','spi'] if slopes else ['a1','a2']
    names=[r"$\Gamma'(0)$",r"$\Gamma'(\pi)$"] if slopes else [r'$a_1$',r'$a_2$']
    fig,axes=plt.subplots(2,2,figsize=(11,7.2))
    for i,(m,name) in enumerate(zip(cols,names)):
        for j in range(2):
            ax=axes[i,j]
            zero(ax)
            if not j:
                for key,r in h.groupby('key'):
                    line(ax,r.Omega,r[m].where(r.status=='ok'),color=GRAY,lw=.7,alpha=.34)
                b=h[h.key==BASE]
                line(ax,b.Omega,b[m].where(b.status=='ok'),color=INK)
                ax.set_xscale('log')
                ax.xaxis.set_major_formatter(ScalarFormatter())
                ax.set_ylabel(name)
            else:
                for k,c in zip(L,palette):
                    r=h[h.key==tag(k,k)]
                    line(ax,r.Omega,r[m].where(r.status=='ok'),color=c,lw=1.7)
                    row=d[d.key==tag(k,k)].iloc[0]
                    if m!='a2' and row[m+'_quality']=='ok':
                        ax.scatter([row[m+'_Omega']],[0],s=30,color=c,edgecolor='white',lw=.7,zorder=5)
                ax.set_xlim(.42,3.45)
            if i:
                ax.set_xlabel(Z)
            else:
                ax.set_title('All settings  /  baseline in black' if j==0 else 'Equal multipliers  /  transition region')
    legend(fig)
    title='Dimensionless stability slopes' if slopes else 'Dimensionless frequency and sine harmonics'
    save(fig,'09_dimensionless_slopes' if slopes else '08_dimensionless_harmonics',title,
         'Only settled, sufficiently strong measurements are connected. Dots mark accepted transition frequencies on the right.',.35)


def curves():
    shapes=pd.read_csv(D/'shape_comparison.csv')
    fig,axes=plt.subplots(4,3,figsize=(12,10.6),sharex=True)
    psi=np.arange(-8,9)/8
    for j,x in enumerate([1.5,2.,2.5]):
        sub=shapes[shapes.base_x==x]
        axes[0,j].set_title(f'Ω = {sub.Omega.iloc[0]:.3f}')
        for i,prefix in enumerate(['g','n','g','n']):
            ax=axes[i,j]
            zero(ax)
            if i>=2:
                if i==2:
                    ax.set_title(f'All settings   /   Ω = {sub.Omega.iloc[0]:.3f}')
                for r in sub[sub.status=='ok'].itertuples():
                    v=[getattr(r,prefix+str(l)) for l in range(16)]
                    ax.plot(psi,v+v[:1],color=GRAY,alpha=.38,lw=.8)
            for k,c in zip(L,palette):
                if i>=2 and k!=1:
                    continue
                s=sub.loc[sub.key==tag(k,k)]
                if s.status.item()!='ok':
                    continue
                y=s[[prefix+str(t) for t in range(16)]].to_numpy()[0]
                ax.plot(psi,np.r_[y,y[0]],color=c,marker='.',ms=4,lw=1.5)
            if j==0:
                ax.set_ylabel(r'$\Gamma(\psi)$' if i%2==0 else r'$\Gamma / \max |\Gamma|$')
            if i==3:
                ax.set_xlabel(r'$\psi/\pi$')
            if i%2:
                ax.set_ylim(-1.1,1.1)
    legend(fig)
    save(fig,'10_phase_curves','Phase coupling at three dimensionless frequencies',
         'Upper rows show equal multipliers. Lower rows show all accepted settings and the baseline in black. Rows 2 and 4 normalize amplitude.',.36)


def widths():
    fig,axes=plt.subplots(2,3,figsize=(12,6),sharex='col')
    for i in range(3):
        r,x=axis_data(i)
        for j,m in enumerate(['width','relative']):
            ax=axes[j,i]
            line(ax,x,r[m],color=TEAL,marker='o',ms=4)
            ax.plot(x,base[m]*x**([.5,-.5,0][i] if j==0 else 0),lw=1.4,ls='--',color=ORANGE)
            ax.set_xscale('log')
            ax.minorticks_off()
            sel=x[::2] if len(x)>9 else x
            ax.set_xticks(sel,[f'{v:g}' for v in sel])
            if j:
                ax.set_xlabel(AXES[i])
            if not i:
                ax.set_ylabel(r'$\Delta\omega/\omega_{center}$' if j else r'$\Delta\omega/\pi$ (s$^{-1}$)')
    save(fig,'11_width','Bistability width and relative width',
         'Dashed lines indicate baseline scaling. Gaps indicate the absence of a single confirmed, bounded interval.')


def budget():
    fig,axes=plt.subplots(2,2,figsize=(11,7))
    equal,x=axis_data(2)
    b=pd.read_csv(D/'equal_budget.csv').query('x==2.5').sort_values('lk')
    cs=pd.read_csv(D/'crossings.csv')
    r=cs.query("metric=='a1' and target==1 and quality=='ok'").set_index('key').reindex(equal.key)
    terms=['fluid','yaw_inertia','drive_inertia','passive_inertia','bias','constraint','clip']
    for i,ax in enumerate(axes[0]):
        zero(ax)
        for n,c in zip(terms,[BLUE,ORANGE,TEAL,PURPLE,INK,'#cd9326','#a55665']):
            y=b[n+'1'].where(b.status=='ok') if i==0 else r[n+'1']
            line(ax,x,y,color=c,label=n.replace('_',' '),marker='.',ms=5)
        ax.set_title('At fixed ω/π = 2.5' if i==0 else 'At each first-harmonic zero')
        ax.set_ylabel(r'Contribution to $a_1$')
    for m,c,label in [('a1',INK,'All terms'),('pair',PURPLE,'Fluid + yaw only')]:
        line(axes[1,0],x,equal[m].where(equal[m+'_quality']=='ok'),color=c,marker='o',ms=4,label=label)
    axes[1,0].set_title('Cancellation frequencies')
    axes[1,0].set_ylabel(X)
    axes[1,0].legend()
    for m,c,label in [('fluid_amp_k',BLUE,'Amplitude / k'),('fluid_phase',ORANGE,'Phase')]:
        line(axes[1,1],x,b[m].where(b.status=='ok'),color=c,marker='o',ms=4,label=label)
    zero(axes[1,1])
    axes[1,1].set_title('Fluid term at ω/π = 2.5')
    axes[1,1].set_ylabel('Change from baseline')
    axes[1,1].legend()
    for ax in axes.flat:
        ax.set_xscale('log')
        ax.set_xticks(x,[f'{n:g}' for n in x],rotation=42,ha='right',fontsize=8)
        ax.minorticks_off()
        ax.set_xlabel(AXES[2])
    fig.legend(*axes[0,0].get_legend_handles_labels(),ncol=7,loc='lower center',fontsize=8)
    save(fig,'12_torques','Torque contributions at equal multipliers',
         'Each passive-joint torque is divided by the actual spring stiffness before the phase projection.',.36)


def feedback():
    g=pd.read_csv(D/'feedback.csv')
    fig,axes=plt.subplots(2,2,figsize=(11.6,7.5),sharex=True)
    keys=['k0.5_j1','k1_j1','k2_j1','k1_j2','k1_j3','k1.5_j1.5','k2_j2','k3_j3','k5_j5']
    index=np.arange(len(keys))
    for i,branch in enumerate(['anti','in']):
        for j,sigma in enumerate([.1,5.]):
            ax=axes[i,j]
            r=g[(g.branch==branch)&(g.sigma==sigma)]
            ax.set_title(('Anti-phase' if not i else 'In-phase')+f'   /   σ = {sigma:g}')
            for k,col,c,mark in [(0,'open_x',INK,'_'),(1,'nominal',BLUE,'o'),(2,'effective',ORANGE,'^')]:
                pos=[list(keys).index(key)+.16*(k-1) for key in r.key]
                ax.scatter(pos,r[col].to_numpy(),s=100 if k==0 else 30,marker=mark,c=c,
                           label=['Open loop','Command','Effective'][k])
            ax.set_xticks(index,[s[1:].replace('_j',' / ') for s in keys],rotation=42,ha='right')
            if i:
                ax.set_xlabel(r'$\lambda_k$ / $\lambda_J$   (multiplier pair)')
            if not j:
                ax.set_ylabel(X)
    fig.legend(*axes[0,0].get_legend_handles_labels(),ncol=3,loc='lower center')
    save(fig,'13_feedback','Finite-time closed-loop stability boundaries',
         'Growth is estimated at matching cycle returns. Missing or additional points indicate unresolved or multiple sign changes.',.38)


if __name__=='__main__':
    d=pd.read_csv(D/'conditions.csv')
    base=d.set_index('key').loc[BASE]
    models=pd.read_csv(D/'models.csv')
    h=pd.read_csv(D/'harmonics.csv')
    for i in range(3):
        branches(i)
    scatter()
    heat(False)
    predictions()
    heat(True)
    collapse(False)
    collapse(True)
    curves()
    widths()
    budget()
    feedback()
