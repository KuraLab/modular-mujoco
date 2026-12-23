"""Draw the synchronized frequency, phase-coupling and stability comparisons."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from analyze import DATA, HERE

OUT=HERE/'figures'
INK='#1B3348'
BLUE='#1369AD'
TEAL='#008578'
ORANGE='#CE5518'
PURPLE='#7B4C98'
GRAY='#697A85'
PALETTE=[BLUE,ORANGE,TEAL,PURPLE,'#ad8232',INK]
X=r'$\omega/\pi$  (s$^{-1}$)'
SHADE='#f9e7bd'
plt.rcParams.update({'font.size':10,'text.color':INK,'axes.labelcolor':INK,
    'axes.titlesize':11,'axes.titleweight':'bold','axes.titlelocation':'left',
    'axes.grid':True,'grid.color':'#d7e0e6','grid.linewidth':.6,'axes.axisbelow':True,
    'xtick.color':INK,'ytick.color':INK,'axes.edgecolor':'#a3b4bf','axes.spines.top':False,
    'axes.spines.right':False,'legend.frameon':False,'lines.linewidth':2,
    'legend.fontsize':9,'pdf.fonttype':42,'figure.titlesize':15,'figure.titleweight':'bold'})


def line(ax,x,y,*args,**kwargs):
    return ax.plot(np.asarray(x),np.asarray(y),*args,**kwargs)


def band(ax,lo=.5,hi=5):
    ax.axvspan(2.2,2.9,color=SHADE,alpha=.53,lw=0,zorder=-3)
    ax.set_xlim(lo,hi)


def zero(ax):
    ax.axhline(0,color=GRAY,lw=.9,zorder=1)


def save(fig,name,title,sub):
    fig.suptitle(title,ha='left',x=.04,y=.99)
    fig.text(.04,.99-.34/fig.get_figheight(),sub,fontsize=9.5,ha='left',va='top',color=GRAY)
    fig.tight_layout(rect=[.01,0,.99,1-.64/fig.get_figheight()],h_pad=1.25)
    for ext in ('png','pdf'):
        fig.savefig(OUT/(name+'.'+ext),bbox_inches='tight',dpi=185)
    plt.close(fig)


def pair(name,title,series,sub,db=False,log=False):
    fig,axes=plt.subplots(2,1,figsize=(9,7),sharex=True)
    for ax in axes:
        band(ax)
    for i,(d,key,label) in enumerate(series):
        ok=d[key+'_ok'].astype(bool)
        g=d[key+'_gain'].where(ok)
        color=PALETTE[i]
        line(axes[0],d.x,20*np.log10(g) if db else g,color=color,label=label)
        line(axes[1],d.x,d[key+'_phase'],color=color)
        if (~ok).any():
            raw=d[key+'_gain'][~ok]
            axes[0].scatter(d.x[~ok],20*np.log10(raw) if db else raw,marker='x',s=8,
                            color=color,alpha=.38)
    axes[0].set_ylabel('Gain (dB)' if db else 'Amplitude ratio')
    if log:
        axes[0].set_yscale('log')
    axes[0].legend(ncol=min(3,len(series)),loc='best')
    axes[1].set(ylabel='Phase (deg)',xlabel=X)
    save(fig,name,title,sub)


def main_response(d):
    sub='A = 40°   /   k = 0.03 N m/rad   /   shaded band 2.2–2.9'
    pair('01_bode','One motor locked  ·  actual motor angle as input',
         [(d,'G11','Self  G₁₁'),(d,'G12','Cross  G₁₂')],sub,db=True)
    fig,ax=plt.subplots(figsize=(8,6.7))
    sel=d.x.between(2.2,2.9)
    line(ax,d.G12_re[sel],d.G12_im[sel],color=SHADE,lw=16,solid_capstyle='round')
    line(ax,d.G12_re,d.G12_im,color=BLUE)
    for x in (.5,2.2,2.9,4,5):
        a=d[d.x==x].iloc[0]
        ax.scatter(a.G12_re,a.G12_im,s=35,color=ORANGE,zorder=4)
        ax.annotate(f'{x:g}',(a.G12_re,a.G12_im),xytext=(-31,2),textcoords='offset points')
    ax.set_aspect('equal',adjustable='datalim')
    ax.set(xlabel='Re G₁₂',ylabel='Im G₁₂')
    save(fig,'02_nyquist','Cross response  ·  positive frequencies',sub+'   /   labels show ω/π')
    fig,ax=plt.subplots(figsize=(9,5.6))
    band(ax)
    zero(ax)
    line(ax,d.x,d.G12_re,label='Real',color=TEAL)
    line(ax,d.x,d.G12_im,label='Imaginary',color=ORANGE)
    ax.legend()
    ax.set(xlabel=X,ylabel='G₁₂')
    save(fig,'03_complex','Real and imaginary parts of G₁₂',sub)
    pair('04_modes','Simultaneous drive  ·  measured modal angles',
         [(d,'G_plus','In phase  (+)'),(d,'G_minus','Anti-phase  (−)')],sub)
    fig,axes=plt.subplots(3,1,figsize=(9,8),sharex=True)
    for ax in axes:
        band(ax)
    line(axes[0],d.x,d.H1_gain,color=BLUE,label='A1  |α / Θ₂|')
    line(axes[0],d.x,np.zeros(len(d)),color=GRAY,ls='--',label='Fixed yaw')
    axes[0].legend()
    axes[0].set_ylabel('Yaw gain')
    line(axes[1],d.x,np.degrees(d.plus_yaw),color=BLUE,label='In phase')
    line(axes[1],d.x,np.degrees(d.minus_yaw),color=ORANGE,label='Anti-phase')
    axes[1].set_ylabel('Yaw amplitude (deg)')
    axes[1].legend()
    line(axes[2],d.x,np.degrees(d.free_yaw_rate),color=TEAL)
    axes[2].set(ylabel='A1 mean rate (deg/s)',xlabel=X)
    save(fig,'05_yaw','Colony rotation  ·  periodic response and drift',sub)
    fig,axes=plt.subplots(2,1,figsize=(9,7.4))
    for ax in axes:
        for key,label,c in [('H1','H₁   yaw / drive',BLUE),('H2','H₂   paddle / yaw',TEAL),
                             ('G12','G₁₂   paddle / drive',ORANGE)]:
            if ax==axes[0]:
                line(ax,d.x,d[key+'_phase'],label=label,color=c)
            else:
                y=d[key+'_phase']
                line(ax,d.x,y-y[d.x==2.2].iloc[0],color=c)
    band(axes[0])
    axes[0].set(ylabel='Phase (deg)',xlabel=X)
    axes[0].legend(ncol=3)
    band(axes[1],2.1,3.)
    axes[1].set(ylabel='Change from 2.2 (deg)',xlabel=X,ylim=(-5.5,1))
    save(fig,'06_path','Phase along the yaw pathway',sub)
    pair('07_methods','Cross response from three excitation protocols',
         [(d,'G12','Mechanical lock'),(d,'PD12','PD hold · matrix inverse'),
          (d,'B12','Modal difference')],sub)


def variation(r):
    sub='One motor locked   /   × unsettled or below angle threshold   /   shaded band 2.2–2.9'
    pair('08_stiffness','Cross response by stiffness  ·  A = 40°',
         [(r[(r.A==40)&(r.k==k)],'G12',f'k = {k:g}') for k in (0,.001,.003,.01,.03,.1)],
         sub,log=True)
    pair('09_amplitude','Cross response by amplitude  ·  k = 0.03 N m/rad',
         [(r[(r.A==a)&(r.k==.03)],'G12',f'A = {a}°') for a in (3,10,20,40)],sub,log=True)


def prediction(t):
    fig,axes=plt.subplots(2,1,figsize=(10,8),sharex=True)
    for ax in axes:
        band(ax,2.16,2.94)
        zero(ax)
        line(ax,t.x,t.a1,'o-',ms=5,color=INK,lw=2.5,label='Archived Γ')
        ax.set_ylabel('First harmonic  a₁')
    for key,label,c in [('ideal','Mechanical G₁₂',BLUE),('sensor','PD → sensor',ORANGE),
                        ('mode_sensor','Two modes → sensor',TEAL)]:
        line(axes[0],t.x,t[key],'--',color=c,label=label)
    axes[0].legend(loc='upper left',ncol=2)
    axes[0].set_title('Predictions from independent protocols')
    line(axes[1],t.x,t.linear_q_a1,'--',color=PURPLE,label='Both actual motors × PD matrix')
    line(axes[1],t.x,t.sensor_reconstruction_a1,'o',mfc='white',ms=5,mec=TEAL,label='Both sensor phasors')
    axes[1].legend(loc='upper left')
    axes[1].set_title('Reconstruction using simultaneous-drive trajectories')
    axes[1].set_xlabel(X)
    save(fig,'10_prediction','Can a single cross response predict the coupling sign?',
         'A = 40°   /   k = 0.03 N m/rad   /   open loop, 16 relative phases per frequency')


def transition(d,t):
    closed=pd.read_csv(DATA/'closed_long.csv')
    fig,axes=plt.subplots(5,1,figsize=(10.5,12),sharex=True,
                          gridspec_kw={'height_ratios':[.81,.81,1.2,1.16,1.1]})
    r=d[d.x.between(2.15,2.95)]
    for ax in axes:
        band(ax,2.15,2.95)
        ax.xaxis.set_major_locator(MultipleLocator(.05))
    line(axes[0],r.x,r.G12_phase,color=BLUE)
    axes[0].set(ylabel='arg G₁₂ (deg)',title='A   Mechanical lock  /  phase')
    line(axes[1],r.x,r.G12_im,color=BLUE)
    axes[1].set(ylabel='Im G₁₂',title='B   Mechanical lock  /  imaginary part',ylim=(-.05,.006))
    for ax in axes[1:4]:
        zero(ax)
    line(axes[2],t.x,t.a1,'o-',color=INK,label='a₁  measured',ms=4)
    line(axes[2],t.x,t.a2,'s-',color=TEAL,label='a₂  measured',ms=4)
    line(axes[2],t.x,t.sensor,'--',color=ORANGE,label='a₁  PD → sensor prediction')
    axes[2].set(ylabel='Coefficient',title='C   Open loop  /  phase coupling')
    axes[2].legend(loc='upper left',ncol=3)
    crossing=pd.read_csv(DATA/'first_harmonic_tests.csv').iloc[-1]['zero']
    axes[2].axvline(crossing,color=INK,ls=':',lw=1.1,ymax=.68)
    axes[2].text(crossing+.01,.012,f'a₁ = 0 at {crossing:.3f}',fontsize=9)
    boundaries=pd.read_csv(DATA/'boundaries.csv')
    for row in boundaries.itertuples():
        axes[3].axvline(row.strong,color=GRAY,ls=':',lw=1.1)
        axes[3].text(row.strong+.008,.045,f'{row.strong:.3f}',fontsize=9)
    line(axes[3],t.x,t.in_closed,'o-',color=BLUE,ms=4,label='In phase')
    line(axes[3],t.x,t.anti_closed,'s-',color=ORANGE,ms=4,label='Anti-phase')
    axes[3].legend(ncol=2,loc='lower left')
    axes[3].set(ylabel='Growth rate (1/s)',title='D   Closed loop  /  local perturbation growth, σ = 5')
    axes[3].set_ylim(-.20,.08)
    for state,color,mark,label in [('in',BLUE,'o','In phase'),('anti',ORANGE,'s','Anti-phase'),
                                    ('unresolved',GRAY,'x','Unresolved')]:
        sel=closed[closed.state==state]
        axes[4].scatter(sel.w,sel.mean_pi.abs(),s=42,color=color,marker=mark,label=label,zorder=4)
    for row in t.itertuples():
        for y,count in [(0,row.n_in),(1,row.n_anti)]:
            if count:
                axes[4].text(row.x,.82 if y else .18,str(count),ha='center',va='center',fontsize=8)
    axes[4].set(ylabel='|Mean phase| / π',title='E   Closed loop  /  five initial phases, 480 s, σ = 5',
                xlabel=r'Open loop $\omega/\pi$   or   closed loop $\omega_0/\pi$   (s$^{-1}$)',
                ylim=(-.14,1.14),yticks=[0,.5,1])
    axes[4].legend(loc='center right',ncol=3)
    save(fig,'11_transition','Gait transition  ·  mechanics, coupling and closed-loop stability',
         'A = 40°   /   k = 0.03 N m/rad   /   shaded band 2.2–2.9   /   numbers in E count converged starts')


def waveforms():
    traces=pd.read_csv(DATA/'traces.csv')
    fig,axes=plt.subplots(3,3,figsize=(12,8.6),sharex='col',sharey='row')
    for j,x in enumerate((2.2,2.5,2.9)):
        d=traces[(traces.x==x)&(traces.case=='A1')]
        time=d.time-d.time.iloc[0]
        axes[0,j].set_title(f'ω/π = {x:.2f}')
        for i,keys in enumerate([('theta1','theta2'),('q1','q2'),('q1','yaw_detrended')]):
            for k,key in enumerate(keys):
                label={'theta1':'θ₁  locked','theta2':'θ₂','q1':'q₁','q2':'q₂','yaw_detrended':'α  detrended'}[key]
                y=d[key].copy()
                if key=='yaw_detrended':
                    y-=y.mean()
                line(axes[i,j],time,np.degrees(y),color=(TEAL,ORANGE)[k],label=label)
            if not j:
                axes[i,j].legend(ncol=2,loc='upper center',fontsize=8)
        axes[2,j].set_xlabel('Time in window (s)')
    for ax,label in zip(axes[:,0],['Drive (deg)','Paddles (deg)','Receiver & yaw (deg)']):
        ax.set_ylabel(label)
        ax.margins(y=.23)
    save(fig,'12_traces','One-sided excitation  ·  final two cycles',
         'A1   /   A = 40°   /   k = 0.03 N m/rad   /   yaw is centered after linear trend removal')


def decomposition():
    d=pd.read_csv(DATA/'force_harmonics.csv')
    fig,axes=plt.subplots(2,1,figsize=(10,8.4),sharex=True)
    for n,ax in enumerate(axes,1):
        band(ax,2.16,2.94)
        zero(ax)
        r=d[(d.fixed==0)&(d.order==n)]
        for key,label,c,style in [('fluid','Fluid',BLUE,'-'),('yaw_inertia','Yaw inertia',ORANGE,'-'),
                                  ('drive_inertia','Motor inertia',TEAL,'--'),
                                  ('passive_inertia','Paddle inertia',PURPLE,'--'),
                                  ('bias','Velocity bias',GRAY,':'),('sensor','Sum',INK,'o-')]:
            line(ax,r.x,r[key],style,color=c,label=label,ms=4)
        ax.set_ylabel('Contribution to a'+('₁' if n==1 else '₂'))
    axes[0].legend(ncol=3,loc='upper left')
    axes[1].set_xlabel(X)
    save(fig,'13_torque','Torque contributions to the phase harmonics',
         'Two active drives   /   projected along the measured orbit   /   no independent force interventions')


def coupling(t):
    d=pd.read_csv(DATA/'gamma_tests.csv')
    fig,axes=plt.subplots(2,2,figsize=(11.6,8.4))
    for ax,x in zip(axes.flat,[2.2,2.5,2.65,2.9]):
        r=d[d.x==x]
        a=t[t.x==x].iloc[0]
        u=np.linspace(-1,1,401)
        one=a.a1*np.sin(np.pi*u)
        line(ax,u,one,'--',color=BLUE,label='a₁ only')
        line(ax,u,one+a.a2*np.sin(2*np.pi*u),color=ORANGE,label='a₁ and a₂')
        ax.scatter(r.psi_pi,r.archived,s=24,color=INK,label='Archived Γ',zorder=4)
        ax.set(xlabel='ψ / π',ylabel='Γ(ψ)',title=f'ω/π = {x:g}',xticks=[-1,-.5,0,.5,1])
        zero(ax)
    axes[0,0].legend(loc='lower left',fontsize=8)
    save(fig,'14_gamma','Phase-coupling curves  ·  contribution of the second harmonic',
         'Negative local slope gives attraction in the weak-coupling model. The points use 16 initial phase offsets.')


def stability(t):
    clock=pd.read_csv(DATA/'clock.csv').sort_values('x')
    fig,axes=plt.subplots(3,1,figsize=(9.6,9.8),sharex=True)
    for ax in axes:
        band(ax,2.16,2.94)
        zero(ax)
    for branch,endpoint,color,name in [('in','0',BLUE,'In phase'),('anti','_pi',ORANGE,'Anti-phase')]:
        line(axes[0],t.x,t['slope'+endpoint],color=color,label=name+' · Γ derivative')
        line(axes[0],t.x,t[branch+'_weak']/.1,'o',color=color,mfc='white',ms=5,label=name+' · growth / σ')
        line(axes[1],t.x,t[branch+'_closed']/5,'o-',color=color,ms=4,label=name+' · growth / σ')
        line(axes[1],t.x,t['slope'+endpoint],'--',color=color,label=name+' · Γ derivative')
        v=clock[clock.branch==branch]
        line(axes[2],v.x,v.effective_x-v.x,'o-',ms=4,color=color,label=name)
    for ax in axes:
        ax.legend(ncol=2,loc='lower left',fontsize=8)
        ax.margins(y=.28)
    axes[0].set(title='Weak feedback  /  σ = 0.1',ylabel='Scaled growth')
    axes[1].set(title='Gait experiment  /  σ = 5',ylabel='Scaled growth')
    axes[2].set(title='Realized cycle speed near each branch  /  σ = 5',
                ylabel='(ω effective − ω₀) / π',xlabel='Nominal ω₀ / π  (s⁻¹)')
    save(fig,'15_stability','From open-loop slopes to closed-loop growth rates',
         'Negative growth indicates local attraction. Cycle speed uses the same time window as the perturbation fit.')


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    r=pd.read_csv(DATA/'response.csv')
    d=r[(r.k==.03)&(r.A==40)]
    t=pd.read_csv(DATA/'transition.csv')
    main_response(d)
    if len(r)>187:
        variation(r)
    prediction(t)
    transition(d,t)
    waveforms()
    decomposition()
    coupling(t)
    stability(t)
