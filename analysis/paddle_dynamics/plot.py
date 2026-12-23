"""Generate publication figures from the stored measurements and transfer functions."""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
from identify import HERE, MODELS, read, holdout, predict, response

FIG = HERE/'figures'
FIG.mkdir(exist_ok=True)
RAW = read('response.csv')
D = RAW[RAW['A_deg'] == 3]
K = np.unique(D['k'])
M = {(m['k'], m['model']): m for m in json.loads((MODELS/'transfer.json').read_text())}
COLORS = ['#495666', '#1667ad', '#d96018', '#00917c', '#914c9e', '#b59314']
INK, BLUE, ORANGE, TEAL = '#172d40', COLORS[1], COLORS[2], COLORS[3]
FREQ = r'$\omega/\pi$  (s$^{-1}$)'
SPRING = r'$k$  (N m/rad)'
plt.rcParams.update({'font.size': 10, 'axes.titlesize': 11, 'axes.titleweight':'bold',
                     'figure.titlesize':15, 'figure.titleweight':'bold',
                     'text.color':INK, 'axes.labelcolor':INK, 'axes.edgecolor':'#a7b6c0',
                     'axes.spines.top':False, 'axes.spines.right':False, 'axes.grid':True,
                     'axes.axisbelow':True, 'grid.color':'#dfe6eb', 'grid.linewidth':.65,
                     'legend.frameon':False, 'lines.linewidth':1.8, 'pdf.fonttype':42})


def save(fig, name, title, legend=None, cols=4, pad=1.):
    fig.suptitle(title, x=.055, ha='left', y=.985)
    if legend is not None:
        artist, labels = legend.get_legend_handles_labels()
        fig.legend(artist, labels, ncol=cols, loc='upper center', bbox_to_anchor=(.5,.943),
                   handlelength=2.4, columnspacing=1.5)
    fig.tight_layout(rect=(.015,.01,.99,.90 if legend is not None else .97), h_pad=pad)
    for ext in ('png', 'pdf'):
        fig.savefig(FIG/(name+'.'+ext), dpi=190, bbox_inches='tight')
    plt.close(fig)


def bode():
    fig, axes = plt.subplots(2, 1, figsize=(10, 7.6), sharex=True)
    for k, color in zip(K, COLORS):
        r = D[D['k'] == k]
        for ax, y in zip(axes, (20*np.log10(r['gain']), r['phase_deg'])):
            ok = r['converged'] > 0
            ax.semilogx(r['omega_pi'][ok], y[ok], color=color, label=f'{k:g}')
            if not all(ok):
                ax.scatter(r['omega_pi'][~ok], y[~ok], color=color, marker='x', s=22)
    axes[0].set_ylabel(r'$20\,\log_{10}|G|$  (dB)')
    axes[1].set(yticks=np.arange(-180, 1, 30), ylabel='Phase  (deg)', xlabel=FREQ)
    axes[1].set_xticks([.25,.5,1,2,4,8], ['0.25','0.5','1','2','4','8'])
    axes[0].text(.57,.075, '×  Unsettled windows at k = 0', transform=axes[0].transAxes)
    save(fig, '01_bode', 'Bode response by spring stiffness  /  A = 3°', axes[0], 6)


def compare(imag=False):
    n = 1 if imag else 2
    fig, axes = plt.subplots(2*n, 3, figsize=(13, 7.4 if imag else 11))
    xx = np.linspace(.25, 8, 600)
    for i,k in enumerate(K):
        r = D[(D['k']==k) & (D['converged']==1)]
        test = holdout(r)
        row = (i//3)*n
        for j, ax in enumerate(axes[row:row+n,i%3]):
            def ordinate(g):
                if imag:
                    return g.imag
                return np.angle(g, deg=True) if j else abs(g)
            for kind, label, c, style in [('shared','Shared',ORANGE,'--'),
                                           ('physical','Independent',BLUE,'-')]:
                ax.plot(xx, ordinate(predict(M[k,kind], np.pi*xx)), style, color=c, label=label)
            y = ordinate(response(r))
            for sel, marker, col, label in [(~test, '.', INK, 'Measured · fit'),
                                             (test, 'o', TEAL, 'Measured · holdout')]:
                ax.plot(r['omega_pi'][sel], y[sel], marker, color=col, mfc='none',
                        ms=4, mew=.9, label=label)
            if not j:
                ax.set_title(f'k = {k:g}'+('  ·  limit active' if not k else ''), loc='left')
            ax.set(xticks=range(0,9,2), xlim=(0,8.2))
            if j == n-1:
                ax.set_xlabel(FREQ)
            if not i%3:
                ax.set_ylabel('Im G' if imag else ('Phase  (deg)' if j else 'Gain  |G|'))
    save(fig, '09_imaginary' if imag else '02_models',
         'Imaginary response  /  A = 3°' if imag else 'Physical models and measured response  /  A = 3°',
         axes[0,0])


def nyquist():
    fig, axes = plt.subplots(2, 3, figsize=(12,8))
    for ax,k in zip(axes.flat, K):
        r = D[(D['k']==k) & (D['converged']==1)]
        g = response(r)
        fit = predict(M[k,'physical'], np.linspace(.25,8,500)*np.pi)
        ax.plot(fit.real, fit.imag, '--', color=BLUE, label='Independent fit')
        ax.plot(g.real, g.imag, '.-', color=INK, lw=1.15, ms=3, label='Measured')
        ax.scatter(g[0].real, g[0].imag, s=48, facecolor='white', edgecolor=TEAL, lw=2,
                   zorder=4, label='Lowest settled frequency')
        ax.scatter(g[-1].real, g[-1].imag, color=ORANGE, marker='D', s=30, zorder=4, label='8π rad/s')
        ax.set(xlabel='Re G',ylabel='Im G')
        ax.set_title(f'k = {k:g}',loc='left')
        ax.set_aspect('equal', adjustable='datalim')
    save(fig,'03_nyquist','Nyquist loci  /  positive frequencies, A = 3°',axes[0,0])


def trends():
    cad = read('fluid.csv')[0]
    fig, ax = plt.subplots(figsize=(9.6,6.6))
    ks = K[1:]
    def param(key, name='physical'):
        return np.array([M[k,name]['parameters'][key] for k in ks])
    ax.axhspan(np.pi*8,100, color='#f3f0e9')
    ax.text(.001, 78, 'Above measured band', color='#80662d')
    ax.loglog(ks,param('wn'),'o-', color=BLUE,label='Independent')
    ax.loglog(ks,param('wn','shared'),'--',color=ORANGE,label='Shared')
    ax.loglog(ks,np.sqrt(ks/cad['J_cad']),':',color=INK,label='From CAD inertia')
    peaks = np.genfromtxt(MODELS/'peaks.csv', delimiter=',', names=True)
    hits = peaks[peaks['interior']==1]
    ax.scatter(hits['k'],hits['omega'],marker='D',color=TEAL,s=48,label='Measured peak',zorder=5)
    ax.set(xlabel=SPRING, ylabel='Angular frequency  (rad/s)', ylim=(6,100))
    ax.set_xticks(ks, [str(k) for k in ks])
    ax.set_yticks([8,10,15,20,30,50,80],[8,10,15,20,30,50,80])
    save(fig,'04_frequency','Undamped natural frequency and measured gain peaks',ax)
    fig, axes = plt.subplots(2,2,figsize=(10,7.5))
    for ax,key,scale in zip(axes.flat, ['J','a','c','b'],[1e5,1e5,1e4,1e4]):
        ax.semilogx(ks,scale*param(key),'o-',color=BLUE,label='Independent')
        ax.axhline(scale*param(key,'shared')[0],ls='--',color=ORANGE,label='Shared')
        if key in ('J','a'):
            ax.axhline(scale*cad[key+'_cad'],ls=':',color=INK,label='CAD mass matrix')
        unit = '10⁻⁵ kg m²' if key in ('J','a') else '10⁻⁴ N m s/rad'
        ax.set(xlabel=SPRING, ylabel=f'{key}  ({unit})')
        ax.set_xticks(ks, [str(k) for k in ks])
    save(fig,'05_parameters','Effective parameters  /  positive stiffness, A = 3°',axes[0,0])


def scores():
    scores = np.genfromtxt(MODELS/'metrics.csv',delimiter=',', names=True,dtype=None,encoding='utf-8')
    names = ['first','lead','constant','physical','quadratic','third','shared','clean']
    labels = ['1st · constant num.', '1st · affine num.', '2nd · constant num.', 'Physical · independent',
              '2nd · full num.', '3rd · full num.', 'Physical · shared', 'Shared · fit without limits']
    fig, axes = plt.subplots(1,2,figsize=(13,6.2), sharey=True)
    for ax, split in zip(axes,['train','test']):
        rows = scores[scores['split']==split]
        table = np.array([100*rows[rows['model']==name]['nrmse'] for name in names])
        ax.grid(False)
        ax.imshow(table, cmap='YlGnBu', norm=LogNorm(.5,100), aspect='auto')
        for (i,j), v in np.ndenumerate(table):
            ax.text(j,i,f'{v:.2f}',ha='center', va='center',color='white' if v>12 else INK)
        ax.set_xticks(range(6),[f'{k:g}' for k in K])
        ax.set_yticks(range(len(names)),labels)
        ax.set_title('Fit frequencies' if split=='train' else 'Held-out frequencies')
        ax.set_xlabel(SPRING)
    save(fig,'06_error','Complex NRMSE  /  percent, lower is better')


def traces():
    data = read('traces.csv')
    fig, axes = plt.subplots(2,3,figsize=(13,7.4))
    for ax, k, x in zip(axes.flat,K,[8,2.75,4.75,8,8,8]):
        r = data[(data['k']==k)&(data['omega_pi']==x)]
        for name, label, c, style in [('ref_rad','Target',INK,'--'), ('theta_rad','Measured θ',BLUE,'-'),
                                      ('q_rad','Relative q',ORANGE,'-')]:
            ax.plot(r['time_s']-r['time_s'][0],np.degrees(r[name]),style,color=c,label=label)
        if k==0:
            ax.axhline(-np.degrees(.3927),color=TEAL,ls=':',label='Lower limit')
        ax.set(xlabel='Time in window  (s)',ylabel='Angle  (deg)')
        ax.set_title(f'k = {k:g}   /   ω/π = {x:g}',loc='left')
    save(fig,'07_traces','Last three cycles  /  A = 3°',axes[0,0])


def amplitude():
    fig, axes = plt.subplots(4,3,figsize=(13,11))
    for i,k in enumerate(K):
        extra = RAW[(RAW['k']==k)&(RAW['A_deg']!=3)]
        row = 2*(i//3)
        for j, key in enumerate(['gain','phase_deg']):
            ax = axes[row+j, i%3]
            for amp, color, marker in zip([1,3,5,10],[TEAL,BLUE,ORANGE,COLORS[4]],'os^D'):
                r = RAW[(RAW['k']==k)&(RAW['A_deg']==amp)&np.isin(RAW['omega_pi'],extra['omega_pi'])]
                ax.plot(r['omega_pi'], r[key], color=color, lw=1., alpha=.65)
                good = r['converged']==1
                ax.plot(r['omega_pi'][good],r[key][good],marker,color=color,ms=5,label=f'{amp}°')
                ax.plot(r['omega_pi'][~good],r[key][~good],'x',color=color,ms=7)
            ax.set(xticks=range(0,9,2))
            if not i%3:
                ax.set_ylabel('Phase  (deg)' if j else 'Gain  |G|')
            if j:
                ax.set_xlabel(FREQ)
            else:
                ax.set_title(f'k = {k:g}'+('  ·  × unsettled' if not k else ''),loc='left')
    save(fig,'08_amplitude','Amplitude dependence  /  selected frequencies',axes[0,0])


def drift():
    blocks = read('blocks.csv')
    fig, axes = plt.subplots(2,2,figsize=(11,7.7))
    d = D[D['k']==0]
    for x,c in zip([.25,1.25,2.75,8.],COLORS[1:]):
        b = blocks[(blocks['k']==0)&(blocks['A_deg']==3)&(blocks['omega_pi']==x)]
        axes[0,0].plot(b['block']*16,b['mean_q_deg'],'.-',color=c,label=f'ω/π = {x:g}')
        axes[0,1].plot(b['block']*16,b['gain'],'.-',color=c)
    for ax, title, unit in zip(axes[0],['Block mean','Block gain'],['Mean q  (deg)','Gain  |G|']):
        ax.set(xscale='log',xlabel='Cycles elapsed', ylabel=unit)
        ax.set_title(title,loc='left')
    for ax, y, title, unit in zip(axes[1],[d['drift_deg_cycle'],100*d['paddle_rate']],
                                  ['Final mean drift','Final limit duty'],
                                  ['Drift  (deg/cycle)','Steps beyond range  (%)']):
        ok = d['converged']==1
        ax.plot(d['omega_pi'][ok],y[ok],'.',color=BLUE)
        ax.plot(d['omega_pi'][~ok],y[~ok],'x',color=ORANGE,label='Unsettled')
        ax.legend()
        ax.set(xlabel=FREQ,ylabel=unit)
        ax.set_title(title,loc='left')
    save(fig,'10_drift','Zero stiffness  /  drift and range limits, A = 3°',axes[0,0])


if __name__ == '__main__':
    bode()
    compare()
    nyquist()
    trends()
    scores()
    traces()
    amplitude()
    compare(imag=True)
    drift()
