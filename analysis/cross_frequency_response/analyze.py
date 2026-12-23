"""MIMO fundamental responses and explicit tests against archived gait measurements."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
DATA=HERE/'data'
GAIT=HERE.parent/'gait/results/data'
FLOOR=np.radians(.005)  # flag tiny angle harmonics
KEYS=['k','A','x']


def z(r,key):
    return r[key+'_re'].to_numpy()+1j*r[key+'_im'].to_numpy()


def save(frame,file):
    frame.to_csv(DATA/file,index=False,float_format='%.12g')


def roots(x,y,ok):
    result=[]
    for j in np.flatnonzero(ok[1:] & ok[:-1] & (y[1:]*y[:-1]<0)):
        result.append(x[j]-y[j]*(x[j+1]-x[j])/(y[j+1]-y[j]))
    return result


def describe(label,values,valid,x,k,A):
    gain=abs(values)
    phase=np.full(len(x),np.nan)
    slope=phase.copy()
    peaks=[]
    for part in np.split(np.arange(len(x)),np.flatnonzero(np.diff(valid))+1):
        if not valid[part[0]]:
            continue
        phase[part]=np.degrees(np.unwrap(np.angle(values[part])))
        if len(part)>2:
            inner=part[1:-1]
            slope[inner]=np.gradient(phase[part],np.pi*x[part])[1:-1]
            peaks.extend(inner[(gain[inner]>gain[inner-1]) & (gain[inner]>gain[inner+1])])
    result=dict(k=k,A=A,signal=label,valid=valid.sum(),points=len(x))
    if valid.any():
        i=np.argmax(np.where(valid,gain,-np.inf))
        result.update(max_x=x[i],max_gain=gain[i],peak_x=x[i] if i in peaks else np.nan,
                      peak_gain=gain[i] if i in peaks else np.nan)
    if peaks:
        j=max(peaks,key=lambda j:gain[j])
        result.update(local_x=x[j],local_gain=gain[j],n_local=len(peaks))
    if np.isfinite(slope).any():
        j=np.nanargmax(abs(slope))
        result.update(slope=slope[j],slope_x=x[j])
    band=(x>=2.2)&(x<=2.9)
    if valid[band].all():
        result['delta_deg']=phase[band][-1]-phase[band][0]
    zeros=roots(x,values.imag,valid)
    result['imag_zeros']='|'.join(f'{v:.7f}' for v in zeros)
    return phase,slope,result


def identify(r):
    cases={c:d.sort_values('x') for c,d in r.groupby('case')}
    a,b,p,t,u,v,y=[cases[c] for c in ('A1','A2','P1','P2','B1','B2','Y')]
    x=a.x.to_numpy()
    assert len(x)==187 and all(np.array_equal(d.x,x) for d in cases.values())
    k,A=a.k.iloc[0],a.A.iloc[0]
    amp=np.radians(A)
    # Reference at the recorded CPG phase. The applied command leads this by one step.
    cmd=amp*np.exp(1j*np.pi*x*a.dt.to_numpy())
    result={name:a[name].to_numpy() for name in KEYS}
    summary=[]
    def good(*trials):
        return np.logical_and.reduce([r.stable.to_numpy().astype(bool) for r in trials])
    def add(key,g,ok):
        use=ok & np.isfinite(g) & (abs(g)>1e-11)
        phase,slope,metrics=describe(key,g,use,x,k,A)
        result.update({key+'_re':g.real,key+'_im':g.imag,key+'_gain':abs(g),
                       key+'_phase':phase,key+'_slope':slope,key+'_ok':use.astype(int),
                       key+'_window_phase':np.where(abs(g)>1e-14,np.angle(g,deg=True),np.nan)})
        summary.append(metrics)
    def ratio(key,d,num,den):
        numerator,denominator=z(d,num),z(d,den)
        g=np.divide(numerator,denominator,out=np.full(len(x),np.nan+0j),where=abs(denominator)>1e-12)
        add(key,g,good(d)&(abs(numerator)>=FLOOR)&(abs(denominator)>=FLOOR))
        return g
    g12=ratio('G12',a,'q1','theta2')
    g22=ratio('G22',a,'q2','theta2')
    g21=ratio('G21',b,'q2','theta1')
    g11=ratio('G11',b,'q1','theta1')
    ratio('H1',a,'yaw','theta2')
    ratio('H2',a,'q1','yaw')
    ratio('G12_fixed_yaw',y,'q1','theta2')
    result['reciprocity']=abs(g12-g21)
    result['self_mismatch']=abs(g11-g22)
    result['free_yaw_rate']=a.yaw_rate.to_numpy()
    # Order the independent columns by which motor receives the command.
    def columns(key):
        return np.array([[z(t,key+'1'),z(p,key+'1')],[z(t,key+'2'),z(p,key+'2')]]).transpose(2,0,1)
    U,Q=columns('theta'),columns('q')
    cond=np.linalg.cond(U)
    result['condition']=cond
    G=Q@np.linalg.inv(U)
    for i in range(2):
        for j in range(2):
            add(f'PD{i+1}{j+1}',G[:,i,j],good(p,t)&(cond<100)&(abs(G[:,i,j])*amp>=FLOOR))
    add('G12_ref',z(p,'q1')/amp,good(p)&(abs(z(p,'q1'))>=FLOOR))
    add('H12_sensor',z(p,'S1')/amp,good(p)&(abs(z(p,'S1'))>=FLOOR/(2*a.limit.iloc[0])))
    add('G12_command',z(p,'q1')/cmd,good(p)&(abs(z(p,'q1'))>=FLOOR))
    modes=[]
    for d,s,label in [(u,1,'plus'),(v,-1,'minus')]:
        def mode(key,sign=s):
            return (z(d,key+'1')+sign*z(d,key+'2'))/2
        h=mode('q')/mode('theta')
        modes.append(h)
        add('G_'+label,h,good(d)&(abs(mode('q'))>=FLOOR)&(abs(mode('theta'))>=FLOOR))
        result[label+'_leakage']=abs(mode('theta',-s)/mode('theta'))
        result[label+'_yaw']=abs(z(d,'yaw'))
        add('sensor_'+label,mode('S')/amp,good(d)&(abs(mode('S'))>FLOOR/(2*a.limit.iloc[0])))
    plus,minus=modes
    for key,g in [('B11',(plus+minus)/2),('B12',(plus-minus)/2)]:
        add(key,g,good(u,v)&(abs(g)*amp>=FLOOR))
    result['B12_error']=abs((plus-minus)/2-g12)
    result['PD12_error']=abs(G[:,0,1]-g12)
    for key in ['fluid','spring','bias','Mqa','Mqq','constraint','Mqt','yaw_v','yaw_a']:
        # Separate complex components per unit actual drive for the A1 torque budget.
        h=z(a,key)/z(a,'theta2')
        result[key+'_re']=h.real
        result[key+'_im']=h.imag
    return pd.DataFrame(result),summary


def fourier(phase,gamma):
    orders=np.arange(1,8)
    basis=phase[:,None]*orders
    return (2/len(phase))*np.sin(basis).T@gamma


def coupling(response):
    raw=pd.read_csv(GAIT/'open.csv')
    closed=pd.read_csv(GAIT/'closed.csv')
    growth=pd.read_csv(GAIT/'growth.csv')
    slopes=pd.read_csv(GAIT/'slopes.csv')
    replay=pd.read_csv(DATA/'replay.csv')
    primary=response.query('k==.03 & A==40').copy()
    A=np.radians(40)
    lim=float(pd.read_csv(DATA/'trials.csv',nrows=1).limit.iloc[0])
    primary['ideal']=A*primary.G12_im/(2*lim)
    primary['pd_angle']=A*primary.G12_ref_im/(2*lim)
    primary['sensor']=-A*primary.H12_sensor_im
    primary['mode_sensor']=-A*(primary.sensor_plus_im-primary.sensor_minus_im)/2
    save(primary[['x','ideal','pd_angle','sensor','mode_sensor']],'predictions.csv')
    harmonics=[]
    for (grid,k,x),r in raw[raw.grid.isin(['open_coarse','open_fine'])].groupby(['grid','k','w']):
        assert len(r)==16
        phi=r.psi0.to_numpy()*np.pi
        a=fourier(phi,r.gamma.to_numpy())
        n=np.arange(1,8)
        row=dict(grid=grid,k=k,x=x,**{f'a{i}':v for i,v in enumerate(a,1)})
        row.update(slope0=n@a,slope_pi=(n*(-1.)**n)@a,
                   two0=a[0]+2*a[1],two_pi=-a[0]+2*a[1],
                   residual_rms=np.mean((r.gamma-np.sin(phi[:,None]*n)@a)**2)**.5)
        harmonics.append(row)
    coef=pd.DataFrame(harmonics)
    save(coef,'fourier.csv')
    fine=coef[coef.grid=='open_fine'].merge(primary,on='x',validate='1:1')
    detail=[]
    saved=[]
    for _,r in fine.iterrows():
        d=replay[replay.x==r.x].copy().sort_values('psi_pi')
        assert len(d)==16
        phi=d.psi_pi.to_numpy()*np.pi
        rot=np.exp(-1j*phi)
        # Exact time-average from the two sensor fundamentals, relative to each CPG.
        def avg(y1,y2):
            return (y1-rot*y2).real/2
        def gamma_q(y1,y2):
            return -avg(y1,y2)/(2*lim)
        def coef_pd(i,j):
            return complex(r[f'PD{i}{j}_re'],r[f'PD{i}{j}_im'])
        d['sensor_reconstruction']=avg(z(d,'S1'),z(d,'S2'))
        d['unclipped']=gamma_q(z(d,'q1'),z(d,'q2'))
        # Actual two-drive motor phasors, but the single-drive PD paddle matrix.
        th1,th2=z(d,'theta1'),z(d,'theta2')
        d['linear_q']=gamma_q(coef_pd(1,1)*th1+coef_pd(1,2)*th2,
                             coef_pd(2,1)*th1+coef_pd(2,2)*th2)
        d['predicted']=r.sensor*np.sin(phi)
        d['two_terms']=r.a1*np.sin(phi)+r.a2*np.sin(2*phi)
        saved.append(d)
        row={key:r[key] for key in ['x','ideal','pd_angle','sensor','mode_sensor',
              'a1','a2','a3','a4','a5','a6','a7','two0','two_pi','slope0','slope_pi']}
        for name in ('sensor_reconstruction','unclipped','linear_q'):
            a=fourier(phi,d[name].to_numpy())
            row[name+'_a1'],row[name+'_a2']=a[:2]
        row['max_speed_rate']=d[['speed1','speed2']].to_numpy().max()
        for branch in ('in','anti'):
            for sigma in (.1,5):
                hit=growth.query("grid=='probes' & branch==@branch & sigma==@sigma & w==@r.x")
                row[branch+('_weak' if sigma==.1 else '_closed')]=hit.rate.iloc[0]
            nearby=slopes.query('k==.03 & w==@r.x')
            row[branch+'_direct']=nearby[branch+'_slope'].iloc[0] if len(nearby) else np.nan
        sub=closed.query("grid=='long' & w==@r.x")
        for state in ('in','anti','unresolved'):
            row['n_'+state]=(sub.state==state).sum()
        detail.append(row)
    save(pd.concat(saved),'gamma_tests.csv')
    save(pd.DataFrame(detail),'transition.csv')
    save(closed.query("grid=='long'")[['w','psi0','mean_pi','state','R','mean_domega']],'closed_long.csv')


def compare_boundaries():
    t=pd.read_csv(DATA/'transition.csv')
    clock=pd.read_csv(DATA/'clock.csv').sort_values('x')
    def crossing(y):
        ok=np.isfinite(y)
        values=roots(t.x.to_numpy(),y.to_numpy(),ok.to_numpy())
        return values[0] if values else np.nan
    rows=[]
    for key in ('ideal','sensor','mode_sensor','linear_q_a1','sensor_reconstruction_a1','a1'):
        diff=t[key]-t.a1
        rows.append(dict(model=key,zero=crossing(t[key]),rmse=np.sqrt(np.mean(diff**2)),
                         sign_matches=sum(np.sign(t[key])==np.sign(t.a1))))
    save(pd.DataFrame(rows),'first_harmonic_tests.csv')
    rows=[]
    for branch,end in [('in','0'),('anti','_pi')]:
        c=clock[clock.branch==branch]
        slope=crossing(t['slope'+end])
        strong=crossing(t[branch+'_closed'])
        realized=np.interp(strong,c.x,c.effective_x)
        rows.append(dict(branch=branch,two_terms=crossing(t['two'+end]),seven_terms=slope,
                         weak=crossing(t[branch+'_weak']),strong=strong,effective=realized,
                         nominal_gap=strong-slope,realized_gap=realized-slope))
    save(pd.DataFrame(rows),'boundaries.csv')


def force_budget():
    raw=pd.read_csv(DATA/'force_trials.csv')
    observed=pd.read_csv(DATA/'gamma_tests.csv')
    totals=[]
    traces=[]
    terms=['sensor','unclipped','fluid','bias','yaw_inertia','passive_inertia','constraint','drive_inertia']
    for (fixed,x),r in raw.groupby(['fixed','x']):
        # Exchange symmetry maps phi_2's contribution to phi_1 at -psi.
        r=r.sort_values('psi_pi')
        assert len(r)==16
        phi=r.psi_pi.to_numpy()*np.pi
        response=r[terms].to_numpy()
        gamma=response-response[(-np.arange(16))%16]
        comp=pd.DataFrame(gamma,columns=terms)
        comp['x']=x
        comp['psi_pi']=r.psi_pi.to_numpy()
        comp['fixed']=fixed
        if not fixed:
            ref=observed[observed.x==x].sort_values('psi_pi').archived.to_numpy()
            comp['replay_error']=gamma[:,0]-ref
        traces.append(comp)
        for n,values in enumerate(fourier(phi,gamma),1):
            row=dict(fixed=fixed,x=x,order=n,**dict(zip(terms,values)))
            row['inertia']=sum(row[j] for j in ['yaw_inertia','passive_inertia','drive_inertia'])
            row['clip']=row['sensor']-row['unclipped']
            totals.append(row)
    save(pd.DataFrame(totals),'force_harmonics.csv')
    save(pd.concat(traces),'force_gamma.csv')


def measurements():
    index=KEYS+['case']
    raw=pd.read_csv(DATA/'trials.csv',float_precision='round_trip')
    if (DATA/'extended.csv').exists():
        extra=pd.read_csv(DATA/'extended.csv',float_precision='round_trip')
        assert not extra.duplicated(index).any()
        raw=raw.set_index(index)
        raw.update(extra.set_index(index))
        raw=raw.reset_index()
    return raw


def main(primary=False):
    raw=measurements()
    if primary:
        raw=raw.query('k==.03 & A==40')
    assert not raw.duplicated(KEYS+['case']).any()
    parts,summaries=[],[]
    for _,r in raw.groupby(['k','A']):
        part,summary=identify(r)
        parts.append(part)
        summaries.extend(summary)
    response=pd.concat(parts,ignore_index=True)
    save(response,'response.csv')
    save(pd.DataFrame(summaries),'summary.csv')
    coupling(response)
    force_budget()
    compare_boundaries()
    print(len(raw),'trials;',raw.stable.sum(),'settled;',len(response),'frequencies')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--primary',action='store_true')
    main(p.parse_args().primary)
