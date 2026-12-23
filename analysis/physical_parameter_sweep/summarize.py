"""Phase reduction, equilibria, torque attribution, threshold and interval tables."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from numpy.polynomial import Polynomial

HERE=Path(__file__).resolve().parent
D=HERE/'data'
sys.path.insert(0,str(HERE.parent/'cross_frequency_response'))
from analyze import fourier

PARTS='fluid bias yaw_inertia passive_inertia constraint drive_inertia clip'.split()
METRICS=['a1','s0','spi','fd0','fdpi']
ORD=np.arange(1,8)
WEAK=1e-4


def write(rows,name):
    df=pd.DataFrame(rows)
    df.to_csv(D/(name+'.csv'),index=False,float_format='%.13g')
    return df


def interior(a):
    # sin(n psi)/sin(psi) = U_(n-1)(cos(psi)), excluding the two endpoints.
    x=Polynomial([0,1])
    prev,now=Polynomial([0]),Polynomial([1])
    poly=prev
    for v in a:
        poly+=v*now
        prev,now=now,2*x*now-prev
    for z in poly.roots():
        if abs(z.imag)<1e-9 and abs(z.real)<1-1e-10:
            psi=np.arccos(z.real)
            slope=(a*ORD)@np.cos(ORD*psi)
            for sign in [-1,1]:
                yield sign*psi/np.pi,slope


def summarize(trials):
    records=[]
    eq=[]
    for (key,x),group in trials.groupby(['key','x']):
        if len(group)<20:
            continue
        r=group.sort_values('ip')
        np.testing.assert_array_equal(r.ip,np.arange(20))
        p=r.psi_pi.to_numpy()[:16]*np.pi
        gamma=r.gamma.to_numpy()
        a=fourier(p,gamma[:16])
        s0=ORD@a
        spi=(ORD*(-1)**ORD)@a
        fd0=(gamma[17]-gamma[16])/(.05*np.pi)
        fdpi=(gamma[19]-gamma[18])/(.05*np.pi)
        even=(gamma[:16]+gamma[(-np.arange(16))%16])/2
        strength=abs(gamma[:16]-even).max()
        status='unsettled' if not r.steady.iloc[:16].all() else ('weak' if strength<WEAK else 'ok')
        state=('both' if spi<0 else 'in') if s0<0 else ('anti' if spi<0 else 'other')
        row=dict(key=key,x=x,status=status,state=state,n_failed=(1-r.steady).sum(),
                 fd_ok=int(r.steady.iloc[16:].all()),s0=s0,spi=spi,fd0=fd0,fdpi=fdpi,
                 strength=strength,even_max=max(abs(even)),even_dc=even.mean(),
                 even_ratio=max(abs(even))/max(strength,1e-18),max_dg=r.dg.max(),
                 max_dv=r.dv.max(),max_drift=r.yaw_drift.abs().max(),
                 max_rom=r[['rom1','rom2']].to_numpy().max(),
                 max_speed=r[['speed1','speed2']].to_numpy().max(),
                 max_torque=r[['torque1','torque2']].to_numpy().max())
        row.update(zip([f'a{i}' for i in ORD],a))
        row.update(zip([f'cos{i}' for i in range(1,9)],
                       np.cos(np.outer(np.arange(1,9),p))@even/[8]*np.r_[[1]*7,.5]))
        force=fourier(p,r[PARTS].to_numpy()[:16])
        for n in [1,2]:
            row.update(zip([f'{term}{n}' for term in PARTS],force[n-1]))
            row[f'error{n}']=a[n-1]-sum(force[n-1])
        for psi,s in interior(a):
            eq.append(dict(key=key,x=x,status=status,psi_pi=psi,slope=s,
                           stability='stable' if s<0 else 'unstable' if s>0 else 'neutral'))
        records.append(row)
    write(eq,'interior')
    return write(records,'harmonics')


def roots(x,y):
    for i in range(len(x)-1):
        if y[i]*y[i+1]<0 or y[i]==0:
            if y[i]!=y[i+1]:
                yield i,x[i]-y[i]*(x[i+1]-x[i])/(y[i+1]-y[i])


def boundaries(h):
    crossings=[]
    regions=[]
    overview=[]
    for key,r in h.groupby('key'):
        x=r.x.to_numpy()
        for name in METRICS:
            y=r[name].to_numpy()
            found=[]
            for i,b in roots(x,y):
                pair=r.iloc[i:i+2]
                ok=pair.status.eq('ok').all() and (not name.startswith('fd') or pair.fd_ok.all())
                status='ok' if ok else 'unsettled' if (pair.status.eq('unsettled').any() or
                            (name.startswith('fd') and not pair.fd_ok.all())) else 'weak'
                crossings.append(dict(key=key,metric=name,x=b,left=x[i],right=x[i+1],
                                 direction='up' if y[i+1]>y[i] else 'down',status=status))
                found.append((b,status))
            overview.append(dict(key=key,metric=name,n_raw=len(found),n_ok=sum(s=='ok' for _,s in found),
                n_unsettled=(r.status=='unsettled').sum(),n_weak=(r.status=='weak').sum(),
                min_value=y.min(),max_value=y.max(),low_sign=np.sign(y[0]),high_sign=np.sign(y[-1]),
                coverage='incomplete' if not r.status.eq('ok').all() else
                         'crossing' if found else 'no_crossing_in_band'))
        for method,col1,col2 in [('Fourier','s0','spi'),('direct','fd0','fdpi')]:
            knots=sorted(set([*x,*[v for c in (col1,col2) for _,v in roots(x,r[c].to_numpy())]]))
            pieces=[]
            for l,u in zip(knots,knots[1:]):
                mid=(l+u)/2
                if max(np.interp(mid,x,r[c]) for c in (col1,col2))>=0:
                    continue
                i=np.searchsorted(x,mid)
                pair=r.iloc[i-1:i+1]
                ok=pair.status.eq('ok').all() and (method=='Fourier' or pair.fd_ok.all())
                if pieces and pieces[-1][1]==l:
                    pieces[-1][1]=u
                    pieces[-1][2]&=ok
                else:
                    pieces.append([l,u,ok])
            for lo,hi,ok in pieces:
                regions.append(dict(key=key,method=method,lo=lo,hi=hi,width=hi-lo,
                               center=(lo+hi)/2,valid=int(ok),censored=int(lo==x[0] or hi==x[-1])))
    write(overview,'coverage')
    return write(crossings,'crossings'),write(regions,'bistable')


def projections(trials):
    # Exact symmetric split of Delta (A cos phase) on the shared coarse grid.
    cells=trials[(trials.tick%10==0)&(trials.ip<16)].set_index(['tick','ip','key']).sort_index()
    base=cells.xs('base',level='key')
    out=[]
    for (key,tick),r in cells.groupby(level=['key','tick']):
        if len(r)!=16 or key=='base':
            continue
        b=base.loc[tick]
        proj=np.sin(r.psi_pi.to_numpy()*np.pi)[:,None]*np.array([-1,1])/(8*4*.03*.3927)
        for name in ['fluid','yaw_inertia']:
            def vals(df):
                amp=df[[name+i+'_amp' for i in '12']].to_numpy()
                angle=df[[name+i+'_deg' for i in '12']].to_numpy()
                return amp,np.cos(np.deg2rad(angle))
            v0,c0=vals(b)
            v,c=vals(r)
            # With zero amplitude no phase is observable. Hold the other phase fixed.
            c=np.where(np.isnan(c),c0,c)
            c0=np.nan_to_num(np.where(np.isnan(c0),c,c0))
            c=np.nan_to_num(c)
            amp=np.sum(proj*(v-v0)*(c+c0)/2)
            phase=np.sum(proj*(v+v0)*(c-c0)/2)
            change=np.sin(r.psi_pi.to_numpy()*np.pi)@(r[name].to_numpy()-b[name].to_numpy())/8
            assert abs(change-amp-phase)<1e-10
            out.append(dict(key=key,x=tick/100,term=name,amplitude=amp,phase=phase,
                            total=change,valid=int(r.steady.all() and b.steady.all())))
    write(out,'projection')


if __name__=='__main__':
    trials=pd.read_csv(D/'trials.csv')
    h=summarize(trials)
    c,b=boundaries(h)
    projections(trials)
    print(h.groupby(['key','status']).size().unstack())
    print(c[c.metric.isin(METRICS[:3])].to_string(index=False))
    print(b.query("method=='Fourier'"))
