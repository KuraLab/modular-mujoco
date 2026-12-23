"""Evaluate cancellation, empirical scaling and finite-time feedback estimates."""
import numpy as np
import pandas as pd
from summarize import D, PARTS, roots, write


def cancellation(h,c):
    result=[]
    for r in c.query("metric=='a1'").itertuples():
        g=h[h.key==r.key]
        pair=g.fluid1+g.yaw_inertia1
        matches=[v for i,v in roots(g.x.to_numpy(),pair.to_numpy()) if
                 g.status.iloc[i:i+2].eq('ok').all() and pair.iloc[i+1]>pair.iloc[i]]
        v=min(matches,key=lambda t: abs(r.x-t),default=np.nan)
        row=dict(key=r.key,status=r.status,direction=r.direction,x=r.x,
                 two_term_zero=v,shift=v-r.x)
        for name in PARTS:
            row[name]=np.interp(r.x,g.x,g[name+'1'])
        row['two_term_sum']=row['fluid']+row['yaw_inertia']
        row['other_sum']=sum(row[n] for n in PARTS if n not in ('fluid','yaw_inertia'))
        result.append(row)
    write(result,'balance')


def scaling(c,m):
    result=[]
    for family in ['rho','J']:
        mm=m[((m.J==1) if family=='rho' else (m.rho==1)) & (m.rho>0)].set_index('key')
        for metric in ['a1','spi','s0']:
            sign='down' if metric=='spi' else 'up'
            sub=c[(c.metric==metric)&(c.status=='ok')&c.key.isin(mm.index)&(c.direction==sign)]
            sub=sub[~sub.key.duplicated(keep=False)]
            y=sub.x.to_numpy()
            x=mm.loc[sub.key,family].to_numpy()
            if len(x)<3:
                continue
            b,a=np.polyfit(np.log(x),np.log(y),1)
            pred=np.exp(a)*x**b
            loo=[]
            for j in range(len(x)):
                keep=np.arange(len(x))!=j
                poly=np.polyfit(np.log(x[keep]),np.log(y[keep]),1)
                loo.append(np.exp(np.polyval(poly,np.log(x[j]))))
            result.append(dict(family=family,metric=metric,N=len(x),low=x.min(),high=x.max(),
                    C=np.exp(a),exponent=b,rmse=np.sqrt(np.mean((y-pred)**2)),
                    max_error=max(abs(y-pred)),loo_max_error=max(abs(y-loo)),
                    cases=' '.join(sub.key)))
    write(result,'scaling')


def feedback(c):
    measured=pd.read_csv(D/'growth.csv')
    out=[]
    for (key,branch,sigma),g in measured.groupby(['key','branch','sigma']):
        s=g.sort_values('x')
        x=s.x.to_numpy()
        y=s.rate.to_numpy()
        metric='s0' if branch=='in' else 'spi'
        pred=c.query("key==@key and metric==@metric and status!='unsettled'")
        found=list(roots(x,y))
        for i,b in found or [(0,np.nan)]:
            near=min(pred.x,key=lambda x: abs(x-b),default=np.nan)
            eff=np.interp(b,x,s.effective_x)
            out.append(dict(key=key,branch=branch,sigma=sigma,predicted=near,
                       quality=pred.iloc[0].status if len(pred) else 'missing',
                       nominal=b,effective=eff,shift=b-near,effective_shift=eff-near,
                       left=x[i] if found else np.nan,right=x[i+1] if found else np.nan,
                       direction=('up' if y[i+1]>y[i] else 'down') if found else 'unresolved',
                       fits=int(s.rate.notna().sum())))
    write(out,'feedback')


if __name__=='__main__':
    table=pd.read_csv(D/'harmonics.csv')
    cross=pd.read_csv(D/'crossings.csv')
    cancellation(table,cross)
    scaling(cross,pd.read_csv(D/'mass.csv').query('pose==0'))
    feedback(cross)
