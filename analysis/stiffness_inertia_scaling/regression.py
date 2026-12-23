"""Unweighted frequency-domain fits. SI units are used for all model errors."""
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from settings import D, LOCAL, tag
from reduce_grid import write

BASE=tag(1,1)
FREQ=['a1','spi','s0']
MODELS=['M1','M2','M3','M4']


def predict(log_lam,p):
    return np.exp(p[0]+log_lam@p[1:])


def estimate(X,y,model,ref):
    contrast=X[:,0]-X[:,1]
    if model in ('M1','M4'):
        z=np.exp(.5*contrast)
        c=ref if model=='M4' else (z@y)/(z@z)
        return np.array([np.log(c),.5,-.5])
    design=np.column_stack([np.ones(len(X)),X if model=='M2' else contrast])
    if np.linalg.matrix_rank(design)<design.shape[1]:
        raise ValueError('rank deficient')
    initial=np.linalg.lstsq(design,np.log(y),rcond=None)[0]
    result=least_squares(lambda p:np.exp(design@p)-y,initial,
                         jac=lambda p:np.exp(design@p)[:,None]*design,
                         ftol=1e-13,xtol=1e-13,gtol=1e-13)
    if not result.success:
        raise RuntimeError(result.message)
    p=result.x
    return p if model=='M2' else np.r_[p,-p[1]]


def score(y,est,prefix=''):
    diff=est-y
    total=np.sum((y-y.mean())**2)
    vals=dict(n=len(y),rmse=np.sqrt(np.mean(diff**2)),mape_pct=100*np.mean(abs(diff/y)),
              max_abs=max(abs(diff)),max_rel_pct=100*max(abs(diff/y)),
              r2=1-diff@diff/total if total else np.nan)
    return {prefix+k:v for k,v in vals.items()}


def mask(data,metric):
    if metric in FREQ:
        return data[metric+'_quality'].eq('ok')
    return data[metric].notna() & data.s0_quality.eq('ok') & data.spi_quality.eq('ok')


def regress(d):
    local=d.lk.between(*LOCAL[:2])&d.lj.between(*LOCAL[2:])
    reports=[]
    predictions=[]
    axes=[]
    baseline=d.set_index('key').loc[BASE]
    for metric in FREQ+['center','width']:
        ref=baseline[metric]*np.pi
        for region,scope in [('all',np.ones(len(d),bool)),('local',local)]:
            training=d[scope & mask(d,metric)]
            y=training[metric].to_numpy()*np.pi
            X=np.log(training[['lk','lj']].to_numpy())
            keep=training.key.ne(BASE).to_numpy()
            for model in MODELS:
                p=estimate(X,y,model,ref)
                fit=predict(X,p)
                cv=np.full(len(y),np.nan)
                for i in np.flatnonzero(keep):
                    sel=np.arange(len(y))!=i
                    cv[i]=predict(X[i],estimate(X[sel],y[sel],model,ref))
                result=dict(metric=metric,region=region,model=model,
                    prefactor_rad_s=np.exp(p[0]),prefactor_over_pi=np.exp(p[0])/np.pi,
                    C_dimensionless=np.exp(p[0])*np.sqrt(baseline.J/baseline.k)
                        if model in ('M1','M4') else np.nan,
                    alpha=p[1],beta=p[2],gamma=p[1] if model=='M3' else np.nan,
                    exponent_sum=p[1]+p[2])
                result.update(score(y,fit))
                result.update(score(y[keep],cv[keep],'cv_'))
                reports.append(result)
                for key,obs,yfit,held in zip(training.key,y,fit,cv):
                    predictions.append(dict(region=region,metric=metric,model=model,key=key,
                             measured=obs,fit=yfit,relative_pct=100*(yfit/obs-1),
                             held_out=held,held_out_rel_pct=100*(held/obs-1)))
        for axis in 'ABC':
            axis_rows=d[d.experiments.str.contains(axis)&mask(d,metric)]
            scale=axis_rows['lj' if axis=='B' else 'lk'].to_numpy()
            for bound in (np.inf,3 if axis=='B' else 1.5):
                sel=(scale<=bound)&(scale>=(.75 if axis=='A' and bound==1.5 else 0))
                t=scale[sel]
                obs=axis_rows[metric].to_numpy()[sel]*np.pi
                if len(t)<2:
                    continue
                exponent,log_c=np.polyfit(np.log(t),np.log(obs),1)
                theo={'A':.5,'B':-.5,'C':0}[axis]
                axes.append(dict(metric=metric,experiment=axis,region='all' if np.isinf(bound) else 'near',
                       low=t.min(),high=t.max(),exponent=exponent,prefactor_over_pi=np.exp(log_c)/np.pi,
                       observed_min=obs.min()/np.pi,observed_max=obs.max()/np.pi,
                       **score(obs,ref*t**theo)))
    write(reports,'models')
    write(predictions,'predictions')
    write(axes,'axes')


def transfer(d):
    """Predict every jointly changed setting from the two one-factor sweeps."""
    fits=[]
    rows=[]
    ratios=[]
    for metric in FREQ:
        good=d.loc[mask(d,metric)].copy()
        on_axis=good.lk.eq(1)|good.lj.eq(1)
        X=np.log(good[['lk','lj']].to_numpy())
        y=good[metric].to_numpy()*np.pi
        ref=good[good.key==BASE][metric].item()*np.pi
        for m in MODELS:
            p=estimate(X[on_axis],y[on_axis],m,ref)
            test=~on_axis
            pred=predict(X[test],p)
            fits.append(dict(metric=metric,model=m,n_train=on_axis.sum(),
                    prefactor_rad_s=np.exp(p[0]),alpha=p[1],beta=p[2],**score(y[test],pred)))
            for key,true,est in zip(good.key[test],y[test],pred):
                rows.append(dict(metric=metric,key=key,model=m,measured=true,prediction=est,
                                 relative_pct=(est/true-1)*100))
        for ratio,g in good.groupby((good.lk/good.lj).round(9)):
            if len(g)<2:
                continue
            ratios.append(dict(metric=metric,ratio=ratio,n=len(g),min_x=g[metric].min(),
                        max_x=g[metric].max(),max_over_min=g[metric].max()/g[metric].min(),
                        mean_x=g[metric].mean(),cases=' '.join(g.key)))
    write(fits,'axis_transfer')
    write(rows,'axis_predictions')
    write(ratios,'ratios')


def compare_feedback(d):
    g=pd.read_csv(D/'growth.csv')
    items=[]
    for (key,sigma,branch),group in g.groupby(['key','sigma','branch']):
        line=group.sort_values('tick')
        r=d[d.key==key].iloc[0]
        target='s0' if branch=='in' else 'spi'
        x=line.x.to_numpy()
        y=line.rate.to_numpy()
        hits=np.flatnonzero(y[:-1]*y[1:]<0)
        row=dict(key=key,sigma=sigma,branch=branch,open_x=r[target],open_quality=r[target+'_quality'],
                 fits=int(np.isfinite(y).sum()),probes=len(x),n_crossings=len(hits))
        if not len(hits):
            items.append(row)
        for i in hits:
            b=x[i]-y[i]*(x[i+1]-x[i])/(y[i+1]-y[i])
            eff=np.interp(b,x,line.effective_x)
            items.append(dict(row,nominal=b,effective=eff,left=x[i],right=x[i+1],
                              sign=np.sign(y[i+1]-y[i]),nominal_delta=b-r[target],
                              effective_delta=eff-r[target]))
    write(items,'feedback')


if __name__=='__main__':
    cond=pd.read_csv(D/'conditions.csv')
    regress(cond)
    transfer(cond)
    compare_feedback(cond)
