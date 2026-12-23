"""Frequency metrics, complex least squares, and cross-validation for each sweep."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE/'data'
sys.path.insert(0,str(HERE.parent))
import identify as ident

KEYS = ['case','lam','beta','A']
SIGNALS = ('paddle','motor','total')


def crossings(x, y, valid):
    # Negative-going and positive-going crossings of -90 degrees modulo 360.
    result = []
    for i in np.flatnonzero(valid[1:] & valid[:-1]):
        step = y[i+1]-y[i]
        target = -90+360*round((y[i]+90)/360)
        if step and 0 < (target-y[i])/step <= 1:
            result.append((x[i]+(target-y[i])*(x[i+1]-x[i])/step, np.sign(step)))
    return result


def gradient(x,y,mask):
    # Do not differentiate across holes or use one-sided derivatives at band edges.
    slopes = np.gradient(y,np.pi*x)
    interior = mask & np.roll(mask,1) & np.roll(mask,-1)
    interior[[0,-1]] = False
    return np.where(interior,slopes,np.nan)


def strongest(x, values):
    if np.isfinite(values).any():
        i = np.nanargmax(abs(values))
        return values[i],x[i]
    return np.nan,np.nan


def span(x,y,valid,a,b):
    region = (x>=a)&(x<=b)
    if region.sum()<2 or not valid[region].all() or a<x.min() or b>x.max():
        return np.nan
    return np.interp(b,x,y)-np.interp(a,x,y)


def metrics(r,signal):
    x = r.x.to_numpy()
    g = r[signal+'_gain'].to_numpy()
    phase = r[signal+'_phase'].to_numpy()
    ok = r.converged.to_numpy().astype(bool)
    quality = ok.copy()
    if signal!='total':
        quality &= ~r.weak_theta.to_numpy()
    if signal!='motor':
        quality &= ~r.weak_q.to_numpy()
    # Each settled segment has its own phase origin. Report raw window angles separately.
    y = np.full(len(x),np.nan)
    cuts = np.flatnonzero(np.diff(ok.astype(int)))+1
    for segment in np.split(np.arange(len(x)),cuts):
        if ok[segment[0]]:
            y[segment]=np.degrees(np.unwrap(np.radians(phase[segment])))
    raw = gradient(x,y,ok)
    safe = gradient(x,y,quality)
    r[signal+'_unwrap']=y
    r[signal+'_slope']=raw
    r[signal+'_slope_safe']=safe
    v,loc = strongest(x,raw)
    vs,locs = strongest(x,safe)
    band = (x>=2.2)&(x<=2.9)
    vc,lc = strongest(x,np.where(band,safe,np.nan))
    cr = crossings(x,y,ok)
    j = np.argmax(np.where(ok,g,-np.inf))
    peak = (0<j<len(x)-1 and ok[j-1:j+2].all() and g[j]>max(g[j-1],g[j+1]))
    if signal=='motor' and r.case.iloc[0]=='C':
        peak = False
    local = np.flatnonzero(ok[1:-1]&ok[:-2]&ok[2:]&(g[1:-1]>g[:-2])&(g[1:-1]>g[2:]))+1
    local_x = x[local[np.argmax(g[local])]] if len(local) else np.nan
    if signal=='motor' and r.case.iloc[0]=='C':
        local_x = np.nan
    # Drop to the higher shoulder on either side, within half a unit of x.
    a,b = x[j]-.5,x[j]+.5
    delta = span(x,y,ok,a,b) if peak else np.nan
    drop = 1-max(np.interp([a,b],x,g))/g[j] if np.isfinite(delta) else np.nan
    return dict(signal=signal,settled=ok.sum(),samples=len(r),usable=quality.sum(),
                max_gain=g[j] if ok.any() else np.nan,max_x=x[j] if ok.any() else np.nan,
                peak_gain=g[j] if peak else np.nan,peak_x=x[j] if peak else np.nan,
                peak_safe=int(peak and quality[j]),highest_local_x=local_x,
                shoulder_drop=drop,peak_delta_deg=delta,
                peak_theta=r.theta_deg.iloc[j] if peak else np.nan,
                peak_q=r.q_deg.iloc[j] if peak else np.nan,
                peak_total=r.total_gain.iloc[j] if peak else np.nan,
                peak_theta_thd=r.theta_thd.iloc[j] if peak else np.nan,
                peak_rom=r.rom.iloc[j] if peak else np.nan,
                x90=next((xx for xx,direction in cr if direction<0),np.nan),
                x90_all='|'.join(f'{xx:.6f}' for xx,_ in cr),
                x90_safe=next((xx for xx,direction in crossings(x,y,quality) if direction<0),np.nan),
                slope=v,slope_x=loc,abs_slope=abs(v),safe_slope=vs,safe_slope_x=locs,
                band_slope=vc,band_slope_x=lc,delta_deg=span(x,y,ok,2.2,2.9),
                delta_safe=span(x,y,quality,2.2,2.9),band_ok=int(ok[band].all()),
                band_theta_min=r.theta_deg[band].min(),band_theta_max=r.theta_deg[band].max(),
                band_motor_gain_min=r.motor_gain[band].min(),band_motor_gain_max=r.motor_gain[band].max(),
                band_motor_lag_max=r.motor_phase[band].abs().max(),
                band_theta_thd_max=r.theta_thd[band].max(),band_q_thd_max=r.q_thd[band].max(),
                band_power_mean=r.power[band].mean(),band_rom_max=r.rom[band].max(),
                band_speed_max=r.speed[band].max(),band_torque_max=r.torque[band].max(),
                band_motor_stop_max=r.motor_stop[band].max(),band_demand_max=r.max_demand[band].max(),
                band_track=int(r.tracking[band].all()),band_clear=int(r.clear[band].all()))


def fit_model(r):
    k = r.k.iloc[0]
    # Normalize k by lambda only for the starting frequency in the parent optimizer.
    # The physical numerator/denominator use the actual k when converting to SI.
    data = np.rec.fromarrays([r.omega,r.paddle_re,r.paddle_im,r.k/r.lam],
                             names='omega,real,imag,k')
    use = r.fit_ok.to_numpy()
    val = r.holdout.to_numpy()
    info = dict(zip(KEYS,r.iloc[0][KEYS]))
    info.update(k=k,n_train=sum(use & ~val),n_test=sum(use & val))
    if info['n_train']<8 or info['n_test']<2:
        info.update(poor_fit=True)
        return info
    train = data[use & ~val]
    try:
        fit = ident.optimize(train,'physical')
    except RuntimeError:
        info.update(poor_fit=True)
        return info
    m = ident.transfer('physical',fit,k)
    info.update(m['parameters'])
    pred = ident.predict(m,data.omega)
    truth = ident.response(data)
    for name,mask in [('train',use & ~val),('test',use & val)]:
        e = ident.errors(truth[mask],pred[mask])
        info.update({name+'_'+key:value for key,value in e.items()})
    info['poor_fit'] = info['test_nrmse']>.15 or info['test_phase_mae_deg']>15
    return info


def load():
    d = pd.concat([pd.read_csv(DATA/file,float_precision='round_trip') for file in
                   ['measurements.csv','zoom.csv']],ignore_index=True)
    idx = KEYS+['x']
    if (DATA/'extended.csv').exists():
        extended = pd.read_csv(DATA/'extended.csv',float_precision='round_trip')
        d = d.set_index(idx)
        d.update(extended.set_index(idx))
        d = d.reset_index()
    return d


def analyze(workers=8):
    d = load()
    original = d.columns.tolist()
    assert not d.duplicated(KEYS+['x']).any()
    d = d.sort_values(KEYS+['x']).reset_index(drop=True)
    d['weak_theta'] = d.theta_deg < np.maximum(.05,.01*d.A)
    d['weak_q'] = d.q_deg<.01
    d['fit_ok'] = d.converged.astype(bool)&~(d.weak_theta|d.weak_q)
    hundredths = (100*d.x).round().astype(int)
    d['holdout'] = ((hundredths%10==0)&(hundredths%40==0)) | ((hundredths%10!=0)&(hundredths%8==4))
    # Amplitude fidelity and command tracking are intentionally distinguished.
    d['tracking'] = ((d['case']!='C') & d.fit_ok & d.motor_gain.between(.8,1.2) &
                     (d.theta_thd<=.15)&(d.speed==0)&(d.torque==0)&(d.motor_stop==0))
    d['clear'] = d.tracking & (d.rom==0)
    d['precise'] = d.tracking & (d.motor_phase.abs()<=30)
    groups,records=[],[]
    for key,r in d.groupby(KEYS):
        assert set(range(50,601,10)).issubset(set(np.rint(100*r.x).astype(int)))
        r = r.copy()
        for name in SIGNALS:
            rec = dict(zip(KEYS,key))
            rec.update(k=r.k.iloc[0],**metrics(r,name))
            records.append(rec)
        groups.append(r)
    with ProcessPoolExecutor(workers) as pool:
        fits = pd.DataFrame(pool.map(fit_model,groups))
    summary = pd.DataFrame(records)
    pts = pd.concat(groups)
    pts[KEYS+['x']+list(pts.columns[len(original):])].to_csv(
        DATA/'phase.csv',index=False,float_format='%.10g')
    summary.to_csv(DATA/'metrics.csv',index=False,float_format='%.10g')
    fits.to_csv(DATA/'fits.csv',index=False,float_format='%.12g')
    print('groups',len(fits),'trials',len(d),'converged',d.converged.sum(),'poor fits',fits.poor_fit.sum())


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=8)
    analyze(parser.parse_args().workers)
