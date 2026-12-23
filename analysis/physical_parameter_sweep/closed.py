"""Finite-time return map probes and multiple starts on the original gait engine."""
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
import argparse
import tempfile
import numpy as np
from experiment import DATA, read, batch, configure, K, J0, mass
import engine
from sweep import sections
from reduce import classify, slope


def setup(lib):
    global bot
    bot=engine.Engine(lib)
    assert bot.paddles==[2,4] and bot.dt==.001
    assert np.isclose(mass(bot.model,np.zeros(5))[0,0],J0)
    assert np.isclose(bot.control[0],np.radians(40)) and bot.control[4]==-1


def probe(job):
    key,tick,branch,sigma=job
    x=tick/100
    configure(bot.model,key)
    pairs=[]
    for sign in (-1,1):
        bot.reset(K,np.pi*sign*(.01 if branch=='in' else .99))
        trace,_=bot.run(x*np.pi,sigma,60.)
        pairs.append(sections(trace,bot.dt))
    n=min(map(len,pairs))
    l,r=[p[:n] for p in pairs]
    t=(l[:,0]+r[:,0])/2
    delta=abs(np.angle(np.exp(1j*(r[:,1]-l[:,1]))))
    sel=(t>=15)&(np.maximum.accumulate(delta)<.25)&(delta>1e-9)
    samples=sel.sum()
    rate=eff=se=np.nan
    if samples>=6:
        time=t[sel]
        y=np.log(delta[sel])
        rate=slope(time,y)
        eff=slope(time,2*np.arange(n)[sel])
        err=y-y.mean()-rate*(time-time.mean())
        se=np.sqrt((err@err)/((samples-2)*np.sum((time-time.mean())**2)))
    return dict(key=key,tick=tick,branch=branch,sigma=sigma,x=x,samples=samples,
                rate=rate,rate_over_gain=rate/sigma,effective_x=eff,se=se,final_gap=delta[-1])


def starts(job, duration=None):
    key,tick,psi,sigma=job
    configure(bot.model,key)
    bot.reset(K,psi*np.pi)
    duration=duration or (240 if sigma==5 else 180)
    trace,hits=bot.run(tick/100*np.pi,sigma,duration)
    sec=sections(trace,bot.dt)
    tail=sec[sec[:,0]>=duration-60]
    eff=slope(tail[:,0],np.arange(len(tail))*2)
    row=dict(key=key,tick=tick,psi=psi,sigma=sigma,x=tick/100,duration=duration,effective_x=eff)
    row.update(classify(trace,sec,bot.dt,duration-60))
    row.update(zip(('torque1','torque2','speed1','speed2'),hits))
    return row


def targets():
    centers=defaultdict(list)
    for r in read(DATA/'crossings.csv'):
        if r['status'] in ('ok','weak') and r['metric'] in ('s0','spi'):
            centers[r['key']].append(('in' if r['metric']=='s0' else 'anti',round(100*float(r['x']))))
    probes=set()
    initial=set()
    for key in CASES:
        for branch,tick in centers[key]:
            for sigma in (.1,5):
                for offset in [-35,-15,-5,-1,1,5,15,35]:
                    if 50<=tick+offset<=500:
                        probes.add((key,tick+offset,branch,sigma))
        bands=[r for r in read(DATA/'bistable.csv') if r['key']==key and r['method']=='Fourier'
               and int(r['valid']) and not int(r['censored'])]
        for r in bands:
            tick=round(100*float(r['center']))
            for sigma in (.1,5):
                for psi in (.05,.25,.5,.75,.95):
                    initial.add((key,tick,psi,sigma))
    return sorted(probes),sorted(initial)


CASES=['base','r0.5','r0.75','r1.25','r2','j1.25','j2','j3','j5','j10']


def run(workers):
    p,i=targets()
    with tempfile.TemporaryDirectory() as tmp,ProcessPoolExecutor(workers,initializer=setup,
            initargs=(engine.build(tmp),)) as pool:
        batch(pool,probe,p,DATA/'growth.csv',('key','tick','branch','sigma'))
        batch(pool,starts,i,DATA/'starts.csv',('key','tick','psi','sigma'))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=22)
    run(ap.parse_args().workers)
