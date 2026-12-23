"""Narrow measured growth sign changes and recheck slow attraction."""
from closed import probe, starts, setup, engine, DATA, batch, read
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
import argparse
import tempfile
import numpy as np


def long_start(job):
    return starts(job,duration=1200)


def next_probes():
    series=defaultdict(list)
    for r in read(DATA/'growth.csv'):
        series[r['key'],r['branch'],float(r['sigma'])].append((int(r['tick']),float(r['rate'])))
    jobs=[]
    for (key,branch,sigma),pairs in series.items():
        pairs.sort()
        for (l,a),(u,b) in zip(pairs,pairs[1:]):
            if a*b<0 and u-l>1:
                t=int(np.clip(round(l-a*(u-l)/(b-a)),l+1,u-1))
                jobs.append((key,t,branch,sigma))
    return jobs


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=22)
    with tempfile.TemporaryDirectory() as tmp,ProcessPoolExecutor(ap.parse_args().workers,
            initializer=setup,initargs=(engine.build(tmp),)) as pool:
        # The high-density in-phase probe at 2.73 departs before the fitting window.
        batch(pool,probe,[('r2',t,'in',5) for t in range(254,267)],
              DATA/'growth.csv',('key','tick','branch','sigma'))
        while jobs:=next_probes():
            batch(pool,probe,jobs,DATA/'growth.csv',('key','tick','branch','sigma'))
        extra=[(key,t,p,5) for key,t in [('j3',138),('j3',148),('j5',114)] for p in (.05,.3,.5,.75,.95)]
        batch(pool,long_start,extra,DATA/'long_starts.csv',('key','tick','psi','sigma'))
