"""Finite-time closed-loop slopes with an independent stiffness for each pair."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import argparse
import csv
import tempfile
import numpy as np

from settings import D, PREV, CLOSED, OLD, tag
from run_open import ex, set_case
import closed

PATH=D/'growth.csv'
FIELDS=('key','tick','branch','sigma')
KEYS=[tag(*pair) for pair in CLOSED]


def probe(job):
    # Engine.reset takes a separate spring argument in addition to configure().
    closed.K=set_case(job[0])
    return closed.probe(job)


def reuse():
    rows=[r for r in ex.read(PREV/'data/growth.csv') if OLD.get(r['key']) in KEYS]
    known={tuple(r[f] for f in FIELDS) for r in ex.read(PATH)}
    with PATH.open('a') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        if not known:
            w.writeheader()
        for r in rows:
            r['key']=OLD[r['key']]
            if tuple(r[f] for f in FIELDS) not in known:
                w.writerow(r)


def initial():
    jobs=set()
    for row in ex.read(D/'conditions.csv'):
        key=row['key']
        if key not in KEYS or key in OLD.values():
            continue
        for branch,col in [('in','s0'),('anti','spi')]:
            b=row[col]
            ticks=[round(float(b)*100)+i for i in (-40,-20,-7,-2,0,2,7,20,40)] if b else range(50,501,20)
            for t in ticks:
                if 30<=t<=700:
                    for sigma in (.1,5):
                        jobs.add((key,t,branch,sigma))
    return sorted(jobs)


def refine():
    groups=defaultdict(list)
    for r in ex.read(PATH):
        groups[r['key'],r['branch'],float(r['sigma'])].append((int(r['tick']),float(r['rate'])))
    jobs=set()
    for (key,branch,sig),values in groups.items():
        values.sort()
        hits=False
        for (l,a),(u,b) in zip(values,values[1:]):
            if a*b<0:
                hits=True
                if u-l>1:
                    t=int(np.clip(round(l-a*(u-l)/(b-a)),l+1,u-1))
                    jobs.add((key,t,branch,sig))
        if hits:
            continue
        # Find a usable window before a very fast departure or rapid decay.
        for (l,a),(u,b) in zip(values,values[1:]):
            if np.isfinite(a)!=np.isfinite(b) and u-l>1:
                jobs.add((key,(l+u)//2,branch,sig))
        low,high=values[0][0],values[-1][0]
        if np.isfinite(values[0][1]) and low>50:
            jobs.add((key,max(50,low-25),branch,sig))
        if np.isfinite(values[-1][1]) and high<500:
            jobs.add((key,min(500,high+25),branch,sig))
    return sorted(jobs)


def main(workers):
    reuse()
    with tempfile.TemporaryDirectory() as tmp, ProcessPoolExecutor(workers,initializer=closed.setup,
            initargs=(closed.engine.build(tmp),)) as pool:
        ex.batch(pool,probe,initial(),PATH,FIELDS)
        while jobs:=refine():
            ex.batch(pool,probe,jobs,PATH,FIELDS)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=23)
    main(ap.parse_args().workers)
