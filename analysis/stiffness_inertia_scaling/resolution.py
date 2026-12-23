"""Independent angular-resolution diagnostic. Primary grid and fits remain unchanged."""
import argparse
import tempfile
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from run_open import D, tag, ex, path, measure

KEY=tag(.25,2)
TICKS=[116,124,125,210,219,220,230,234,235,240]
EXTRA=np.r_[[i/32 for i in range(-32,32) if i%4],-.01,.01,-.005,.005]


def setup(lib):
    ex.sim.init(lib)
    ex.PHASE=np.r_[ex.PHASE[:20],EXTRA]


def run(workers):
    jobs=[(KEY,t,i) for t in TICKS for i in range(20,20+len(EXTRA))]
    with tempfile.TemporaryDirectory() as tmp,ProcessPoolExecutor(workers,initializer=setup,
            initargs=(ex.build(tmp),)) as pool:
        rows=ex.batch(pool,measure,jobs,D/'fine_trials.csv',('key','tick','ip'))
    for r in ex.read(path(KEY)):
        rows[KEY,r['tick'],r['ip']]=r
    report=[]
    for t in TICKS:
        trials=[rows[KEY,str(t),str(i)] for i in range(20+len(EXTRA))]
        g={float(r['psi_pi']):float(r['gamma']) for r in trials}
        p=np.arange(-32,32)/32
        base=dict(key=KEY,x=t/100,steady=min(int(r['steady']) for r in trials))
        for n in (16,32,64):
            psi=p[::64//n]
            order=np.arange(1,n//2)
            y=np.array([g[u] for u in psi])
            coeff=2/n*np.sin(np.outer(order,psi*np.pi))@y
            base[f'a1_{n}']=coeff[0]
            base[f's0_{n}']=order@coeff
            base[f'spi_{n}']=(order*(-1)**order)@coeff
            base[f's0_{n}_order7']=order[:7]@coeff[:7]
        for i in (.025,.01,.005):
            base[f'fd_{i}']=(g[i]-g[-i])/(2*i*np.pi)
        report.append(base)
    import csv
    with (D/'resolution.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=report[0],lineterminator='\n')
        w.writeheader()
        w.writerows(report)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=23)
    run(ap.parse_args().workers)
