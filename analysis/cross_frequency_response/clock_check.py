"""Measure the actual CPG cycle speed in the archived sigma=5 stability protocol."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
import tempfile
import numpy as np
from measure import DATA, HERE
import engine
from sweep import sections


def setup(lib):
    global model
    model=engine.Engine(lib)


def probes(job):
    x,branch=job
    pairs=[]
    for sign in (-1,1):
        model.reset(.03,np.pi*sign*(.01 if branch=='in' else .99))
        trace,_=model.run(x*np.pi,5.,60.)
        pairs.append(sections(trace,model.dt))
    n=min(map(len,pairs))
    l,r=[p[:n] for p in pairs]
    t=(l[:,0]+r[:,0])/2
    delta=abs(np.angle(np.exp(1j*(r[:,1]-l[:,1]))))
    sel=(t>=15)&(np.maximum.accumulate(delta)<.25)&(delta>1e-9)
    if sel.sum()<6:
        return dict(x=x,branch=branch,samples=sel.sum(),growth=np.nan,effective_x=np.nan)
    growth=np.polyfit(t[sel],np.log(delta[sel]),1)[0]
    freq=np.polyfit(t[sel],2*np.arange(n)[sel],1)[0]
    return dict(x=x,branch=branch,samples=sel.sum(),growth=growth,effective_x=freq)


def main(workers):
    src=HERE.parent/'gait/results/data/growth.csv'
    path=DATA/'clock.csv'
    done=set()
    if path.exists():
        with path.open() as f:
            done={(float(r['x']),r['branch']) for r in csv.DictReader(f)}
    with src.open() as f:
        jobs={(float(r['w']),r['branch']):float(r['rate']) for r in csv.DictReader(f)
              if r['grid']=='probes' and float(r['sigma'])==5}
    with tempfile.TemporaryDirectory() as tmp, ProcessPoolExecutor(
            workers,initializer=setup,initargs=(engine.build(tmp),)) as pool,path.open('a') as f:
        for i,future in enumerate(as_completed([pool.submit(probes,j) for j in jobs if j not in done])):
            row=future.result()
            row['archived_growth']=jobs[row['x'],row['branch']]
            np.testing.assert_allclose(row['growth'],row['archived_growth'],atol=1e-9)
            if i==0:
                writer=csv.DictWriter(f,fieldnames=row.keys(),lineterminator='\n')
                if not done:
                    writer.writeheader()
            writer.writerow(row)
            f.flush()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=8)
    main(p.parse_args().workers)
