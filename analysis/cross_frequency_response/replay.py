"""Recover temporal phasors missing from the archived phase average."""
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import tempfile
import numpy as np
from measure import DATA, HERE, cpg
import engine
from sweep import gamma

GAIT=HERE.parent/'gait/results/data'


def setup(lib):
    global e
    e=engine.Engine(lib)


def replay(r):
    x,psi=float(r['w']),np.pi*float(r['psi0'])
    e.reset(.03,psi)
    trace,limits=e.run(np.pi*x,0.,32.)
    g,sd,n=gamma(trace,e.dt,16.,x)
    # Same averaging boundaries as gait/sweep.py, both phasors referenced to phi_1.
    phase=trace[:,0]
    t=np.arange(len(trace))*e.dt
    u=16+2*np.arange(n*512)/(x*512)
    phase_u=np.interp(u,t,phase)
    weight=2*np.exp(-1j*phase_u)
    row=dict(x=x,psi_pi=float(r['psi0']),gamma=g,archived=float(r['gamma']),
             cycle_sd=sd,speed1=limits[2],speed2=limits[3])
    for col,key in enumerate(('S1','S2','theta1','theta2','q1','q2'),2):
        h=np.mean(weight*np.interp(u,t,trace[:,col]))
        row[key+'_re']=h.real
        row[key+'_im']=h.imag
    return row


def main(workers):
    assert cpg.SENSOR_SIGN==-1 and cpg.AMPLITUDE_DEG==40
    path=DATA/'replay.csv'
    done=set()
    if path.exists():
        with path.open() as f:
            done={(float(r['x']),float(r['psi_pi'])) for r in csv.DictReader(f)}
    with (GAIT/'open.csv').open() as f:
        jobs=[r for r in csv.DictReader(f) if r['grid']=='open_fine' and
              (float(r['w']),float(r['psi0'])) not in done]
    with tempfile.TemporaryDirectory() as tmp, ProcessPoolExecutor(
            workers,initializer=setup,initargs=(engine.build(tmp),)) as pool,path.open('a') as f:
        for i,future in enumerate(as_completed([pool.submit(replay,j) for j in jobs])):
            row=future.result()
            if i==0:
                writer=csv.DictWriter(f,fieldnames=row.keys(),lineterminator='\n')
                if not done:
                    writer.writeheader()
            writer.writerow(row)
            f.flush()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=12)
    main(parser.parse_args().workers)
