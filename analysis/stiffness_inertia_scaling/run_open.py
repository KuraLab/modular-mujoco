"""Use the archived physical experiment in isolated workers, once per unique case."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import tempfile
import numpy as np
from settings import CASES, STAGES, D, OLD, K0, PREV, tag
import experiment as ex

J0=ex.J0


def set_case(key):
    k,j=CASES[key]
    # Both the MuJoCo springs and the normalization of the torque projection
    # read ex.K. Set it explicitly for every job in each worker process.
    ex.CONFIG[key]=(1,j,.001)
    ex.K=K0*k
    return ex.K


def measure(job):
    set_case(job[0])
    return ex.measure(job)


def check():
    poses=[[0]*5,[.63,.4,.18,-.6,.12],[-.32,-.61,-.31,-.4,.27],[1,.7,-.25,.7,-.25]]
    m=ex.CAD
    assert m.opt.timestep==.001 and np.all(m.opt.gravity==0)
    set_case(tag(1,1))
    ex.configure(m,tag(1,1))
    before=[ex.mass(m,q) for q in poses]
    with (D/'mass.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['key','lk','lj','k','J','armature','pose','yaw','t1','q1','t2','q2',
                    'max_error']+[f'M{i}{j}' for i in range(5) for j in range(5)])
        for key,(k,j) in CASES.items():
            stiffness=set_case(key)
            ex.configure(m,key)
            assert np.all(m.jnt_stiffness[[2,4]]==stiffness)
            assert m.opt.density==1025 and m.opt.viscosity==.001
            for i,q in enumerate(poses):
                M=ex.mass(m,q)
                err=abs(M-before[i]-np.diag([(j-1)*J0,0,0,0,0])).max()
                assert err<1e-15
                w.writerow([key,k,j,stiffness,j*J0,m.dof_armature[0],i,*q,err,*M.flat])
    print('J0',J0,'verified',len(poses)*len(CASES),'mass matrices',flush=True)


def path(key):
    return D/'trials'/(key+'.csv')


def reuse():
    prev={r['key']:r for r in ex.read(PREV/'data/mass.csv') if r['pose']=='0'}
    rows={k:[] for k in OLD}
    for r in ex.read(PREV/'data/trials.csv'):
        if r['key'] in OLD:
            rows[r['key']].append(r)
    for old,key in OLD.items():
        meta=prev[old]
        assert abs(float(meta['M00'])-J0*CASES[key][1])<1e-15
        assert float(meta['density'])==1025 and float(meta['mu'])==.001
        saved={(r['tick'],r['ip']) for r in ex.read(path(key))}
        with path(key).open('a') as f:
            w=csv.DictWriter(f,fieldnames=rows[old][0],lineterminator='\n')
            if not saved:
                w.writeheader()
            for r in rows[old]:
                assert float(r['psi_pi'])==ex.PHASE[int(r['ip'])]
                if (r['tick'],r['ip']) not in saved:
                    w.writerow(dict(r,key=key))
    print('archived trials',sum(map(len,rows.values())),flush=True)


def evaluate(pool,key,grid):
    rows=ex.batch(pool,measure,[(key,t,i) for t in grid for i in range(20)],
                  path(key),('key','tick','ip'))
    return np.array([ex.metrics(np.array([float(rows[key,str(t),str(i)]['gamma'])
                                         for i in range(20)])) for t in grid])


def run(pool,key):
    grid=list(range(50,501,10))
    v=evaluate(pool,key,grid)
    sign=np.array([1,1,-1,1,-1])
    crossing=((v[:-1]*sign<0)&(v[1:]*sign>=0)).any(axis=0)
    if (v[0]*sign>=0).any() or (v[1]*sign>=0).any():
        grid=list(range(20,50,10))+grid
    if not crossing.all() or (v[-2]*sign<0).any():
        grid+=list(range(510,701,10))
    if len(grid)>46:
        v=evaluate(pool,key,grid)
    extra=[t for i in np.flatnonzero((v[1:]*v[:-1]<=0).any(axis=1))
           for t in range(grid[i]+1,grid[i+1])]
    if extra:
        evaluate(pool,key,extra)


def main(workers):
    check()
    reuse()
    done=set()
    with tempfile.TemporaryDirectory() as tmp, ProcessPoolExecutor(workers,initializer=ex.sim.init,
            initargs=(ex.build(tmp),)) as pool:
        for name,pairs in STAGES.items():
            for pair in pairs:
                key=tag(*pair)
                if key not in done:
                    print(name,key,flush=True)
                    run(pool,key)
                    done.add(key)
    print('completed',len(done),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=23)
    main(ap.parse_args().workers)
