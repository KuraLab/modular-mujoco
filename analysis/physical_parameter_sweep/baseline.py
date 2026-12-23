"""Gate the new sweep on a replay of the archived averaging protocol."""
import sys
from pathlib import Path
import csv
import tempfile
from concurrent.futures import ProcessPoolExecutor
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE/'data'
sys.path.insert(0,str(HERE.parent/'cross_frequency_response'))
import forces
import measure as sim


def read(path):
    if path.exists():
        with path.open() as f:
            yield from csv.DictReader(f)


def replay(workers):
    path=DATA/'replay.csv'
    saved={(float(r['x']),float(r['psi_pi'])):r for r in read(path)}
    old={float(r['x']):r for r in read(sim.DATA/'transition.csv')}
    budget={(float(r['x']),int(r['order'])):r for r in read(sim.DATA/'force_harmonics.csv') if r['fixed']=='0'}
    xgrid=sorted(old)
    phases=np.arange(-8,8)/8
    jobs=[(x,p,False) for x in xgrid for p in phases if (x,p) not in saved]
    if jobs:
        with tempfile.TemporaryDirectory() as tmp, ProcessPoolExecutor(workers,initializer=sim.init,
                initargs=(sim.build(tmp),)) as pool,path.open('a') as f:
            for i,row in enumerate(pool.map(forces.average,jobs)):
                if not i:
                    writer=csv.DictWriter(f,fieldnames=row,lineterminator='\n')
                    if not saved:
                        writer.writeheader()
                writer.writerow(row)
                f.flush()
                saved[row['x'],row['psi_pi']]=row
    err=[]
    a=[]
    for x in xgrid:
        for n in (1,2):
            for name in ('sensor','fluid','yaw_inertia','bias','passive_inertia','drive_inertia','constraint'):
                y=np.array([float(saved[x,p][name]) for p in phases])
                v=np.sin(n*np.pi*phases)@(y-y[(-np.arange(16))%16])/8
                err.append(abs(v-float(budget[x,n][name])))
                if name=='sensor':
                    err.append(abs(v-float(old[x]['a'+str(n)])))
                    if n==1:
                        a.append(v)
    i=np.flatnonzero(np.diff(np.sign(a)))[0]
    root=np.interp(0,a[i:i+2],xgrid[i:i+2])
    print('replay',len(saved),'max error',max(err),'a1 root',root,flush=True)
    assert len(saved)==240 and max(err)<1e-6 and abs(root-2.483)<.001


if __name__=='__main__':
    replay(22)
