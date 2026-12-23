"""Independent controls, physical checks and phase-resolved open-loop measurements."""
from baseline import DATA, HERE, read, replay, sim
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import argparse
import subprocess
import tempfile
import csv
import time

import numpy as np
import mujoco as mj

RHO=[0,.1,.25,.5,.75,1,1.25,1.5,2,3,5]
INERTIA=[1,1.1,1.25,1.5,2,3,5,10]
CONFIG={'base':(1,1,.001),'dry':(0,1,0)}
CONFIG.update({f'r{i}':(i,1,.001) for i in RHO if i!=1})
CONFIG.update({f'j{i}':(1,i,.001) for i in INERTIA if i!=1})
PHASE=np.r_[np.arange(-8,8)/8,-.025,.025,.975,-.975]
N=512
B=3
K=.03
DT=.001
TERMS='fluid bias yaw_inertia passive_inertia constraint drive_inertia'.split()
SIGNS=np.array([1,-1,-1,-1,1,-1])
CAD=sim.model(0,False,DT)[0]
assert CAD.joint('colony_yaw').id==0 and np.all(CAD.opt.gravity==0)
ORIGINAL=CAD.dof_armature[0]


def mass(m,pose):
    d=mj.MjData(m)
    d.qpos[:]=pose
    mj.mj_forward(m,d)
    M=np.empty((5,5))
    mj.mj_fullM(m,M,d.qM)
    return M


J0=mass(CAD,np.zeros(5))[0,0]


def configure(m,key):
    rho,j,mu=CONFIG[key]
    m.opt.density=1025*rho
    m.opt.viscosity=mu
    m.dof_armature[0]=ORIGINAL+(j-1)*J0
    m.jnt_stiffness[[2,4]]=K
    m.qpos_spring[[2,4]]=0
    mj.mj_setConst(m,mj.MjData(m))


def check():
    poses=[[0]*5,[.63,.4,.18,-.6,.12],[-.32,-.61,-.31,-.4,.27],[1,.7,-.25,.7,-.25]]
    configure(CAD,'base')
    before=[mass(CAD,q) for q in poses]
    with (DATA/'mass.csv').open('w') as f:
        w=csv.writer(f)
        w.writerow(['key','rho','J','density','mu','armature','pose','yaw','t1','q1','t2','q2',
                    'max_error']+[f'M{i}{j}' for i in range(5) for j in range(5)])
        for key,(rho,j,mu) in CONFIG.items():
            configure(CAD,key)
            for i,q in enumerate(poses):
                M=mass(CAD,q)
                err=abs(M-before[i]-np.diag([(j-1)*J0,0,0,0,0])).max()
                assert err<1e-15
                w.writerow([key,rho,j,CAD.opt.density,mu,CAD.dof_armature[0],i,*q,err,*M.flat])
    configure(CAD,'base')
    print('J0',J0,'mass checks passed',len(poses)*len(CONFIG),flush=True)


def build(folder):
    lib=Path(mj.__file__).parent
    dst=Path(folder)/'physical.so'
    subprocess.run(['g++','-std=c++17','-O3','-shared','-fPIC',str(HERE/'step.cpp'),
                    '-I',str(lib/'include'),str(lib/('libmujoco.so.'+mj.__version__)),
                    '-Wl,-rpath,'+str(lib),'-o',str(dst)],check=True)
    return dst


def measure(job):
    key,tick,ip=job
    x=tick/100
    psi=PHASE[ip]*np.pi
    m,index=sim.model(0,False,DT)
    assert list(index)==[1,2,0,3,4,1,0]
    configure(m,key)
    d=mj.MjData(m)
    limit=m.jnt_range[2,1]
    ctrl=np.array([np.radians(40)]*2+[sim.cpg.MOTOR_KP,sim.cpg.MOTOR_KD,sim.cpg.MOTOR_MAX_SPEED,psi])
    period=2/x
    step=0
    z=np.exp(-2j*np.pi*np.arange(N)/N)
    local=np.array([1,np.exp(-1j*psi)])
    # Compare six consecutive full periods after at least three discarded cycles.
    hist=[]
    for block in range(12):
        end=int(np.floor((block+1)*B*period/DT))
        raw=np.empty((end-step,28))
        stop=sim.step(m._address,d._address,step,len(raw),x*np.pi,ctrl.ctypes.data,index.ctypes.data,raw.ctypes.data)
        if stop or not np.isfinite(raw).all():
            raise ArithmeticError((job,stop))
        # Use the last raw sample of the previous block to align cycle boundaries.
        if block:
            r=np.vstack((last,raw))
            pos=(block*B+np.arange(B*N)/N)*period/DT-step+1
            i=pos.astype(int)
            # At high x the next sample may belong to the next block.
            i=np.minimum(i,len(r)-2)
            frac=(pos-i)[:,None]
            a=(r[i]*(1-frac)+r[i+1]*frac).reshape(B,N,28)
            sensor=-np.clip(a[:,:,2:4]/(2*limit),-.5,.5)
            gamma=(np.einsum('bnj,n,j->b',sensor,z,local*[1,-1]).real/N)
            dc=a[:,:,[0,1,2,3,5]].mean(axis=1)
            h=np.einsum('bnj,n->bj',a,z)*2/N
            h[:,4]-=dc[:,4]*(period*2/(N*N)*(np.arange(N)@z))
            hist.append((gamma,dc,h,raw[:,14:22].mean(axis=0)))
            if len(hist)>=2:
                g,means,H,rates=[np.vstack(t) for t in zip(*hist[-2:])]
                dg=np.ptp(g)
                dm=np.ptp(means[:,:4],axis=0).max()
                dv=np.ptp(means[:,4])
                dh=abs(H[:,:4]-H[:,:4].mean(axis=0)).max()
                steady=dg<2e-5 and dm<2e-4 and dv<2e-4 and dh<2e-4
                if steady:
                    break
        step=end
        last=raw[-1]
    p=H.mean(axis=0)
    out=dict(key=key,tick=tick,ip=ip,x=x,psi_pi=PHASE[ip],cycles=(block+1)*B,
             steady=int(steady),dg=dg,dm=dm,dv=dv,dh=dh,gamma=g.mean(),yaw_drift=means[:,4].mean())
    out.update(zip(sim.RATES,rates.mean(axis=0)))
    def save(name,c):
        out[name+'_amp']=abs(c)
        out[name+'_deg']=np.angle(c,deg=True) if abs(c)>1e-12 else np.nan
    for col,name in enumerate(sim.NAMES[:7]):
        save(name,p[col]*(local[col%2] if col<4 else 1))
        if col<4:
            out[name+'_mean']=means[:,col].mean()
    torques=np.array([p[[7,9,10,11,12,13]],p[22:28]])*SIGNS*local[:,None]
    for u,name in enumerate(TERMS):
        for side in range(2):
            save(name+str(side+1),torques[side,u])
        out[name]=(torques[1,u]-torques[0,u]).real/(4*K*limit)
    out['clip']=out['gamma']-(p[3]*local[1]-p[2]).real/(4*limit)
    out['residual']=out['gamma']-out['clip']-sum(out[n] for n in TERMS)
    return out


def batch(pool,func,jobs,path,fields):
    rows={tuple(r[c] for c in fields):r for r in read(path)}
    todo=[j for j in jobs if tuple(map(str,j)) not in rows]
    print(path.name,'pending',len(todo),flush=True)
    start=time.monotonic()
    with path.open('a') as f:
        for i,ft in enumerate(as_completed([pool.submit(func,j) for j in todo]),1):
            row=ft.result()
            if i==1:
                writer=csv.DictWriter(f,fieldnames=row,lineterminator='\n')
                if not rows:
                    writer.writeheader()
            writer.writerow(row)
            f.flush()
            rows[tuple(str(row[c]) for c in fields)]=row
            if i%500==0 or i==len(todo):
                print(i,round(time.monotonic()-start,2),'s',flush=True)
    return rows


def metrics(g):
    n=np.arange(1,8)
    a=np.sin(np.outer(n,PHASE[:16]*np.pi))@g[:16]/8
    return np.array([a[0],n@a,(n*(-1)**n)@a,(g[17]-g[16])/(.05*np.pi),(g[19]-g[18])/(.05*np.pi)])


def sweep(workers):
    replay(workers)
    check()
    grid=list(range(50,501,10))
    with tempfile.TemporaryDirectory() as tmp, ProcessPoolExecutor(workers,initializer=sim.init,
            initargs=(build(tmp),)) as pool:
        for keys in [['base'],[k for k in CONFIG if k.startswith('r') or k=='dry'],
                     [k for k in CONFIG if k.startswith('j')]]:
            print(keys,flush=True)
            def run(pairs):
                return batch(pool,measure,[(k,t,i) for k,t in pairs for i in range(20)],
                             DATA/'trials.csv',('key','tick','ip'))
            rows=run([(k,t) for k in keys for t in grid])
            extra=[]
            for key in keys:
                values=np.array([metrics(np.array([float(rows[key,str(t),str(i)]['gamma'])
                                 for i in range(20)])) for t in grid])
                for j in np.where((values[1:]*values[:-1]<=0).any(axis=1))[0]:
                    extra.extend((key,t) for t in range(grid[j]+1,grid[j+1]))
            run(extra)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=22)
    sweep(ap.parse_args().workers)
