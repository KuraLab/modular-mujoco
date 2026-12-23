"""Longer zero-density controls, retaining the archived start and a matched-angle start."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import tempfile
import numpy as np
import mujoco as mj
from experiment import sim, DATA, build, batch, configure, DT, PHASE


def drift(job):
    key,tick,ip,start=job
    x=tick/100
    psi=PHASE[ip]*np.pi
    m,index=sim.model(0,False,DT)
    configure(m,key)
    d=mj.MjData(m)
    A=np.radians(40)
    if start=='matched':
        d.qpos[[1,3]]=A*np.cos([0,psi])
    ctrl=np.array([A,A,sim.cpg.MOTOR_KP,sim.cpg.MOTOR_KD,sim.cpg.MOTOR_MAX_SPEED,psi])
    out=dict(key=key,tick=tick,ip=ip,start=start,x=x,psi_pi=PHASE[ip])
    # Chosen frequencies have an integer number of periods in 20 s.
    for b in range(6):
        n=20000
        raw=np.empty((n,28))
        if sim.step(m._address,d._address,b*n,n,x*np.pi,ctrl.ctypes.data,index.ctypes.data,raw.ctypes.data):
            raise ArithmeticError(job)
        phi=np.arange(n)*DT*x*np.pi
        s1,s2=-np.clip(raw[:,2:4].T/(2*m.jnt_range[2,1]),-.5,.5)
        out[f'v{b}']=raw[:,5].mean()
        out[f'g{b}']=(np.cos(phi)*s1-np.cos(phi+psi)*s2).mean()
        out[f'speed{b}']=raw[:,18:20].mean()
    return out


def extended(job):
    """Distinguish stationary cycle jitter from drift near the light-fluid boundary."""
    key,tick,ip=job
    x=tick/100
    psi=PHASE[ip]*np.pi
    m,index=sim.model(0,False,DT)
    configure(m,key)
    d=mj.MjData(m)
    ctrl=np.array([np.radians(40)]*2+[sim.cpg.MOTOR_KP,sim.cpg.MOTOR_KD,sim.cpg.MOTOR_MAX_SPEED,psi])
    n=int(np.ceil(120*2/x/DT))+1
    raw=np.empty((n,28))
    if sim.step(m._address,d._address,0,n,x*np.pi,ctrl.ctypes.data,index.ctypes.data,raw.ctypes.data):
        raise ArithmeticError(job)
    t=np.arange(n)*DT
    phi=t*x*np.pi
    s1,s2=-np.clip(raw[:,2:4].T/(2*m.jnt_range[2,1]),-.5,.5)
    gamma=np.cos(phi)*s1-np.cos(phi+psi)*s2
    row=dict(key=key,tick=tick,ip=ip,x=x,psi_pi=PHASE[ip])
    for name,y in [('gamma',gamma),('yaw_v',raw[:,5]),('q1',raw[:,2]),('q2',raw[:,3])]:
        integral=np.r_[0,np.cumsum((y[:-1]+y[1:])*(DT/2))]
        vals=np.diff(np.interp(np.arange(40,121)*2/x,t,integral))*x/2
        row[name+'_early']=vals[:40].mean()
        row[name+'_late']=vals[40:].mean()
        row[name+'_range']=np.ptp(vals[40:])
    return row


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=22)
    jobs=[(k,t,i,s) for k in ['dry','r0'] for t in [100,250,320,360] for i in [0,4,8,12]
          for s in ('rest','matched')]
    with tempfile.TemporaryDirectory() as tmp, ProcessPoolExecutor(ap.parse_args().workers,
            initializer=sim.init,initargs=(build(tmp),)) as pool:
        batch(pool,drift,jobs,DATA/'drift.csv',('key','tick','ip','start'))

        longer=[('r0.1',t,i) for t in range(353,357) for i in range(20)]
        batch(pool,extended,longer,DATA/'extended.csv',('key','tick','ip'))
