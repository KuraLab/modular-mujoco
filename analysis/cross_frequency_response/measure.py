"""Independent two-module excitation, absolute clock and phase-synchronous FFT."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import csv
import ctypes as ct
from functools import lru_cache
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import mujoco as mj
import numpy as np

HERE=Path(__file__).resolve().parent
DATA=HERE/'data'
sys.path.insert(0,str(HERE.parent/'gait'))
from engine import MODEL, cpg

K=(.03,.001,.003,.01,.1,0.)
AMPS=(40,20,10,3)
GRID=sorted(set(range(50,501,5))|set(range(200,321)))
# command multipliers, locked motor (1-based), fixed yaw
CASES={'A1':(0,1,1,False),'A2':(1,0,2,False),
       'P1':(0,1,0,False),'P2':(1,0,0,False),
       'B1':(1,1,0,False),'B2':(1,-1,0,False),'Y':(0,1,1,True)}
NAMES='theta1 theta2 q1 q2 yaw yaw_v yaw_a fluid spring bias Mqa Mqq constraint Mqt S1 S2'.split()
RATES='rom1 rom2 motor_rom1 motor_rom2 speed1 speed2 torque1 torque2'.split()
BLOCK=4
N=256


def build(folder):
    lib=Path(mj.__file__).parent
    dst=Path(folder)/'cross.so'
    subprocess.run(['g++','-std=c++17','-O3','-shared','-fPIC',str(HERE/'step.cpp'),
                    '-I',str(lib/'include'),str(lib/('libmujoco.so.'+mj.__version__)),
                    '-Wl,-rpath,'+str(lib),'-o',str(dst)],check=True)
    return dst


def init(lib):
    global step
    step=ct.CDLL(str(lib)).run
    step.argtypes=[ct.c_void_p]*2+[ct.c_int]*2+[ct.c_double]+[ct.c_void_p]*3
    step.restype=ct.c_int


@lru_cache(None)
def model(lock,fixed,dt):
    spec=mj.MjSpec.from_file(str(MODEL))
    if lock:
        spec.delete(spec.actuator(f'r{lock}_motor_tau'))
        spec.delete(spec.joint(f'r{lock}_motor_hinge'))
    if fixed:
        spec.delete(spec.joint('colony_yaw'))
        # Restore the collision filtering lost when the parent is welded to world.
        for i in (1,2):
            if i!=lock:
                for name in ('motor_paddle','flA','flB'):
                    spec.add_exclude(bodyname1=f'r{i}_main_body',bodyname2=f'r{i}_'+name)
    m=spec.compile()
    m.opt.timestep=dt
    m.opt.disableflags |= mj.mjtDisableBit.mjDSBL_SENSOR
    assert m.nq==m.nv==m.njnt==5-int(bool(lock))-int(fixed)
    index=[]
    for i in (1,2):
        j=-1 if i==lock else m.joint(f'r{i}_motor_hinge').id
        q=m.joint(f'r{i}_paddle_hinge').id
        a=-1 if i==lock else m.actuator(f'r{i}_motor_tau').id
        index.extend((j,q,a))
        m.qpos_spring[q]=0
    index.append(-1 if fixed else m.joint('colony_yaw').id)
    return m,np.array(index,dtype=np.int32)


def run_block(m,d,n,end,w,ctrl,index):
    raw=np.empty((end-n,22))
    failed=step(m._address,d._address,n,end-n,w,ctrl.ctypes.data,index.ctypes.data,raw.ctypes.data)
    if failed or not np.isfinite(raw[-1]).all():
        raise ArithmeticError((failed,d.ncon,d.warning.number))
    return raw


def spectrum(raw,offset,period,dt,limit,sign):
    # Offset is relative to an integer number of commanded periods.
    samples=np.arange(BLOCK*N)*period/(N*dt)-offset
    i=np.maximum(0,samples.astype(int))
    f=np.maximum(0,samples-i)[:,None]
    a=raw[i,:14]*(1-f)+raw[i+1,:14]*f
    a=np.column_stack((a,sign*np.clip(a[:,2:4]/(2*limit),-.5,.5)))
    shape=a.reshape(BLOCK,N,-1)
    # At equal phases, the least-squares trend of the cycle means isolates rotation.
    means=shape.mean(axis=1)
    rate=np.dot(np.arange(BLOCK)-1.5,means[:,4])/(5*period)
    a[:,4]-=rate*np.arange(BLOCK*N)*period/N
    z=2*np.fft.rfft(shape,axis=1)/N
    h=z[:,1:11].mean(axis=0)
    thd=np.linalg.norm(h[1:,:4],axis=0)/np.maximum(abs(h[0,:4]),1e-12)
    return h[0],z[:,1,:5],means[:,:4],rate,thd


def trial(job,dt=.001,trace=False,max_blocks=None):
    name,k,A,p=job
    a1,a2,lock,fixed=CASES[name]
    m,index=model(lock,fixed,dt)
    x=p/100
    period=2/x
    w=x*np.pi
    m.jnt_stiffness[index[[1,4]]]=k
    limit=m.jnt_range[index[1],1]
    ctrl=np.array([a1*np.radians(A),a2*np.radians(A),cpg.MOTOR_KP,cpg.MOTOR_KD,cpg.MOTOR_MAX_SPEED,0.])
    d=mj.MjData(m)
    n=0
    prev=None
    for block in range(1, 1+(max_blocks or (16 if k==0 else 8))):
        start=(block-1)*BLOCK*period
        end=math.ceil(block*BLOCK*period/dt-1e-8)
        raw=run_block(m,d,n,end,w,ctrl,index)
        h,z,dc,rate,thd=spectrum(raw,n-start/dt,period,dt,limit,cpg.SENSOR_SIGN)
        mean=dc.mean(axis=0)
        if prev is not None:
            old,last,drift,zprev=prev
            scale=np.maximum(abs(h[:5]),np.radians(.05))
            change=np.max(abs(h[:5]-old)/scale)
            scatter=max(np.max(abs(z-h[:5])/scale),np.max(abs(zprev-old)/scale))
            shift=np.degrees(max(abs(mean-last)))
            dv=np.degrees(abs(drift-rate)*period)
            stable=(block>=3 and change<.005 and scatter<.02 and shift<.03 and dv<.02)
            if stable:
                break
        prev=h[:5],mean,rate,z
        n=end
    row=dict(case=name,k=k,A=A,x=x,dt=dt,cycles=block*BLOCK,stable=int(stable),
             change=change,scatter=scatter,shift_deg=shift,yaw_shift_deg=dv,
             yaw_rate=rate,limit=limit)
    for j,key in enumerate(NAMES):
        row[key+'_re']=h[j].real
        row[key+'_im']=h[j].imag
        if j<4:
            row[key+'_mean']=mean[j]
            row[key+'_thd']=thd[j] if abs(h[j])>1e-10 else np.nan
    row.update(zip(RATES,raw[:,14:].mean(axis=0)))
    if trace:
        return row,raw
    return row


def key(r):
    return r['case'],float(r['k']),int(r['A']),round(float(r['x'])*100)


def sweep(workers,primary):
    DATA.mkdir(exist_ok=True)
    dest=DATA/'trials.csv'
    done=set()
    if dest.exists():
        with dest.open() as f:
            for row in csv.DictReader(f):
                if row['torque2'] is None:
                    raise ValueError('Incomplete final checkpoint row')
                done.add(key(row))
    with tempfile.TemporaryDirectory() as tmp, ProcessPoolExecutor(
            workers,initializer=init,initargs=(build(tmp),)) as pool,dest.open('a') as f:
        with (DATA/'progress.log').open('a') as progress:
            for k in K:
                for A in AMPS:
                    if primary and (k,A)!=(.03,40):
                        return
                    jobs=[(c,k,A,p) for p in GRID for c in CASES if (c,k,A,p) not in done]
                    if not jobs:
                        continue
                    start=time.time()
                    # Whole (k,A) groups form barriers, so the main run finishes first.
                    futures=[pool.submit(trial,j) for j in jobs]
                    for i,future in enumerate(as_completed(futures),1):
                        if future.cancelled():
                            continue
                        r=future.result()
                        if i==1:
                            writer=csv.DictWriter(f,fieldnames=r.keys(),lineterminator='\n')
                            if not done:
                                writer.writeheader()
                        writer.writerow(r)
                        f.flush()
                        done.add(key(r))
                        if i%250==0 or i==len(jobs):
                            print(k,A,i,len(jobs),round(time.time()-start,2),flush=True)
                            if (DATA/'PAUSE').exists():
                                for fut in futures:
                                    fut.cancel()
                    if (DATA/'PAUSE').exists():
                        return
                    print(k,A,len(done),round(time.time()-start,2),file=progress,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=16)
    p.add_argument('--primary',action='store_true')
    a=p.parse_args()
    sweep(a.workers,a.primary)
