"""Run full mass study in phases. Each completed point is checkpointed."""
import argparse
import csv
import ctypes as ct
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import math
import subprocess
import sys
import tempfile
import time

import numpy as np
import mujoco as mj

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import simulate as sim

DATA = HERE/'data'
LAM = (1, 10, 30, 100)
BETA = (1., .25, .5, .75, 1.5, 2., 4.)
AMPS = (40, 20, 10, 3)
BASE = np.arange(50,601,10)
W0 = 2.5*np.pi
BLOCK = 4
TRACES = 'case lam beta A x time ref theta q theta_dot demand applied positive_power rom speed torque motor_stop q_dot fluid_q'.split()


def write(path, rows):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def build(folder):
    lib = Path(mj.__file__).parent
    dst = Path(folder)/'step.so'
    subprocess.run(['g++','-O3','-std=c++17','-fPIC','-shared',str(HERE/'step.cpp'),
                    '-I',str(lib/'include'),str(lib/('libmujoco.so.'+mj.__version__)),
                    '-Wl,-rpath,'+str(lib),'-o',str(dst)], check=True)
    return dst


def init(lib):
    global advance
    advance = ct.CDLL(str(lib)).advance
    advance.argtypes = [ct.c_void_p]*2+[ct.c_int]*3+[ct.c_double]*5+[ct.c_void_p]
    advance.restype = ct.c_int


@lru_cache(None)
def model(case, lam, dt):
    m = sim.model()
    p = m.body('paddle')
    p.mass[:] *= lam
    p.inertia[:] *= lam
    m.opt.timestep = dt
    m.opt.disableflags |= mj.mjtDisableBit.mjDSBL_SENSOR
    if case != 'A':
        m.jnt_limited[1] = False
        m.opt.disableflags |= mj.mjtDisableBit.mjDSBL_CONTACT
    d = mj.MjData(m)
    mj.mj_setConst(m,d)
    mj.mj_resetData(m,d)
    mj.mj_forward(m,d)
    mass = np.empty((2,2))
    mj.mj_fullM(m,mass,d.qM)
    np.testing.assert_allclose(d.qM,[mass[0,0],mass[1,1],mass[1,0]])
    return m, mass


def check_mass():
    rows = []
    original = sim.model()
    for lam in LAM:
        m, M = model('A',lam,.001)
        p = m.body('paddle')
        for key in ('geom_fluid','geom_size','mesh_vert','body_ipos','body_iquat',
                    'body_pos','body_quat','actuator_ctrlrange'):
            np.testing.assert_array_equal(getattr(m,key), getattr(original,key))
        for key in ('body_mass','body_inertia'):
            expected = getattr(original,key).copy()
            expected[p.id] *= lam
            np.testing.assert_array_equal(getattr(m,key),expected)
        np.testing.assert_allclose(M[1],lam*model('A',1,.001)[1][1],rtol=1e-10)
        for c in 'BC':
            np.testing.assert_allclose(model(c,lam,.001)[1],M)
        for b in BETA:
            rows.append(dict(lam=lam,beta=b,mass=p.mass[0],I1=p.inertia[0],I2=p.inertia[1],
                             I3=p.inertia[2],Mtt=M[0,0],Mqt=M[1,0],Mqq=M[1,1],
                             k=b*M[1,1]*W0**2,wn=W0*np.sqrt(b)))
    write(DATA/'mass.csv',rows)


def block(m,d,start,n,ideal,w,amp):
    raw = np.empty((n,14))
    rc = advance(m._address,d._address,start,n,ideal,w,amp,sim.MOTOR_KP,sim.MOTOR_KD,
                 sim.MOTOR_MAX_SPEED,raw.ctypes.data)
    if rc:
        raise ArithmeticError((rc,start,n,w,amp,d.warning.number))
    return raw


def measure(job, dt=.001, trace=False, blocks=40):
    case,lam,beta,A,idx = job
    x = idx/100
    T = 2/x
    m,M = model(case,lam,dt)
    m.jnt_stiffness[1] = k = beta*M[1,1]*W0**2
    d = mj.MjData(m)
    previous = None
    n = 0
    amp = np.radians(A)
    for it in range(1,blocks+1):
        end = math.ceil(it*BLOCK*T/dt-1e-7)
        raw = block(m,d,n,end-n,case=='C',np.pi*x,amp)
        n = end
        start = (it-1)*BLOCK*T
        h,thd,dc,drift,z = sim.spectrum(raw,start,T,BLOCK)
        if previous is not None:
            last,mean,zlast = previous
            scale = np.maximum(abs(h),np.radians(.01))
            change = max(abs(last-h)/scale)
            scatter = max(np.max(abs(z-h)/scale),np.max(abs(zlast-last)/scale))
            shift = abs(dc.mean()-mean)
            stable = (it>=3 and change<.005 and scatter<.015 and shift<.05 and abs(drift)<.02)
            if stable:
                break
        previous = h,dc.mean(),z
    # Reference and measured angles use the same phase origin and sampling.
    grid = start+np.arange(BLOCK*256)*T/256
    ref = np.fft.rfft(np.interp(grid,raw[:,0],raw[:,1]))[BLOCK]*2/len(grid)
    theta,q = h
    row = dict(case=case,lam=lam,beta=beta,A=A,x=x,omega=np.pi*x,k=k,dt=dt,
               cycles=BLOCK*it,converged=int(stable),block_rel=change,cycle_rel=scatter,
               dc_change=shift,drift_deg_cycle=drift,theta_deg=np.degrees(abs(theta)),
               q_deg=np.degrees(abs(q)),max_q_deg=np.degrees(max(abs(raw[:,3]))),
               mean_q_deg=dc.mean(),theta_thd=thd[0],q_thd=thd[1],
               rom=raw[:,8].mean(),speed=raw[:,9].mean(),torque=raw[:,10].mean(),
               motor_stop=raw[:,11].mean(),max_demand=np.max(abs(raw[:,5])),
               max_speed=np.max(abs(raw[:,4])),power=raw[:,7].mean(),
               fluid_q_rms=np.sqrt(np.mean(raw[:,13]**2)))
    for name,g in zip(('paddle','motor','total'),(q/theta,theta/ref,q/ref)):
        row[name+'_re']=g.real
        row[name+'_im']=g.imag
        row[name+'_gain']=abs(g)
        row[name+'_phase']=np.angle(g,deg=True)
    return (row,raw) if trace else row


def key(row):
    return (row['case'],int(row['lam']),float(row['beta']),int(row['A']),round(100*float(row['x'])))


def refine(rows, group):
    # Extend coarse maxima, local maxima with >1% shoulders, steep phase steps,
    # and the nominal natural frequency (also when hidden by motor attenuation).
    points = set()
    if group[3]==40:
        points.update(range(200,351,2))
    center = round(250*np.sqrt(group[2]))
    points.update(range(center-10,center+11,2))
    for signal in ('paddle','total','motor'):
        if signal=='motor' and group[0]=='C':
            continue
        gain = np.array([float(r[signal+'_gain']) for r in rows])
        angle = np.array([float(r[signal+'_phase']) for r in rows])
        for j in range(1,len(BASE)-1):
            if (gain[j]>max(gain[j-1],gain[j+1]) and
                (j==gain.argmax() or gain[j]>1.01*min(gain[j-1],gain[j+1]))):
                p = BASE[j]
                points.update(range(p-10,p+11,2))
        for j in np.flatnonzero(abs(np.diff(np.unwrap(np.radians(angle))))>np.radians(12)):
            points.update(range(BASE[j],BASE[j+1]+1,2))
    return sorted(p for p in points if 50<=p<=600 and p%10)


def run(workers):
    DATA.mkdir(exist_ok=True)
    check_mass()
    path = DATA/'measurements.csv'
    done = {}
    if path.exists():
        with path.open() as f:
            for r in csv.DictReader(f):
                done[key(r)]=r
    with tempfile.TemporaryDirectory() as tmp, ProcessPoolExecutor(
            workers,initializer=init,initargs=(build(tmp),)) as pool, path.open('a') as f:
        def process(jobs):
            jobs = [job for job in jobs if job not in done]
            if not jobs:
                return
            # Interleave long and short runs and keep the slowest work off the tail.
            np.random.default_rng(2026).shuffle(jobs)
            print('new jobs',len(jobs),flush=True)
            t = time.time()
            for i,r in enumerate(pool.map(measure,jobs),1):
                if i==1:
                    writer=csv.DictWriter(f,fieldnames=r.keys(),lineterminator='\n')
                    if not done:
                        writer.writeheader()
                done[key(r)]=r
                writer.writerow(r)
                if not i%25 or i==len(jobs):
                    f.flush()
                if not i%500 or i==len(jobs):
                    print(i,len(jobs),round(time.time()-t,1),flush=True)
        for amps,betas in [([40],[1.]),([40],BETA[1:]),(AMPS[1:],BETA)]:
            groups=[(c,l,b,a) for a in amps for b in betas for l in LAM for c in 'ABC']
            process([(*g,p) for g in groups for p in BASE])
            process([(*g,p) for g in groups for p in refine([done[(*g,v)] for v in BASE],g)])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,default=16)
    run(p.parse_args().workers)
