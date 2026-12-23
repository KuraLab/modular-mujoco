"""Numerical and physical checks independent of the frequency sweep checkpoints."""
from concurrent.futures import ProcessPoolExecutor
import csv
import tempfile
import argparse
import numpy as np
import mujoco as mj
import sweep as sw


def check_dynamics():
    # Compare A to the existing Python implementation step by step.
    m,_ = sw.model('A',1,.001)
    k = .00085
    baseline = sw.sim.Trial(m,k,2.5,40).advance(2500)
    raw = sw.block(m,mj.MjData(m),0,len(baseline),False,2.5*np.pi,np.radians(40))
    np.testing.assert_allclose(baseline,raw[:,[0,1,2,3,9,10,8]],atol=1e-10)
    # Apply reconstructed torque as an external generalized force in standard forward
    # dynamics to independently recover the prescribed and passive accelerations.
    rng = np.random.default_rng(1)
    errors = []
    for lam in sw.LAM:
        m,M = sw.model('C',lam,.001)
        m.jnt_stiffness[1] = M[1,1]*sw.W0**2
        d = mj.MjData(m)
        for step in rng.integers(0,1000,25):
            d.qpos[1],d.qvel[1] = rng.uniform(-3,3),rng.uniform(-9,9)
            w,A = rng.uniform(1,18),np.radians(40)
            s = sw.block(m,d,int(step),1,True,w,A)[0]
            acc_q = (d.qvel[1]-s[12])/.001
            d.qpos[:] = s[2:4]
            d.qvel[:] = s[[4,12]]
            d.qfrc_applied[0] = s[5]
            mj.mj_forward(m,d)
            errors.append(max(abs(d.qacc-[-s[1]*w*w,acc_q])))
    assert max(errors)<1e-8
    print('Max acceleration residual',max(errors),flush=True)


def probe(job):
    base,y = sw.measure(job,trace=True)
    half = sw.measure(job,dt=.0005)
    c,l,b,a,p = job
    out = dict(case=c,lam=l,beta=b,A=a,x=p/100,conv=base['converged'],conv_half=half['converged'],
               rom=base['rom'],rom_half=half['rom'],theta=base['theta_deg'],q=base['q_deg'],
               gain=base['paddle_gain'],phase=base['paddle_phase'],
               demand=base['max_demand'],speed=base['max_speed'],power=base['power'])
    for name in ('paddle','motor','total'):
        def complex_gain(r):
            return complex(r[name+'_re'],r[name+'_im'])
        ratio = complex_gain(half)/complex_gain(base)
        out[name+'_rel'] = abs(ratio-1)
        out[name+'_phase_change'] = np.angle(ratio,deg=True)
    # Check contact geometry with passive limit still disabled (no forces applied).
    m,M = sw.model('B',l,.001)
    d = mj.MjData(m)
    flags = m.opt.disableflags
    m.opt.disableflags &= ~int(mj.mjtDisableBit.mjDSBL_CONTACT)
    hits=[]
    for s in y[np.linspace(0,len(y)-1,256,dtype=int)]:
        d.qpos[:] = s[2:4]
        mj.mj_forward(m,d)
        hits.append(d.ncon>0)
    m.opt.disableflags = flags
    out['overlap_fraction'] = np.mean(hits)
    w = base['omega']
    z = 2*np.exp(-1j*w*y[:,0])
    out['fluid_amplitude'] = abs(np.mean(y[:,13]*z))
    out['inertia_amplitude'] = M[1,1]*w*w*np.radians(base['q_deg'])
    out['fluid_to_inertia'] = out['fluid_amplitude']/out['inertia_amplitude']
    out['speed_exceed'] = (abs(y[:,4])>sw.sim.MOTOR_MAX_SPEED).mean()
    out['torque_exceed'] = (abs(y[:,5])>m.actuator_ctrlrange[0,1]).mean()
    traces = []
    if a==40 and b==1 and p in (220,248,250,264,290,328):
        last = y[y[:,0]>=y[-1,0]-4/(p/100)]
        traces = [[c,l,b,a,p/100,*r] for r in last[::max(1,len(last)//500)]]
    return out,traces


def main(workers):
    jobs = [(c,l,1.,40,x) for c in 'ABC' for l in sw.LAM for x in (220,250,290)]
    jobs += [('A',30,1.,40,328), ('C',30,1.,40,264), ('C',100,1.,40,248),
             ('C',10,1.,40,294), ('A',30,.25,40,220), ('A',30,.25,40,290),
             ('A',100,4.,40,500), ('A',1,4.,40,220), ('A',1,4.,40,290),
             ('A',10,1.,3,250), ('C',100,1.,3,250)]
    with tempfile.TemporaryDirectory() as tmp:
        lib = sw.build(tmp)
        sw.init(lib)
        check_dynamics()
        with ProcessPoolExecutor(workers,initializer=sw.init,initargs=(lib,)) as pool:
            results = list(pool.map(probe,jobs))
    sw.write(sw.DATA/'diagnostics.csv',[r for r,t in results])
    with (sw.DATA/'traces.csv').open('w',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(sw.TRACES)
        for _,traces in results:
            writer.writerows(traces)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=6)
    main(p.parse_args().workers)
