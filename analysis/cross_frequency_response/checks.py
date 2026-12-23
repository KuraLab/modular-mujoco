"""Recheck the two-body model, simulation clocks, time step, and selected trajectories."""
import csv
from concurrent.futures import ProcessPoolExecutor
import argparse
import tempfile
import numpy as np
import mujoco as mj
import measure as sim
import engine


def validate():
    full=sim.cpg.load_cpg_model(sim.MODEL,False)
    d=mj.MjData(full)
    mj.mj_forward(full,d)
    M=np.empty((5,5))
    mj.mj_fullM(full,M,d.qM)
    for _,_,lock,fixed in sim.CASES.values():
        m,idx=sim.model(lock,fixed,.001)
        a=mj.MjData(m)
        mj.mj_forward(m,a)
        assert a.ncon==0
        for key in ['body_mass','body_inertia','body_ipos','geom_fluid','geom_size']:
            np.testing.assert_allclose(getattr(m,key),getattr(full,key),atol=1e-13)
        I=[full.joint(m.joint(i).name).id for i in range(m.nv)]
        expected=M[np.ix_(I,I)]
        current=np.empty_like(expected)
        mj.mj_fullM(m,current,a.qM)
        np.testing.assert_allclose(current,expected,atol=1e-14)
        for j in (1,2):
            np.testing.assert_allclose(m.body(f'r{j}_paddle').mass,.017614090543745464)
    print('Mass, inertia, fluid, reference configuration and reduced matrices checked.')


def check_clock(lib):
    e=engine.Engine(lib)
    for j,case in enumerate(('B1','B2')):
        e.reset(.03,j*np.pi)
        t,hits=e.run(np.pi*2.5,0.,2.)
        m,index=sim.model(0,False,.001)
        m.jnt_stiffness[index[[1,4]]]=.03
        c=sim.cpg
        amp=np.radians(40)
        ctrl=np.array([amp,(-1)**j*amp,c.MOTOR_KP,c.MOTOR_KD,c.MOTOR_MAX_SPEED,0.])
        r=sim.run_block(m,mj.MjData(m),0,len(t)-1,np.pi*2.5,ctrl,index)
        np.testing.assert_allclose(t[:-1,4:8],r[:,:4],atol=1e-9)
        np.testing.assert_allclose(hits,r[:,[20,21,18,19]].mean(axis=0))
    print('Time origin, both servo angles and both paddle angles agree with gait/step.cpp.')


def compare(job):
    case,k,A,p=job
    r,raw=sim.trial(job,trace=True)
    half=sim.trial(job,dt=.0005)
    result=dict(case=case,x=p/100,stable=r['stable'],stable_half=half['stable'])
    for key in ('theta1','theta2','q1','q2','yaw','S1'):
        h=complex(r[key+'_re'],r[key+'_im'])
        h2=complex(half[key+'_re'],half[key+'_im'])
        result[key+'_abs_change']=abs(h2-h)
        result[key+'_rel']=abs(h2/h-1) if abs(h)>np.radians(.005) else np.nan
    if case=='A1':
        def ratio(d):
            return complex(d['q1_re'],d['q1_im'])/complex(d['theta2_re'],d['theta2_im'])
        result['G12_rel']=abs(ratio(half)/ratio(r)-1)
        result['G12_phase_deg']=np.angle(ratio(half)/ratio(r),deg=True)
    else:
        result.update(G12_rel=np.nan,G12_phase_deg=np.nan)
    rows=[]
    if p in (220,250,290):
        T=200/p
        t=(np.arange(len(raw))-len(raw)+np.ceil(r['cycles']*T/.001-1e-8))*.001
        selected=np.flatnonzero(t>=(r['cycles']-2)*T)[::3]
        for i in selected:
            rows.append([case,p/100,t[i],*raw[i,:14],raw[i,4]-r['yaw_rate']*t[i]])
    return result,rows


def solver_check():
    # Near an intermittent end stop, check the two largest balance residuals
    # independently of the untouched default-tolerance sweep.
    m,_=sim.model(1,False,.001)
    default=m.opt.tolerance
    with (sim.DATA/'solver.csv').open('w',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(['x','tolerance','stable','residual_fundamental','max_instantaneous','yaw_inertia'])
        try:
            for p in (90,110):
                for tol in (default,1e-10):
                    m.opt.tolerance=tol
                    r,a=sim.trial(('A1',0.,3,p),trace=True)
                    def h(key):
                        return complex(r[key+'_re'],r[key+'_im'])
                    residual=h('fluid')+h('constraint')-h('bias')-h('Mqa')-h('Mqq')
                    inst=a[:,7]+a[:,12]-a[:,9]-a[:,10]-a[:,11]
                    writer.writerow([p/100,tol,r['stable'],abs(residual),max(abs(inst)),abs(h('Mqa'))])
        finally:
            m.opt.tolerance=default


def main(workers):
    validate()
    with tempfile.TemporaryDirectory() as tmp:
        lib=sim.build(tmp)
        sim.init(lib)
        check_clock(engine.build(tmp))
        solver_check()
        with ProcessPoolExecutor(workers,initializer=sim.init,initargs=(lib,)) as pool:
            pairs=list(pool.map(compare,[(c,.03,40,p) for p in [100,220,250,290,400,500]
                                         for c in sim.CASES]))
    with (sim.DATA/'timestep.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=pairs[0][0].keys(),lineterminator='\n')
        writer.writeheader()
        writer.writerows(row for row,_ in pairs)
    with (sim.DATA/'traces.csv').open('w',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(['case','x','time',*sim.NAMES[:14],'yaw_detrended'])
        for _,rows in pairs:
            writer.writerows(rows)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=8)
    main(p.parse_args().workers)
