"""Two active servo drives on the archived grid: torque budget and fixed-yaw control."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import tempfile
import numpy as np
import mujoco as mj
import measure as sim


def average(job):
    x,psi,fixed=job
    dt=.001
    m,index=sim.model(0,fixed,dt)
    m.jnt_stiffness[index[[1,4]]]=.03
    ctrl=np.array([np.radians(40),np.radians(40),sim.cpg.MOTOR_KP,sim.cpg.MOTOR_KD,
                   sim.cpg.MOTOR_MAX_SPEED,psi*np.pi])
    w=x*np.pi
    limit=m.jnt_range[index[1],1]
    d=mj.MjData(m)
    data=sim.run_block(m,d,0,32001,w,ctrl,index)
    # Align the averaging interval with analysis/gait/sweep.py, including fractional end.
    duration=np.floor(16*x/2+1e-9)*2/x
    steps=duration/dt
    n=int(np.floor(steps))
    raw=data[16000:16000+n+1]
    t=16+np.arange(n+1)*dt
    weight=np.cos(w*t)
    weight[0]*=.5
    weight[-1]*=.5*(1+steps-n)
    weight/=steps
    if steps-n>1e-7:
        weight=np.r_[weight,.5*(steps-n)*np.cos(w*(t[-1]+dt))/steps]
        raw=data[16000:16000+len(weight)]
    row=dict(x=x,psi_pi=psi,fixed=int(fixed))
    # First population's contribution to Gamma; use reflection of psi for population 2.
    row['sensor']=weight@(-np.clip(raw[:,2]/(2*limit),-.5,.5))
    row['unclipped']=weight@(-raw[:,2]/(2*limit))
    for col,name,sign in [(7,'fluid',1),(9,'bias',-1),(10,'yaw_inertia',-1),
                          (11,'passive_inertia',-1),(12,'constraint',1),(13,'drive_inertia',-1)]:
        row[name]=-sign*(weight@raw[:,col])/(.03*2*limit)
    row['rom1']=raw[:,14].mean()
    row['speed1']=raw[:,18].mean()
    row['residual']=np.max(abs(raw[:,7]+raw[:,8]+raw[:,12]-raw[:,9]-raw[:,10]-raw[:,11]-raw[:,13]))
    return row


def run(workers):
    path=sim.DATA/'force_trials.csv'
    done=set()
    if path.exists():
        with path.open() as f:
            done={(float(r['x']),float(r['psi_pi']),int(r['fixed'])) for r in csv.DictReader(f)}
    jobs=[(x/100,p/8,f) for x in range(220,291,5) for p in range(-8,8) for f in (0,1)
          if (x/100,p/8,f) not in done]
    with tempfile.TemporaryDirectory() as tmp, ProcessPoolExecutor(
            workers,initializer=sim.init,initargs=(sim.build(tmp),)) as pool,path.open('a') as f:
        for i,future in enumerate(as_completed([pool.submit(average,j) for j in jobs])):
            row=future.result()
            if i==0:
                writer=csv.DictWriter(f,fieldnames=row.keys(),lineterminator='\n')
                if not done:
                    writer.writeheader()
            writer.writerow(row)
            f.flush()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=12)
    run(p.parse_args().workers)
