// One fixed two-hinge CAD module. No feedback oscillator.
#include <mujoco/mujoco.h>
#include <algorithm>
#include <cmath>

extern "C" int advance(const mjModel* m, mjData* d, int start, int count,
                       int ideal, double w, double A, double kp, double kd,
                       double vmax, double* out) {
  const double dt=m->opt.timestep, dx=vmax*dt;
  const double limit=m->actuator_ctrlrange[1];
  for (int i=0; i<count; ++i, out+=14) {
    const double t=(start+i)*dt, ref=A*std::cos(w*t);
    if (ideal) {
      d->qpos[0]=ref;
      d->qvel[0]=-A*w*std::sin(w*t);
    }
    const double th=d->qpos[0], v=d->qvel[0], q=d->qpos[1], u=d->qvel[1];
    double demand, applied;
    bool clipped=false;
    if (ideal) {
      // qM is packed as [Mtt, Mqq, Mqt]. No unilateral constraints in C.
      mj_fwdPosition(m,d);
      mj_fwdVelocity(m,d);
      const double alpha=-w*w*ref;
      const double acc=(d->qfrc_passive[1]-d->qfrc_bias[1]-d->qM[2]*alpha)/d->qM[1];
      demand=applied=d->qM[0]*alpha+d->qM[2]*acc+d->qfrc_bias[0]-d->qfrc_passive[0];
      d->qvel[1]+=dt*acc;
      d->qpos[1]+=dt*d->qvel[1];
      d->time+=dt;
    } else {
      demand=kp*(ref-th)-kd*v;
      applied=d->ctrl[0]=std::clamp(demand,-limit,limit);
      mj_step(m,d);
      clipped=std::abs(d->qvel[0])>=vmax || std::abs(d->qpos[0]-th)>=dx;
      d->qpos[0]=std::clamp(d->qpos[0],th-dx,th+dx);
      d->qvel[0]=std::clamp(d->qvel[0],-vmax,vmax);
    }
    out[0]=t; out[1]=ref; out[2]=th; out[3]=q; out[4]=v;
    out[5]=demand; out[6]=applied; out[7]=std::max(0.,applied*v);
    out[8]=m->jnt_limited[1] && std::abs(q)>m->jnt_range[3];
    out[9]=clipped; out[10]=!ideal && std::abs(demand)>=limit;
    out[11]=std::abs(th)>m->jnt_range[1]; out[12]=u;
    out[13]=d->qfrc_fluid[1];
    if (d->ncon || !std::isfinite(d->qpos[1])) return 1;
  }
  for(int i=0;i<mjNWARNING;++i) if (d->warning[i].number) return 2;
  return 0;
}
