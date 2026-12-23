// Open-loop specialization of analysis/gait/step.cpp. Motor index -1 means welded.
#include <mujoco/mujoco.h>
#include <algorithm>
#include <cmath>

extern "C" int run(const mjModel* m, mjData* d, int first, int count, double omega,
                   const double* ctrl, const int* index, double* out) {
  const double dt=m->opt.timestep, dx=dt*ctrl[4];
  const int yaw=index[6], p=index[1];
  for (int n=0; n<count; ++n, out+=22) {
    double ref=std::cos(omega*(first+n+1)*dt);
    for(int i=0;i<2;++i) {
      const int j=index[3*i], q=index[3*i+1], a=index[3*i+2];
      out[i]=j<0 ? 0 : d->qpos[j];
      out[i+2]=d->qpos[q];
      out[14+i]=std::abs(d->qpos[q])>m->jnt_range[2*q+1];
      out[16+i]=out[18+i]=out[20+i]=0;
      if(j<0) continue;
      out[16+i]=std::abs(out[i])>m->jnt_range[2*j+1];
      const double goal=(i && ctrl[5]!=0) ? std::cos(omega*(first+n+1)*dt+ctrl[5]) : ref;
      const double torque=ctrl[2]*(ctrl[i]*goal-out[i])-ctrl[3]*d->qvel[j];
      const double* bounds=m->actuator_ctrlrange+2*a;
      out[20+i]=torque<=bounds[0] || torque>=bounds[1];
      d->ctrl[a]=std::clamp(torque,bounds[0],bounds[1]);
    }
    out[4]=yaw<0 ? 0 : d->qpos[yaw];
    out[5]=yaw<0 ? 0 : d->qvel[yaw];
    mj_step(m,d);
    out[6]=yaw<0 ? 0 : d->qacc[yaw];
    out[7]=d->qfrc_fluid[p];
    out[8]=d->qfrc_spring[p];
    out[9]=d->qfrc_bias[p];
    out[10]=out[13]=0;
    int adr=m->dof_Madr[p];
    out[11]=d->qM[adr]*d->qacc[p];
    out[12]=d->qfrc_constraint[p];
    for(int j=m->dof_parentid[p]; j>=0; j=m->dof_parentid[j]) {
      double term=d->qM[++adr]*d->qacc[j];
      if(j==yaw) out[10]=term;
      else out[13]+=term;
    }
    if(d->ncon) return 1;
    for(int i=0;i<2;++i) {
      const int j=index[3*i];
      if(j<0) continue;
      double &x=d->qpos[j], &v=d->qvel[j];
      out[18+i]=std::abs(x-out[i])>=dx || std::abs(v)>=ctrl[4];
      x=std::clamp(x,out[i]-dx,out[i]+dx);
      v=std::clamp(v,-ctrl[4],ctrl[4]);
    }
  }
  for(int w=0;w<mjNWARNING;++w) if(d->warning[w].number) return 2;
  return 0;
}
