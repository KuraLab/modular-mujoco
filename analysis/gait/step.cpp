// Batched, headless equivalent of module_cpg.run_cpg for the two CAD modules.
// Python owns both objects, so successive calls can continue the full MjData.
#include <mujoco/mujoco.h>
#include <algorithm>
#include <cmath>

extern "C" int simulate(const mjModel* m, mjData* d, int steps, double omega,
                        double sigma, double* phi, const double* control,
                        const int* indices, double* trace, int* hits) {
  const auto [amplitude, kp, kd, speed, sign, limit] =
      *reinterpret_cast<const double (*)[6]>(control);
  const double dt = m->opt.timestep, step_limit = dt * speed;
  for (int n = 0; n <= steps; ++n) {
    double motor[2];
    for (int i = 0; i < 2; ++i) {
      const int* j = indices + 5*i;  // motor q, motor v, paddle q, actuator, paddle v
      motor[i] = d->qpos[j[0]];
      const double paddle = d->qpos[j[2]];
      const double sensor = sign * std::clamp(paddle / (2*limit), -0.5, 0.5);
      trace[i] = phi[i];
      trace[2+i] = sensor;
      trace[4+i] = motor[i];
      trace[6+i] = paddle;
      if (n == steps) continue;
      phi[i] += dt * (omega + sigma * (-std::cos(phi[i])) * sensor);
      const double torque = kp * (amplitude * std::cos(phi[i]) - motor[i]) - kd * d->qvel[j[1]];
      const double* range = m->actuator_ctrlrange + 2*j[3];
      d->ctrl[j[3]] = std::clamp(torque, range[0], range[1]);
      hits[i] += torque <= range[0] || torque >= range[1];
    }
    if (n == steps) break;
    trace += 8;
    mj_step(m, d);
    for (int w = 0; w < mjNWARNING; ++w)
      if (d->warning[w].number) return n+1;
    for (int i = 0; i < 2; ++i) {
      const int* j = indices + 5*i;
      double& q = d->qpos[j[0]];
      double& v = d->qvel[j[1]];
      hits[2+i] += std::abs(v) >= speed || std::abs(q-motor[i]) >= step_limit;
      q = std::clamp(q, motor[i]-step_limit, motor[i]+step_limit);
      v = std::clamp(v, -speed, speed);
    }
  }
  return 0;
}
