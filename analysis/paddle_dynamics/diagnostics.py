"""Check the fixed CAD system, fluid forces and time-step dependence."""
import csv
import mujoco as mj
import numpy as np
import simulate as sim


def check_model():
    m = sim.model()
    original = mj.MjModel.from_xml_path(str(sim.CAD))
    for name in ('body_mass', 'body_inertia', 'body_ipos', 'body_iquat', 'body_pos',
                 'body_quat', 'geom_fluid', 'geom_size', 'geom_dataid', 'jnt_range',
                 'jnt_limited', 'actuator_ctrlrange', 'mesh_vert'):
        np.testing.assert_array_equal(getattr(m, name), getattr(original, name))
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    assert not d.ncon and np.allclose(d.qacc, 0.)
    mass = np.empty((2, 2))
    mj.mj_fullM(m, mass, d.qM)
    # Compare the two hinge coordinates to one diagonal block of the mounted CAD pair.
    pair = mj.MjModel.from_xml_path(str(sim.TANK))
    state = mj.MjData(pair)
    mj.mj_forward(pair, state)
    full = np.empty((pair.nv, pair.nv))
    mj.mj_fullM(pair, full, state.qM)
    idx = [pair.joint('r1_'+name+'_hinge').dofadr[0] for name in ('motor','paddle')]
    np.testing.assert_allclose(full[np.ix_(idx, idx)], mass, rtol=1e-8)
    print('CAD mass matrix:', mass)
    rows = []
    for v in (1e-8, 1e-6, .001, .01, .1, 1., 2.):
        ratios = []
        for axis in (0, 1):
            forces = []
            for sign in (1, -1):
                d.qvel[:] = 0
                d.qvel[axis] = v*sign
                mj.mj_forward(m, d)
                forces.append(d.qfrc_fluid[1])
            ratios.append((forces[1]-forces[0])/(2*v))
        rows.append([v, mass[1, 1], mass[1, 0], *ratios])
    sim.write('fluid.csv', ['speed_rad_s', 'J_cad', 'a_cad', 'b_secant', 'c_secant'], rows)


def timestep():
    with (sim.DATA/'response.csv').open() as f:
        original = {(float(r['k']), float(r['omega_pi'])): r for r in csv.DictReader(f)
                    if r['A_deg'] == '3'}
    sim.init_worker()
    sim.MODEL.opt.timestep *= .5
    rows = []
    for k, x in [(0, 2.75), (0, 8.), (.001, .85), (.001, 3.12), (.003, 5.37),
                 (.01, 8.), (.03, 8.), (.1, 8.)]:
        r = original[k, x]
        a, _, _ = sim.measure((k, x, 3, 'check'))
        ratio = complex(a['real'], a['imag'])/complex(float(r['real']), float(r['imag']))
        rows.append([k, x, r['converged'], a['converged'], abs(ratio-1), abs(ratio)-1,
                     np.angle(ratio, deg=True), r['mean_q_deg'], a['mean_q_deg'],
                     r['paddle_rate'], a['paddle_rate']])
    sim.write('timestep.csv', 'k omega_pi conv_1ms conv_half rel_error gain_change phase_change_deg mean_1ms_deg mean_half_deg rate_1ms rate_half'.split(), rows)


if __name__ == '__main__':
    check_model()
    timestep()
