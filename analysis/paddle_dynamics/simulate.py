"""Fixed-base single-paddle measurements. Run from any working directory."""
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import math
import argparse
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'src/controller/scripts'))
from module_cpg import MOTOR_KP, MOTOR_KD, MOTOR_MAX_SPEED

DATA = HERE / 'data'
K = (0., .001, .003, .01, .03, .1)
GRID = np.r_[np.arange(25, 800, 10), 800] / 100
CAD = ROOT / 'models/xml/modular_cad.xml'
TANK = CAD.parent / 'colony/test_2_tetra.xml'


def model():
    spec = mj.MjSpec.from_file(str(CAD))
    # World-welded parents lose MuJoCo's normal parent/child collision filter.
    for body in ('motor_paddle', 'flA', 'flB'):
        spec.add_exclude(bodyname1='main_body', bodyname2=body)
    opt = ET.parse(TANK).find('option').attrib
    assert opt['integrator'] == 'Euler' and opt['solver'] == 'Newton'
    spec.option.gravity[:] = np.fromstring(opt['gravity'], sep=' ')
    spec.option.iterations = int(opt['iterations'])
    for key in ('density', 'viscosity', 'timestep'):
        setattr(spec.option, key, float(opt[key]))
    m = spec.compile()
    assert m.nq == m.nv == 2 and m.nu == 1 and m.body('main_body').weldid[0] == 0
    assert m.joint('motor_hinge').id == 0 and m.joint('paddle_hinge').id == 1
    m.qpos_spring[1] = 0
    return m


class Trial:
    def __init__(self, m, k, x, amplitude):
        self.m = m
        m.jnt_stiffness[1] = k
        self.d = mj.MjData(m)
        self.dt = m.opt.timestep
        self.omega = math.pi*x
        self.amp = math.radians(amplitude)
        self.step = 0

    def advance(self, n):
        """Record positions before stepping and flags for the corresponding step."""
        d, m, dt = self.d, self.m, self.dt
        pos, vel, ctrl = d.qpos, d.qvel, d.ctrl
        lo, hi = m.actuator_ctrlrange[0]
        qlo, qhi = m.jnt_range[1]
        vmax = MOTOR_MAX_SPEED
        dx = vmax*dt
        out = np.empty((n, 7))
        t = np.arange(self.step, self.step+n)*dt
        out[:, 0] = t
        out[:, 1] = self.amp*np.cos(self.omega*t)
        for row in out:
            theta, q = pos[0], pos[1]
            u = MOTOR_KP*(row[1]-theta) - MOTOR_KD*vel[0]
            ctrl[0] = max(lo, min(hi, u))
            mj.mj_step(m, d)
            speed = abs(vel[0]) >= vmax or abs(pos[0]-theta) >= dx
            if speed:
                pos[0] = max(theta-dx, min(theta+dx, pos[0]))
                vel[0] = max(-vmax, min(vmax, vel[0]))
            row[2:] = theta, q, speed, u <= lo or u >= hi, q < qlo or q > qhi
            if d.ncon:
                raise RuntimeError('Unexpected contact')
        self.step += n
        if np.any(d.warning.number) or not np.isfinite(out).all():
            raise ArithmeticError(d.warning.number)
        return out


def spectrum(values, start, period, cycles):
    # Resample each complete period on the same phase grid even for noninteger T/dt.
    phase = np.arange(cycles*256)/256
    t = start + phase*period
    angles = np.stack([np.interp(t, values[:, 0], col) for col in values[:, 2:4].T], axis=1)
    spectra = np.fft.rfft(angles.reshape(cycles, 256, 2), axis=1)/256
    means = np.rad2deg(spectra[:, 0, 1].real)
    h = 2*spectra[:, 1:11].mean(axis=0)
    thd = np.linalg.norm(h[1:], axis=0)/abs(h[0])
    drift = np.polyfit(np.arange(cycles), means, 1)[0]
    return h[0], thd, means, drift, 2*spectra[:, 1]


def measure(job):
    k, x, amp, stage = job
    period = 2/x
    tr = Trial(MODEL, k, x, amp)
    cycles = 16 if k == 0 else 6
    seconds = cycles*period
    old = []
    hits = np.zeros(3)
    history = []
    # Three successive blocks must agree, including the DC component.
    for i in range(1, 61):
        start = (i-1)*seconds
        n = math.ceil(i*seconds/tr.dt-1e-8)-tr.step
        raw = tr.advance(n)
        h, thd, means, drift, single = spectrum(raw, start, period, cycles)
        hits += raw[:, 4:].sum(axis=0)
        rates = raw[:, 4:].mean(axis=0)
        mean = means.mean()
        g = h[1]/h[0]
        history.append([k, x, amp, i, i*seconds, mean, drift, abs(g), np.angle(g, deg=True), *rates])
        old.append((h, mean, single))
        if len(old) < 3:
            continue
        old = old[-3:]
        rel = np.max([abs(z-h)/abs(h) for z, _, _ in old])
        dc = max(abs(prev-mean) for _, prev, _ in old)
        scatter = max(np.max(abs(zs-z)/abs(h)) for z, _, zs in old)
        if k == 0:
            stable = (i >= 7 and rel < .01 and dc < .08 and abs(drift) < .005
                      and scatter < .08)
        else:
            stable = (start >= 5 and rel < .0005 and dc < .001 and
                      abs(drift) < .0002 and scatter < .002)
        if stable:
            break
    row = dict(k=k, omega_pi=x, omega=tr.omega, A_deg=amp, stage=stage,
               discard_s=start, cycles=cycles, end_s=i*seconds, converged=int(stable),
               block_rel=rel, cycle_rel=scatter, block_dc_deg=dc,
               theta_deg=np.degrees(abs(h[0])), q_deg=np.degrees(abs(h[1])),
               gain=abs(g), phase_deg=np.angle(g, deg=True), real=g.real, imag=g.imag,
               theta_thd=thd[0], q_thd=thd[1], mean_q_deg=mean, drift_deg_cycle=drift,
               drift_deg_s=drift/period, q_min_deg=np.degrees(raw[:, 3].min()),
               q_max_deg=np.degrees(raw[:, 3].max()), limited=int(any(rates)))
    for name, rate, total in zip(('speed', 'torque', 'paddle'), rates, hits/tr.step):
        row[name+'_rate'] = rate
        row[name+'_rate_full'] = total
    trace = []
    if amp == 3 and x in (.25, 2.75, 4.75, 8.):
        final = raw[raw[:, 0] >= i*seconds-3*period]
        trace = [[k, x, *r] for r in final[::max(1, len(final)//1000), :4]]
    return row, history, trace


def init_worker():
    global MODEL
    MODEL = model()


def write(name, header, rows):
    with (DATA/name).open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(header)
        writer.writerows(rows)


def run(pool, jobs):
    results = []
    for i, result in enumerate(pool.map(measure, jobs), 1):
        results.append(result)
        if i % 50 == 0 or i == len(jobs):
            print(f'{i}/{len(jobs)} trials', flush=True)
    return results


def save(results):
    rows, history, traces = zip(*sorted(results, key=lambda r: tuple(
        r[0][key] for key in ('k', 'A_deg', 'omega_pi'))))
    write('response.csv', rows[0].keys(), (r.values() for r in rows))
    write('blocks.csv', 'k omega_pi A_deg block end_s mean_q_deg drift_deg_cycle gain phase_deg speed_rate torque_rate paddle_rate'.split(),
          (r for group in history for r in group))
    write('traces.csv', 'k omega_pi time_s ref_rad theta_rad q_rad'.split(),
          (r for group in traces for r in group))


def extra_jobs(base):
    jobs = []
    for k in K:
        group = sorted((r for r, _, _ in base if r['k'] == k), key=lambda r: r['omega_pi'])
        g = np.array([complex(r['real'], r['imag']) for r in group])
        # Refine the peak (also at the upper edge) and large wrapped phase steps.
        points = set()
        if k > 0:
            peak = round(GRID[np.argmax(abs(g))]*100)
            if peak < 800 or np.angle(g[-1], deg=True) < -60:
                points.update(range(peak-35, peak+36))
            for i in np.flatnonzero(abs(np.angle(g[1:]/g[:-1], deg=True)) >= 4):
                left = round(GRID[i]*100)
                points.update(range(left-5, left+16))
        jobs.extend((k, p/100, 3, 'fine') for p in sorted(points)
                    if 25 <= p <= 800 and p/100 not in GRID)
        representative = {.25, 1.25, 2.75, 4.75, 6.75, 8.}
        if k > 0:
            representative.add(GRID[np.argmax(abs(g))])
        jobs.extend((k, x, a, 'amplitude') for x in sorted(representative) for a in (1, 5, 10))
    return jobs


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    DATA.mkdir(exist_ok=True)
    with ProcessPoolExecutor(args.workers, initializer=init_worker) as pool:
        base = run(pool, [(k, x, 3, 'base') for x in GRID for k in K])
        save(base + run(pool, extra_jobs(base)))
