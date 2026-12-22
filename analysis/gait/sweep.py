"""Run independent two-module experiments. Each output directory is one reproducible grid."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys
import tempfile

import mujoco as mj
import numpy as np

from engine import Engine, HERE, ROOT, build, cpg

PI = math.pi


def setup(library):
    global engine
    engine = Engine(library)


def sections(x, dt):
    # Interpolate positive crossings only; retain the lifted (unwrapped) difference.
    phase = x[:, 0]
    cycle = np.floor(phase / (2*PI))
    j = np.flatnonzero(np.diff(cycle) > 0)
    a = (2*PI*cycle[j+1]-phase[j]) / (phase[j+1]-phase[j])
    psi = x[:, 1]-phase
    t, y = (j+a)*dt, psi[j] + a*(psi[j+1]-psi[j])
    if phase[0] == 0:
        t, y = np.r_[0., t], np.r_[psi[0], y]
    return np.column_stack((t, y))


def gamma(x, dt, start, w):
    # Average over whole drive cycles, with fractional end points.
    period = 2 / w
    cycles = math.floor(((len(x)-1)*dt-start)/period + 1e-9)
    if cycles < 2:
        raise ValueError('open loop needs at least two complete cycles after burn-in')
    z = -np.cos(x[:, :2])  # module_cpg.z_profile
    g = z[:, 1]*x[:, 3] - z[:, 0]*x[:, 2]
    integral = np.r_[0., np.cumsum((g[:-1]+g[1:]) * (dt/2))]
    turns = np.interp(start+np.arange(cycles+1)*period, np.arange(len(g))*dt, integral)
    values = np.diff(turns)/period
    return values.mean(), values.std(), cycles


def run_job(job):
    a, index, k, gain, psi, path, direction = job
    e = engine
    e.reset(k, psi*PI)
    for seq, w in enumerate(path):
        key = f'{index:05d}_{seq:03d}'
        row = dict(key=key, k=k, sigma=gain, psi0=psi, w=w, direction=direction)
        # Optional symmetry-breaking control, separate from exact continuation.
        if seq and a.kick:
            e.phi[1] += a.kick if direction == 'up' else -a.kick
        try:
            first = np.r_[e.phi, e.data.qpos, e.data.qvel]
            x, hits = e.run(w*PI, gain, a.duration)
            row.update(zip(('torque1', 'torque2', 'speed1', 'speed2'), hits))
            if a.mode == 'open':
                row['gamma'], row['cycle_sd'], row['cycles'] = gamma(x, e.dt, a.burn, w)
            np.savez(a.out / (key+'.npz'), trace=x[::a.stride], section=sections(x, e.dt),
                     first=first, last=np.r_[e.phi, e.data.qpos, e.data.qvel])
            row['warning'] = ''
        except ArithmeticError as error:
            row['warning'] = str(error)
        yield row
        if row['warning']:
            break


def execute(job):
    return list(run_job(job))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['closed', 'open', 'continue'])
    p.add_argument('out', type=Path)
    p.add_argument('--w', type=float, nargs='+', help='explicit omega0/pi values')
    p.add_argument('--grid', type=float, nargs=3, default=[.5, 5., .1], metavar=('LOW','HIGH','STEP'))
    p.add_argument('--k', type=float, nargs='+', default=[0., .001, .003, .01, .03, .1])
    p.add_argument('--sigma', type=float, nargs='+', default=[.1, 1., 3., 5.])
    p.add_argument('--phases', type=int, default=16)
    p.add_argument('--psi', type=float, nargs='+', help='explicit initial phase differences divided by pi')
    p.add_argument('--duration', type=float, default=120.)
    p.add_argument('--burn', type=float, default=60.)
    p.add_argument('--stride', type=int, default=20, help='trace decimation, in physics steps')
    p.add_argument('--kick', type=float, default=0.,
                   help='diagnostic only: perturb phi2 by +/- this many rad between continuation points')
    p.add_argument('--workers', type=int, default=12)
    a = p.parse_args()
    if not math.isfinite(a.kick) or (a.kick and a.mode != 'continue'):
        p.error('--kick requires continuation and a finite value')
    lo, hi, step = a.grid
    if not (0 < lo <= hi and step > 0 and a.phases > 0 and a.stride > 0 and 0 <= a.burn < a.duration):
        p.error('invalid angular velocity grid, phase count, stride or time window')
    a.w = a.w or np.arange(lo, hi+step*1e-7, step).round(10).tolist()
    a.psi = a.psi or np.linspace(-1, 1, a.phases, endpoint=False).tolist()
    if a.mode == 'open':
        a.sigma = [0.]
    if not np.isfinite(a.w+a.k+a.sigma+a.psi).all() or min(a.k) < 0 or min(a.w) <= 0:
        p.error('expected finite parameters, positive frequencies and non-negative stiffness')
    if a.mode == 'open' and (a.duration-a.burn)*min(a.w) < 4-1e-8:
        p.error('open loop needs at least two complete cycles after burn-in')
    if a.mode == 'continue':
        paths = [(sorted(a.w), 'up'), (sorted(a.w, reverse=True), 'down')]
    else:
        paths = [([w], 'independent') for w in a.w]
    tasks = itertools.product(a.k, a.sigma, a.psi, paths)
    jobs = [(a, i, k, s, psi, path, direction) for i, (k, s, psi, (path, direction)) in enumerate(tasks)]
    a.out.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as tmp:
        lib = build(tmp)
        dt = Engine(lib).dt
        files = [HERE/'step.cpp', HERE/'engine.py', HERE/'sweep.py', Path(cpg.__file__),
                 *sorted((ROOT/'models').rglob('*.xml'))]
        meta = dict(vars(a), command=sys.argv, mujoco=mj.__version__, numpy=np.__version__, dt=dt,
                    hashes={str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
        (a.out/'config.json').write_text(json.dumps(meta, indent=2, default=str))
        print(f'{len(jobs)} jobs, {sum(len(j[-2]) for j in jobs)} runs', flush=True)
        with ProcessPoolExecutor(a.workers, initializer=setup, initargs=(lib,)) as pool, (a.out/'runs.csv').open('w') as f:
            fields = 'key k sigma psi0 w direction torque1 torque2 speed1 speed2 gamma cycle_sd cycles warning'.split()
            writer = csv.DictWriter(f, fields)
            writer.writeheader()
            for i, result in enumerate(pool.map(execute, jobs), 1):
                writer.writerows(result)
                f.flush()
                if i % 100 == 0 or i == len(jobs):
                    print(f'{i}/{len(jobs)} jobs', flush=True)


if __name__ == '__main__':
    main()
