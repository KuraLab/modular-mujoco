"""Section probes at identical phases with different mechanical preparations."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import itertools
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import mujoco as mj

from engine import Engine, build
from sweep import sections


def setup(lib):
    global engine
    engine = Engine(lib)


def probe(job):
    a, w, psi = job
    e = engine
    rows = []
    for name in ('rest', 'driven', 'perturbed'):
        e.reset(a.k, psi*np.pi)
        row = dict(w=w, psi=psi, state=name, warning='')
        try:
            if name != 'rest':
                # End open-loop preconditioning exactly at the requested phase pair.
                e.phi -= round(a.warm/e.dt)*e.dt*w*np.pi
                e.run(w*np.pi, 0., a.warm)
                e.phi[:] = (0., psi*np.pi)
                if name == 'perturbed':
                    e.data.qpos[e.indices[:, 2]] += np.array([1., -1.])*a.dq
                    e.data.qvel[e.indices[:, 4]] += np.array([-1., 1.])*a.dv
            trace, hits = e.run(w*np.pi, a.sigma, 4/w)
            sec = sections(trace, e.dt)
            if len(sec) < 2:
                raise ArithmeticError('missing positive crossing')
            row.update(t=sec[1, 0], P=sec[1, 1], F=sec[1, 1]-sec[0, 1],
                       torque1=hits[0], torque2=hits[1], speed1=hits[2], speed2=hits[3])
        except ArithmeticError as error:
            row['warning'] = str(error)
        rows.append(row)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('--w', type=float, nargs='+', default=[2.2, 2.5, 2.8])
    p.add_argument('--k', type=float, default=.03)
    p.add_argument('--sigma', type=float, default=5.)
    p.add_argument('--phases', type=int, default=64)
    p.add_argument('--warm', type=float, default=16.)
    p.add_argument('--dq', type=float, default=.02)
    p.add_argument('--dv', type=float, default=.2)
    p.add_argument('--workers', type=int, default=8)
    a = p.parse_args()
    if not np.isfinite(a.w+[a.k, a.sigma, a.warm, a.dq, a.dv]).all() or min(a.w) <= 0 or a.k < 0 or a.warm <= 0 or a.phases < 3:
        p.error('invalid parameter or grid')
    a.out.mkdir(parents=True, exist_ok=False)
    jobs = itertools.product([a], a.w, np.linspace(-1, 1, a.phases, endpoint=False))
    with tempfile.TemporaryDirectory() as tmp, (a.out/'map.csv').open('w') as f:
        lib = build(tmp)
        config = dict(vars(a), command=sys.argv, mujoco=mj.__version__, dt=Engine(lib).dt)
        (a.out/'config.json').write_text(json.dumps(config, indent=2, default=str))
        writer = csv.DictWriter(f, 'w psi state t P F torque1 torque2 speed1 speed2 warning'.split())
        writer.writeheader()
        with ProcessPoolExecutor(a.workers, initializer=setup, initargs=(lib,)) as pool:
            for rows in pool.map(probe, jobs):
                writer.writerows(rows)


if __name__ == '__main__':
    main()
