"""Reduce saved trajectories to portable tables. No MuJoCo or re-simulation required."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

PI = np.pi


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open('w') as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def slope(t, y):
    x = t - t.mean()
    return (x*(y-y.mean())).sum() / (x*x).sum()


def classify(x, sec, dt, burn):
    """Use lifted trends, stroboscopic spread and circular concentration together."""
    t = np.arange(len(x))*dt
    psi = x[:, 1]-x[:, 0]
    st, sy = sec[sec[:, 0] >= burn].T
    keep = t >= burn
    t, y = t[keep], psi[keep]
    if len(t) < 2:
        raise ValueError('too few saved samples after burn-in')
    z = np.mean(np.exp(1j*y))
    angle, R = np.angle(z), abs(z)
    speed = (y[-1]-y[0])/(t[-1]-t[0])
    trend = slope(t, y)
    span = np.ptp(y)
    section_span = np.ptp(sy) if len(sy) else np.nan
    section_rate = slope(st, sy) if len(sy) >= 2 else np.nan
    repeat_error = np.nan
    state = 'unresolved'
    if span >= 2*PI and abs(speed) > 1e-3:
        state = 'drift'
    elif len(st) >= 5 and section_span < .008 and abs(section_rate) < 1e-4:
        if span < .025 and R > .9999 and abs(trend) < 1e-4 and abs(speed) < 3e-4:
            if abs(angle) < .03:
                state = 'in'
            elif PI-abs(angle) < .03:
                state = 'anti'
            elif abs(section_rate) < 1e-6 and section_span < .001:
                # Slow secular motion can resemble an intermediate lock over 60 s.
                state = 'intermediate'
        elif span >= .025:
            # Require a repeatable waveform, not only nearly coincident section values.
            times = st[:-1,None]+np.diff(st)[:,None]*np.arange(32)/32
            curves = np.interp(times, t, y)
            repeat_error = np.max(np.ptp(curves, axis=0))
            if repeat_error < .2*span and abs(trend) < 3e-4:
                state = 'periodic'
    return dict(state=state, mean_pi=angle/PI, R=R, circular_sd=np.sqrt(-2*np.log(min(1., max(R, 1e-300)))),
                mean_domega=speed, trend=trend, span=span, section_span=section_span,
                section_rate=section_rate, repeat_error=repeat_error, crossings=len(st),
                lifted_start=y[0], lifted_end=y[-1], final_pi=np.angle(np.exp(1j*y[-1]))/PI)


def reduce_grid(folder, config, examples):
    rows = []
    previous = {}
    for r in read(folder/'runs.csv'):
        if r['warning']:
            continue
        with np.load(folder/(r['key']+'.npz')) as f:
            x, sec = f['trace'], f['section']
            if config['mode'] == 'continue':
                job = r['key'].split('_')[0]
                if job in previous:
                    expected = previous[job].copy()
                    expected[1] += config.get('kick', 0.)*(1 if r['direction']=='up' else -1)
                    np.testing.assert_array_equal(expected, f['first'])
                previous[job] = f['last']
        dt = config['dt']*config['stride']
        metrics = classify(x, sec, dt, config['burn'])
        rows.append(dict(grid=folder.name, duration=config['duration'], burn=config['burn'], **r, **metrics))
        if folder.name == 'coarse' and float(r['k']) == 0 and float(r['psi0']) == -.875:
            if (float(r['sigma']), float(r['w'])) in [(5., .5), (.1, 1.), (5., 3.5)]:
                examples['case_'+r['sigma']+'_'+r['w']] = np.column_stack((np.arange(len(x))*dt, x[:,1]-x[:,0]))
        if folder.name == 'long' and float(r['w']) in (2.2, 2.5, 2.8):
            examples[r['w']+'_'+r['psi0']] = np.column_stack((np.arange(len(x))*dt, x[:,1]-x[:,0]))[::5]
    return rows


def roots(rows):
    """Linearly interpolate sign changes in the odd component on the phase circle."""
    grouped = {}
    for r in rows:
        if r['grid'] == 'slopes':
            continue
        key = (r['grid'], float(r['k']), float(r['w']))
        grouped.setdefault(key, {})[round(float(r['psi0']), 10)] = float(r['gamma'])
    result = []
    for (grid,k,w), vals in grouped.items():
        if not all(-u in vals for u in vals if 0 < u < 1):
            continue
        pairs = sorted((u, (v-vals[-u])/2) for u,v in vals.items() if 0 < u < 1)
        for (u,a), (v,b) in zip(pairs, pairs[1:]):
            if a*b >= 0:
                continue
            root = u - a*(v-u)/(b-a)
            for sign in [-1,1]:
                result.append(dict(grid=grid,k=k,w=w,psi_pi=sign*root,
                                   slope=(b-a)/((v-u)*PI), left_pi=u, right_pi=v))
    return result


def local_slopes(rows):
    grouped = {}
    for r in rows:
        key = (float(r['k']), float(r['w']))
        grouped.setdefault(key, {})[float(r['psi0'])] = float(r['gamma'])
    result = []
    for (k,w), v in sorted(grouped.items()):
        h = min(abs(z) for z in v)
        b = round(1-h, 10)
        origin, anti = (v[h]-v[-h])/(2*PI*h), (v[-b]-v[b])/(2*PI*h)
        result.append(dict(k=k, w=w, in_slope=origin, anti_slope=anti,
                           in_bias=(v[h]+v[-h])/2, anti_bias=(v[-b]+v[b])/2))
    return result


def compare(raw, closed, opened):
    # Evaluate the weak prediction along the observed trajectory, not just at psi0.
    curves = {}
    for r in opened:
        if r['grid'] in ('open_coarse', 'open_fine'):
            key = float(r['k']), float(r['w'])
            curves.setdefault(key, {})[float(r['psi0'])] = float(r['gamma'])
    rows = []
    for r in closed:
        key = float(r['k']), float(r['w'])
        if key not in curves or r['grid'] not in ('weak','coarse','fine') or float(r['psi0']) in (-1., 0.):
            continue
        curve = curves[key]
        with np.load(raw/r['grid']/(r['key']+'.npz')) as f:
            sec = f['section']
        t, y = sec[sec[:,0] >= r['burn']].T
        if len(t) < 2:
            continue
        g = np.interp(y/PI, list(curve), list(curve.values()), period=2.)
        prediction = float(r['sigma'])*np.sum(np.diff(t)*(g[:-1]+g[1:])/2)/(t[-1]-t[0])
        measured = (y[-1]-y[0])/(t[-1]-t[0])
        rows.append(dict(grid=r['grid'], k=key[0], w=key[1], sigma=r['sigma'], psi0=r['psi0'],
                         predicted=prediction, measured=measured))
    return rows


def growth(raw, closed):
    """Finite-time separation of paired runs near 0 and pi, retaining mechanical states."""
    paired = {}
    for r in closed:
        if r['grid'] not in ('probes', 'probes_half'):
            continue
        psi = float(r['psi0'])
        key = (r['grid'],float(r['sigma']),float(r['w']), 'in' if abs(psi)<.5 else 'anti')
        with np.load(raw/r['grid']/(r['key']+'.npz')) as f:
            sec = f['section']
        paired.setdefault(key,{})[np.sign(psi)] = sec
    output = []
    for (name,gain,w,branch), pair in sorted(paired.items()):
        if len(pair) != 2:
            continue
        n = min(len(pair[-1]),len(pair[1]))
        left, right = pair[-1][:n], pair[1][:n]
        t = (left[:,0]+right[:,0])/2
        dy = abs(np.angle(np.exp(1j*(right[:,1]-left[:,1]))))
        # Do not fit across departure from the local neighborhood.
        use = (t >= 15) & (np.maximum.accumulate(dy) < .25) & (dy > 1e-9)
        rate = slope(t[use],np.log(dy[use])) if use.sum() >= 6 else np.nan
        output.append(dict(grid=name,sigma=gain,w=w,branch=branch,rate=rate,
                           samples=use.sum(),initial_gap=dy[0],final_gap=dy[-1]))
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('raw', type=Path)
    p.add_argument('out', type=Path)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    configs, examples = {}, {}
    closed, opened, warnings = [], [], []
    for f in sorted(a.raw.glob('*/config.json')):
        folder = f.parent
        config = configs[folder.name] = json.loads(f.read_text())
        is_map = (folder/'map.csv').exists()
        rows = read(folder/('map.csv' if is_map else 'runs.csv'))
        bad = [r for r in rows if r['warning']]
        warnings.extend(dict(grid=folder.name, message=r['warning'], run=str(r)) for r in bad)
        if is_map:
            write(a.out/'map.csv', rows)
            continue
        n = len(config['k'])*len(config['sigma'])*len(config['psi'])*len(config['w'])
        if config['mode'] == 'continue':
            n *= 2
        if len(rows) != n:
            raise ValueError(f'{folder}: expected {n} rows, found {len(rows)}')
        if config['mode'] == 'open':
            opened.extend(dict(grid=folder.name, **r) for r in rows if not r['warning'])
        else:
            closed.extend(reduce_grid(folder, config, examples))
    (a.out/'configs.json').write_text(json.dumps(configs, indent=2))
    (a.out/'warnings.json').write_text(json.dumps(warnings, indent=2))
    if opened:
        write(a.out/'open.csv', opened)
        interior = roots(opened)
        if interior:
            write(a.out/'interior.csv', interior)
        nearby = [r for r in opened if r['grid'] == 'slopes']
        if nearby:
            write(a.out/'slopes.csv', local_slopes(nearby))
    if closed:
        write(a.out/'closed.csv', closed)
        rates = growth(a.raw, closed)
        if rates:
            write(a.out/'growth.csv', rates)
        comparison = compare(a.raw, closed, opened)
        if comparison:
            write(a.out/'comparison.csv', comparison)
    np.savez_compressed(a.out/'traces.npz', **examples)
    print(f'{len(closed)} closed, {len(opened)} open, {len(warnings)} warnings')


if __name__ == '__main__':
    main()
