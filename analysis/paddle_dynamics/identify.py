"""Complex least squares with real coefficients and stable denominators."""
import csv
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE/'data'
MODELS = HERE/'models'


def read(name):
    return np.genfromtxt(DATA/name, delimiter=',', names=True, dtype=None, encoding='utf-8')


def response(r):
    return r['real'] + 1j*r['imag']


def holdout(r):
    # Fixed 0.10-wide intervals, identical for all springs, including the fine grid.
    return np.rint(100*r['omega_pi']).astype(int) % 40 < 10


def stack(z):
    return np.concatenate([z.real, z.imag], axis=0)


def optimize(r, kind):
    """Profile out numerator coefficients at every nonlinear denominator trial."""
    from scipy.optimize import least_squares
    s, y, k = 1j*r['omega'], stack(response(r)), r['k']
    if kind in ('shared', 'clean'):
        starts = [(1.4e-5, c) for c in (2e-5, 1e-4, 5e-4)]
        bounds = ([1e-9, 1e-10], [.1, .1])

        def basis(J, c):
            return np.column_stack([-s*s, -s]) / (J*s*s + c*s + k)[:, None]
    else:
        center = np.sqrt(k[0]/1.4e-5) if k[0] else 10.
        first = kind in ('first', 'lead') or (kind == 'physical' and k[0] == 0)
        if first:
            starts = [(p,) for p in (.5, 5, 25, 100)]
            bounds = ([1e-4], [1e5])
        else:
            starts = [(w, z) for w in (center, 10., 30.) for z in (.15, 1.)]
            bounds = ([1e-3, 1e-6], [1e4, 1e3])
            if kind == 'third':
                starts = [(w, z, p) for w, z in starts for p in (2., 40.)]
                bounds = ([*bounds[0], 1e-4], [*bounds[1], 1e5])

        def basis(*args):
            den = denominator(kind, args)
            powers = numerator_powers(kind, len(den)-1)
            return np.column_stack([s**p for p in powers])/np.polyval(den, s)[:, None]

    def solve(logp):
        mat = stack(basis(*np.exp(logp)))
        coef = np.linalg.lstsq(mat, y, rcond=None)[0]
        return mat@coef-y, coef

    def trial(initial):
        return least_squares(lambda p: solve(p)[0], np.log(initial), bounds=np.log(bounds),
                             max_nfev=600, ftol=1e-12, gtol=1e-13, xtol=1e-12)

    result = min((trial(p) for p in starts), key=lambda x: x.cost)
    if not result.success:
        raise RuntimeError(result.message)
    return np.exp(result.x), solve(result.x)[1]


def denominator(kind, p):
    if len(p) == 1:
        return np.array([1., p[0]])
    wn, zeta = p[:2]
    den = np.array([1., 2*zeta*wn, wn**2])
    return np.convolve(den, [1., p[2]]) if kind == 'third' else den


def numerator_powers(kind, order):
    if kind in ('first', 'constant'):
        return [0]
    if kind == 'physical' and order == 2:
        return [2, 1]
    return range(order, -1, -1)


def transfer(kind, fit, k):
    p, coef = fit
    params = {}
    if kind in ('shared', 'clean'):
        J, c = p
        a, b = coef
        den, num = np.array([J, c, k])/J, np.array([-a, -b, 0.])/J
        if k == 0:
            den, num = den[:-1], num[:-1]
        params.update(J=J, c=c, a=a, b=b)
    else:
        den = denominator(kind, p)
        num = np.zeros(len(den))
        for power, value in zip(numerator_powers(kind, len(den)-1), coef):
            num[-power-1] = value
        if kind == 'physical' and k:
            J = k/den[-1]
            params.update(J=J, c=J*den[1], a=-J*num[0], b=-J*num[1])
    if kind in ('physical', 'shared', 'clean'):
        params.update(c_J=den[1], a_J=-num[0], b_J=-num[1])
        if k:
            params.update(wn=np.sqrt(den[2]), zeta=den[1]/(2*np.sqrt(den[2])))
    return dict(k=k, model=kind, parameters=params, num=np.trim_zeros(num, 'f').tolist(),
                den=den.tolist(), poles=[[z.real, z.imag] for z in np.roots(den)],
                zeros=[[z.real, z.imag] for z in np.roots(num)])


def predict(model, omega):
    s = 1j*omega
    return np.polyval(model['num'], s)/np.polyval(model['den'], s)


def errors(y, pred):
    diff = pred-y
    return dict(rmse=np.sqrt(np.mean(abs(diff)**2)),
                nrmse=np.linalg.norm(diff)/np.linalg.norm(y),
                phase_mae_deg=np.mean(abs(np.angle(pred/y, deg=True))),
                peak_error=max(abs(diff)))


def write(name, rows):
    with (MODELS/name).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
                                lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main():
    MODELS.mkdir(exist_ok=True)
    data = read('response.csv')
    amplitude = []
    for r in data[data['A_deg'] != 3]:
        base = data[(data['k'] == r['k']) & (data['omega_pi'] == r['omega_pi'])
                    & (data['A_deg'] == 3)][0]
        ratio = response(r)/response(base)
        amplitude.append(dict(k=r['k'], omega_pi=r['omega_pi'], A_deg=r['A_deg'],
                              both_converged=int(r['converged'] and base['converged']),
                              either_limited=int(r['limited'] or base['limited']),
                              gain_change=abs(ratio)-1, phase_change_deg=np.angle(ratio, deg=True),
                              rel_error=abs(ratio-1)))
    write('amplitude.csv', amplitude)
    data = data[(data['A_deg'] == 3) & (data['converged'] == 1)]
    train = data[~holdout(data)]
    common = {'shared': optimize(train, 'shared'),
              'clean': optimize(train[train['limited'] == 0], 'clean')}
    models, scores, params, points, peaks = [], [], [], [], []
    pooled = {}
    for k in np.unique(data['k']):
        r = data[data['k'] == k]
        test = holdout(r)
        y = response(r)
        idx = np.argmax(abs(y))
        peak = dict(k=k, omega_pi=r['omega_pi'][idx], omega=r['omega'][idx],
                    gain=abs(y[idx]), phase_deg=np.angle(y[idx], deg=True),
                    interior=int(0 < idx < len(r)-1), limited=r['limited'][idx])
        peaks.append(peak)
        kinds = ['first', 'lead', 'constant', 'physical', 'quadratic', 'third']
        for kind in kinds + ['shared', 'clean']:
            fit = common[kind] if kind in common else optimize(r[~test], kind)
            m = transfer(kind, fit, k)
            models.append(m)
            yp = predict(m, r['omega'])
            pooled.setdefault(kind, []).append(yp)
            for split, sel in [('train', ~test), ('test', test)]:
                err = errors(y[sel], yp[sel])
                scores.append(dict(k=k, model=kind, order=len(m['den'])-1, split=split,
                                   count=sum(sel), **err))
            if m['parameters']:
                params.append(dict(k=k, model=kind, **m['parameters']))
                if k:
                    peak[kind+'_wn'] = m['parameters']['wn']
                    peak[kind+'_zeta'] = m['parameters']['zeta']
                    band = np.linspace(.25, 8, 7751)
                    mag = abs(predict(m, np.pi*band))
                    peak[kind+'_max_omega_pi'] = band[mag.argmax()]
                    peak[kind+'_max_gain'] = mag.max()
            for x, truth, pred, val in zip(r['omega_pi'], y, yp, test):
                points.append(dict(k=k, omega_pi=x, model=kind, split='test' if val else 'train',
                                   real=pred.real, imag=pred.imag, error=abs(pred-truth)))
            print(f'{k:5g} {kind:10} {err["nrmse"]*100:6.2f}% {err["phase_mae_deg"]:6.2f} deg',
                  ' '.join(f'{key}={v:.4g}' for key, v in m['parameters'].items()))
    totals = []
    for name, groups in pooled.items():
        for subset, mask in [('all', holdout(data)), ('unlimited', holdout(data) & (data['limited'] == 0))]:
            err = errors(response(data)[mask], np.concatenate(groups)[mask])
            totals.append(dict(model=name, test_subset=subset, count=sum(mask), **err))
    write('validation.csv', totals)
    (MODELS/'transfer.json').write_text(json.dumps(models, indent=2, allow_nan=False)+'\n')
    write('metrics.csv', scores)
    write('parameters.csv', params)
    write('predictions.csv', points)
    write('peaks.csv', peaks)


if __name__ == '__main__':
    main()
