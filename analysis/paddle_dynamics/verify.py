"""Numerical regression checks for measurement, filtering and model export."""
import json
import numpy as np
import simulate as sim
from identify import MODELS, errors, holdout, predict, read, response


def check_spectrum():
    period = 2/3.12
    t = np.arange(0, 6*period, .001)
    u = 2*np.pi*t/period
    y = np.column_stack([t, np.zeros(len(t)), .7*np.cos(u),
                         .3+1.4*np.cos(u-.6)+.14*np.cos(3*u)])
    h, thd, dc, drift, _ = sim.spectrum(y, 0, period, 6)
    np.testing.assert_allclose(h[1]/h[0], 2*np.exp(-.6j), atol=1e-6)
    np.testing.assert_allclose(thd, [0,.1], atol=1e-5)
    np.testing.assert_allclose(dc, np.degrees(.3), atol=1e-4)
    assert abs(drift) < 1e-5


def check_measurements():
    r = read('response.csv')
    assert len(set(zip(r['k'], r['omega_pi'], r['A_deg']))) == len(r)
    for k in sim.K:
        np.testing.assert_array_equal(r['omega_pi'][(r['k']==k)&(r['stage']=='base')], sim.GRID)
        assert set(r['A_deg'][r['k']==k]) == {1,3,5,10}
    np.testing.assert_allclose(response(r), r['q_deg']/r['theta_deg']*np.exp(1j*np.deg2rad(r['phase_deg'])))
    flags = [r[name+'_rate'] for name in ('torque','speed','paddle')]
    assert np.all((np.min(flags,axis=0)>=0) & (np.max(flags,axis=0)<=1))
    assert np.array_equal(np.any(flags,axis=0),r['limited'])
    tr = read('traces.csv')
    for k in sim.K:
        for x in np.unique(tr['omega_pi']):
            part = tr[(tr['k']==k)&(tr['omega_pi']==x)]
            t = part['time_s']
            design = np.column_stack([np.ones_like(t),np.cos(np.pi*x*t),np.sin(np.pi*x*t)])
            coef = np.linalg.lstsq(design,np.column_stack([part['theta_rad'],part['q_rad']]),rcond=None)[0]
            z = coef[1]-1j*coef[2]
            expected = response(r[(r['A_deg']==3)&(r['omega_pi']==x)&(r['k']==k)])[0]
            np.testing.assert_allclose(z[1]/z[0],expected,rtol=.02 if k==0 else .002)


def check_models():
    data = read('response.csv')
    r = data[(data['A_deg']==3)&(data['converged']==1)]
    metrics = np.genfromtxt(MODELS/'metrics.csv',delimiter=',',names=True,dtype=None,encoding='utf-8')
    for m in json.loads((MODELS/'transfer.json').read_text()):
        k, name, p = m['k'], m['model'], m['parameters']
        assert np.all(np.roots(m['den']).real < 0)
        group = r[r['k']==k]
        s = 1j*group['omega']
        yp = predict(m, group['omega'])
        if p:
            if k:
                np.testing.assert_allclose(p['wn'], np.sqrt(k/p['J']))
                physical = -(p['a']*s**2+p['b']*s)/(p['J']*s**2+p['c']*s+k)
            else:
                physical = -(p['a_J']*s+p['b_J'])/(s+p['c_J'])
                if name=='physical':
                    assert 'J' not in p
            np.testing.assert_allclose(yp,physical)
        sel = holdout(group)
        row = metrics[(metrics['k']==k)&(metrics['model']==name)&(metrics['split']=='test')][0]
        for key,value in errors(response(group)[sel],yp[sel]).items():
            np.testing.assert_allclose(row[key],value)


if __name__ == '__main__':
    check_spectrum()
    check_measurements()
    check_models()
    print('Spectrum, traces, sweep, transfer functions and validation scores verified.')
