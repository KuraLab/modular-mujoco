"""Coverage, provenance, scaling, unit and numerical closure checks."""
from pathlib import Path
import numpy as np
import pandas as pd
from settings import D, HERE, PREV, CASES, STAGES, CLOSED, OLD, METRICS, tag

m=pd.read_csv(D/'mass.csv')
h=pd.read_csv(D/'harmonics.csv')
c=pd.read_csv(D/'crossings.csv')
d=pd.read_csv(D/'conditions.csv')
assert set(d.key)==set(CASES) and d.key.is_unique
assert m.max_error.max()<1e-15 and len(m)==len(CASES)*4
assert set(m.key)==set(h.key)==set(d.key)
assert not h.duplicated(['key','x']).any()
assert (c[c.metric.isin(METRICS)].eval('right-left')<.0100001).all()
for letter,pairs in STAGES.items():
    assert set(d[d.experiments.str.contains(letter)].key)=={tag(*p) for p in pairs}
np.testing.assert_allclose(m[m.pose==0].M00,m[m.pose==0].J)
np.testing.assert_allclose(h.Omega,h.x*np.pi*np.sqrt(h.J/h.k))
archive=pd.read_csv(PREV/'data/harmonics.csv')
archive=archive[archive.key.isin(OLD)].replace({'key':OLD})
shared=h.merge(archive,on=['key','x'],suffixes=['','_old'])
assert len(shared)==len(archive)
for col in METRICS+['a2','fluid1','fluid2','yaw_inertia1','yaw_inertia2']:
    np.testing.assert_allclose(shared[col],shared[col+'_old'],atol=1e-11,rtol=1e-10)
assert h[['closure1','closure2']].abs().max().max()<1e-10
steady=0
for row in d.itertuples():
    t=pd.read_csv(D/'trials'/(row.key+'.csv'))
    assert set(range(50,501,10))<=set(t.tick)
    assert len(t)==20*row.points and not t.duplicated(['tick','ip']).any()
    assert np.isfinite(t[['gamma','theta1_amp','q1_amp','yaw_drift','residual']]).all().all()
    assert t.residual.abs().max()<1e-10
    # Reconstruct a signed term independently from each side's measured phasor.
    def real(side):
        return t[f'fluid{side}_amp']*np.cos(np.deg2rad(t[f'fluid{side}_deg'].fillna(0)))
    np.testing.assert_allclose((real(2)-real(1))/(4*row.k*.3927),t.fluid,atol=1e-10)
    steady+=int(t.steady.sum())
models=pd.read_csv(D/'models.csv')
assert len(models)==40
p=pd.read_csv(D/'predictions.csv')
assert p.loc[p.key!=tag(1,1),'held_out'].notna().all()
for row in models.query("model=='M1'").itertuples():
    s=p[(p.metric==row.metric)&(p.region==row.region)&(p.model==row.model)].merge(d,on='key')
    z=np.sqrt(s.k/s.J)
    np.testing.assert_allclose(row.C_dimensionless, z@s.measured/(z@z),rtol=1e-10)
g=pd.read_csv(D/'growth.csv')
f=pd.read_csv(D/'feedback.csv')
assert set(g.key)=={tag(*p) for p in CLOSED}
assert not g.duplicated(['key','branch','tick','sigma']).any()
assert len(f.groupby(['key','branch','sigma']))==4*len(CLOSED)
assert ((f.right-f.left).dropna()<.0100001).all()
for ext in ('png','pdf'):
    files=list((HERE/'figures').glob('*.'+ext))
    assert len(files)==13 and all(p.stat().st_size>3000 for p in files)
print('Cases, grids, open trials, settled, growth pairs:',len(d),len(h),len(h)*20,steady,len(g))
print('Reused grids:',len(shared),'max errors:',h[['closure1','closure2']].abs().max().to_list())
print('All checks passed.')
