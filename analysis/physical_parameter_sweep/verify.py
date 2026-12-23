"""Cross-check all completed checkpoints independently of worker ordering."""
from summarize import D, HERE, PARTS
import numpy as np
import pandas as pd

m=pd.read_csv(D/'mass.csv')
t=pd.read_csv(D/'trials.csv')
h=pd.read_csv(D/'harmonics.csv')
c=pd.read_csv(D/'crossings.csv')
g=pd.read_csv(D/'growth.csv')
s=pd.read_csv(D/'starts.csv')
assert len(m)==76 and m.max_error.max()<1e-15
assert t.groupby(['key','tick']).ip.nunique().eq(20).all()
assert len(t)==20*len(h)
assert not t.duplicated(['key','tick','ip']).any()
assert not g.duplicated(['key','tick','branch','sigma']).any()
assert not s.duplicated(['key','tick','psi','sigma']).any()
assert set(t.key)==set(m.key) and set(g.sigma)==set(s.sigma)=={.1,5}
for key,r in t.groupby('key'):
    assert set(range(50,501,10))<=set(r.tick)
assert np.isfinite(t[['gamma','residual','yaw_drift']].to_numpy()).all()
assert (c.right-c.left<.0100001).all()
assert np.all(t.loc[t.key=='dry','fluid1_amp']==0)
assert t.residual.abs().max()<1e-10
for n in ('1','2'):
    np.testing.assert_allclose(h[[p+n for p in PARTS]].sum(axis=1),h['a'+n],atol=1e-10)
assert np.isclose(c.query("key=='base' and metric=='a1'").x.item(),2.483,atol=.001)
prev=pd.read_csv(HERE.parent/'cross_frequency_response/data/transition.csv')
match=h[h.key=='base'].merge(prev,on='x',suffixes=['','_old'])
assert len(match)>=8
delta=(match.a1-match.a1_old).abs().max()
assert delta<2e-5,delta
f=pd.read_csv(D/'feedback.csv')
assert len(f)==40 and f.nominal.notna().all()
assert (f.right-f.left<.0100001).all()
assert len(pd.read_csv(D/'long_starts.csv'))==15
assert len(pd.read_csv(D/'drift.csv'))==64
assert len(pd.read_csv(D/'extended.csv'))==80
assert len(s)==90
for axis in ['rho','J']:
    for ext in ['png','pdf']:
        images=list((HERE/'figures').glob(axis+'_*.'+ext))
        assert len(images)==10 and all(p.stat().st_size>3000 for p in images)
print('Open trials, frequency settings, growth pairs, starts',len(t),len(h),len(g),len(s))
print('Max error against previous a1 on common grid',delta)
print('Largest torque closure error',t.residual.abs().max())
print('All checks passed.')
