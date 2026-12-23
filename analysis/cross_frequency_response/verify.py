"""Numerical integrity checks for the saved measurements, matrix and coupling."""
import hashlib
import json
import numpy as np
import pandas as pd
from analyze import DATA, GAIT, HERE, KEYS, measurements, z, fourier


def verify():
    config=json.loads((GAIT/'configs.json').read_text())['open_fine']
    for file,checksum in config['hashes'].items():
        assert hashlib.sha256((HERE.parents[1]/file).read_bytes()).hexdigest()==checksum,file
    raw=measurements()
    assert len(raw)==24*187*7 and not raw.duplicated(KEYS+['case']).any()
    grid=sorted(set(range(50,501,5))|set(range(200,321)))
    for _,rows in raw.groupby(['case','k','A']):
        np.testing.assert_array_equal(np.rint(np.sort(rows.x)*100),grid)
    for col in 'rom1 rom2 speed1 speed2 torque1 torque2 motor_rom1 motor_rom2'.split():
        assert raw[col].between(0,1).all()
    assert (raw.query('k==.03 & A==40').stable==1).all()
    r=pd.read_csv(DATA/'response.csv').sort_values(KEYS)
    assert len(r)==24*187
    cases={c:d.sort_values(KEYS) for c,d in raw.groupby('case')}
    a=cases['A1']
    np.testing.assert_allclose(z(a,'theta1'),0)
    np.testing.assert_allclose(z(cases['A2'],'theta2'),0)
    np.testing.assert_allclose(z(cases['Y'],'q1'),0,atol=1e-13)
    np.testing.assert_allclose(z(r,'G12')*z(a,'theta2'),z(a,'q1'),atol=1e-10)
    np.testing.assert_allclose(z(r,'H1')*z(r,'H2'),z(r,'G12'),atol=1e-9)
    np.testing.assert_allclose(z(r,'B11')+z(r,'B12'),z(r,'G_plus'),atol=1e-9)
    np.testing.assert_allclose(z(r,'B11')-z(r,'B12'),z(r,'G_minus'),atol=1e-9)
    for name in ('P1','P2'):
        d=cases[name]
        for i in (1,2):
            yp=z(r,f'PD{i}1')*z(d,'theta1')+z(r,f'PD{i}2')*z(d,'theta2')
            np.testing.assert_allclose(yp,z(d,f'q{i}'),atol=1e-9)
    residual=z(a,'spring')+z(a,'fluid')+z(a,'constraint')-z(a,'bias')-z(a,'Mqa')-z(a,'Mqq')-z(a,'Mqt')
    assert np.max(abs(residual[a.stable==1]))<1e-12
    problem=a[abs(residual)>=1e-12]
    check=pd.read_csv(DATA/'solver.csv')
    assert (problem.k==0).all() and (problem.A==3).all()
    assert set(problem.x)<=set(check.x)
    assert np.max(abs(residual))<1e-10
    assert check[check.tolerance<=1e-10].residual_fundamental.max()<1e-12
    # Synthetic phasor with nonzero phase: verify both sign and factor of two.
    phi=2*np.pi*np.arange(512)/512
    psi=2*np.pi*np.arange(16)/16
    G=.2-.04j
    amp=np.radians(40)
    lim=.3927
    q1=amp*np.real(G*np.exp(1j*(phi[None,:]+psi[:,None])))
    q2=amp*np.real(G*np.exp(1j*phi))
    gamma=np.mean((-np.cos(phi)*q1+np.cos(phi[None,:]+psi[:,None])*q2)/(2*lim),axis=1)
    np.testing.assert_allclose(fourier(psi,gamma),[amp*G.imag/(2*lim)]+[0]*6,atol=1e-13)
    replay=pd.read_csv(DATA/'gamma_tests.csv')
    assert len(replay)==240
    np.testing.assert_allclose(replay.gamma,replay.archived,atol=1e-10)
    np.testing.assert_allclose(replay.sensor_reconstruction,replay.archived,atol=5e-7)
    f=pd.read_csv(DATA/'force_gamma.csv')
    assert len(f)==480 and f.replay_error.abs().max()<1e-6
    np.testing.assert_allclose(f.fluid+f.bias+f.yaw_inertia+f.passive_inertia+
                               f.drive_inertia+f.constraint,f.unclipped,atol=1e-10)
    assert np.max(abs(f[f.fixed==1].sensor))<1e-9
    for ext in ['png','pdf']:
        files=list((HERE/'figures').glob('*.'+ext))
        assert len(files)==15
        for path in files:
            if ext=='pdf':
                assert path.read_bytes().rstrip().endswith(b'%%EOF')
            else:
                assert path.read_bytes().startswith(b'\x89PNG')
    print('Verified model hashes, grids, constraints, MIMO and modal identities, torques, coupling sign, replay and figures.')


if __name__=='__main__':
    verify()
