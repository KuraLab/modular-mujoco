"""Run with .venv/bin/python -m unittest discover -s analysis/gait."""
import argparse
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from engine import build, cpg, Engine, MODEL
from sweep import sections, gamma
from reduce import classify, local_slopes


class GaitTest(unittest.TestCase):
    def test_reference_controller(self):
        with tempfile.TemporaryDirectory() as tmp:
            e = Engine(build(tmp))
            for k, sigma, w in [(0., .1, 1.), (.003, 5., 3.5), (.1, 0., 5.)]:
                omega = w*math.pi
                args = argparse.Namespace(model=MODEL, phi0=[0., -1.2], view=False,
                                          omega1=omega, omega2=omega, sigma=sigma,
                                          duration=3., out=Path(tmp)/'test.csv', log_every=1)
                cpg.run_cpg(args, paddle_stiffness=k)
                e.reset(k, -1.2)
                x, _ = e.run(omega, sigma, args.duration)
                original = np.loadtxt(args.out, delimiter=',', skiprows=1)
                np.testing.assert_allclose(x[:-1], original[:, [1,2,7,8,3,4,5,6]], atol=1e-11, rtol=0)

    def test_classification(self):
        t = np.arange(12001)*.01
        phase = math.pi*t
        def state(psi):
            x = np.column_stack((phase, phase + psi))
            return classify(x, sections(x, .01), .01, 60.)['state']
        self.assertEqual(state(0.), 'in')
        self.assertEqual(state(math.pi + .001*np.sin(phase)), 'anti')
        self.assertEqual(state(-1.), 'intermediate')
        self.assertEqual(state(.12*t), 'drift')
        self.assertEqual(state(.1*np.sin(phase)), 'periodic')
        self.assertEqual(state(.001*t), 'unresolved')
        self.assertEqual(state(.2+1e-5*t), 'unresolved')

    def test_antiphase_derivative_across_cut(self):
        rows = [dict(k=0., w=2., psi0=p, gamma=-math.sin(p*math.pi))
                for p in (-.99, -.01, .01, .99)]
        slopes = local_slopes(rows)[0]
        self.assertAlmostEqual(slopes['in_slope'], -1, places=3)
        self.assertAlmostEqual(slopes['anti_slope'], 1, places=3)

    def test_lifted_section(self):
        phase = np.arange(1000)*.02
        x = np.column_stack((phase, 1.01*phase+3.13))
        y = sections(x, .001)
        np.testing.assert_allclose(np.diff(y[:, 1]), .02*math.pi, atol=1e-12)

    def test_whole_period_average(self):
        phase = np.arange(11001)*.001*math.pi
        x = np.column_stack((phase, phase, np.cos(phase), np.zeros_like(phase)))
        mean, sd, n = gamma(x, .001, .3, 1.)
        self.assertEqual(n, 5)
        self.assertAlmostEqual(mean, .5)
        self.assertLess(sd, 1e-12)
