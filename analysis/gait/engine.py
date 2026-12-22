"""Build a local MuJoCo step loop and drive the two-module model without a viewer."""
import ctypes as ct
import math
from pathlib import Path
import subprocess
import sys

import mujoco as mj
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'src/controller/scripts'))
import module_cpg as cpg

MODEL = cpg.MODEL_DIR / 'test_2_tetra.xml'


def build(directory):
    lib = Path(mj.__file__).parent
    target = Path(directory).resolve() / 'step.so'
    subprocess.run(['g++', '-std=c++17', '-O3', '-shared', '-fPIC', str(HERE / 'step.cpp'),
                    '-I', str(lib / 'include'), str(lib / ('libmujoco.so.' + mj.__version__)),
                    '-Wl,-rpath,' + str(lib), '-o', str(target)], check=True)
    return target


class Engine:
    def __init__(self, library):
        self.step = ct.CDLL(str(library)).simulate
        self.step.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_double, ct.c_double,
                              *([ct.c_void_p] * 5)]
        m = self.model = cpg.load_cpg_model(MODEL, False)
        self.dt = m.opt.timestep
        rows = []
        self.paddles = []
        for prefix in ('r1_', 'r2_'):
            motor = m.joint(prefix + 'motor_hinge')
            paddle = m.joint(prefix + 'paddle_hinge')
            self.paddles.append(paddle.id)
            rows.append([motor.qposadr[0], motor.dofadr[0], paddle.qposadr[0],
                         m.actuator(prefix + 'motor_tau').id, paddle.dofadr[0]])
        self.indices = np.array(rows, dtype=np.int32)
        self.control = np.array([math.radians(cpg.AMPLITUDE_DEG), cpg.MOTOR_KP, cpg.MOTOR_KD,
                                 cpg.MOTOR_MAX_SPEED, cpg.SENSOR_SIGN, m.jnt_range[self.paddles[0], 1]])
        self.data = mj.MjData(m)

    def reset(self, k, psi):
        self.model.jnt_stiffness[self.paddles] = k
        self.model.qpos_spring[self.indices[:, 2]] = 0
        mj.mj_resetData(self.model, self.data)
        self.phi = np.array([0., psi], dtype=float)

    def run(self, omega, sigma, seconds):
        n = round(seconds / self.dt)
        trace = np.empty((n+1, 8))
        hits = np.zeros(4, dtype=np.int32)
        stop = self.step(self.model._address, self.data._address, n, omega, sigma,
                         *(a.ctypes.data for a in (self.phi, self.control, self.indices, trace, hits)))
        if stop or not np.isfinite(trace).all():
            raise ArithmeticError(f'failure at step {stop}, warnings={self.data.warning.number.tolist()}')
        return trace, hits / n
