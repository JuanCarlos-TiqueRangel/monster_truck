"""Where one solve spends its time, without and with the GP:  python3 mppi/solve_timing.py gp/svgp_latest.pt"""
import sys, math, time, numpy as np
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent

for _sub in ("mppi", "gp", "rls"):
    _path = str(_ROOT / _sub)

    if _path not in sys.path:
        sys.path.insert(0, _path)

import numba, torch
import mppi_numba as M
from params_mppi import WheelieParams, MPPIConfig, ABConfig
from rls import nominal_rls_parameters, ROLLOUT
from simple_svgp import SVGPRegressor

T = {"begin_step": 0.0, "gp": 0.0, "end_step": 0.0}
def timed(name, f):
    def g(*a):
        t0 = time.perf_counter(); r = f(*a); T[name] += time.perf_counter() - t0; return r
    return g

M._begin_step, M._end_step = timed("begin_step", M._begin_step), timed("end_step", M._end_step)
ctrl = M.MPPINumba(WheelieParams(), MPPIConfig(), nominal_rls_parameters(), integrator="rk4")
gp_call = M.MPPINumba._gp_residual
ctrl._gp_residual = timed("gp", lambda S, p: gp_call(ctrl, S, p))
ROLLOUT.latency_steps = 1
ROLLOUT.set_initial((4.0, 0.0, True, False), [1900.0, 1900.0, 1880.0, 1850.0, 1800.0, 1750.0], -60.0)
state, goal, u_prev = np.array([1.2, 1.8, math.radians(-48.0), -2.0]), ABConfig.goal_x, np.array([-60.0, 1500.0])
gp = SVGPRegressor.load(sys.argv[1]) if len(sys.argv) > 1 else None

for label, g in (("RLS only", None), ("RLS + GP", gp)):
    if label == "RLS + GP" and g is None:
        continue
    ctrl.set_gp(g)
    for _ in range(5): ctrl.solve(state, goal, u_prev)
    for k in T: T[k] = 0.0
    tot = []
    for _ in range(100):
        t0 = time.perf_counter(); ctrl.solve(state, goal, u_prev); tot.append(time.perf_counter() - t0)
    parts = {k: 1e3 * v / 100 for k, v in T.items()}
    print("%-9s solve median %5.1f ms | per solve: begin_step %5.1f, gp %5.1f, end_step %5.1f, rest %4.1f ms" % (
        label, 1e3 * np.median(tot), parts["begin_step"], parts["gp"], parts["end_step"], 1e3 * np.mean(tot) - sum(parts.values())))

if gp is not None:                                   # the same 20 GP calls back to back, outside a solve
    S = np.random.rand(ctrl.K, 4) * [5, 3, -1, 2]; p = 1300 + 500 * np.random.rand(ctrl.K); t = []
    for _ in range(30):
        t0 = time.perf_counter()
        for _ in range(20): gp_call(ctrl, S, p)
        t.append(time.perf_counter() - t0)
    print("GP alone: 20 calls back to back %.1f ms (graph %s)" % (1e3 * np.median(t), ctrl.graph is not None if hasattr(ctrl, "graph") else "n/a"))
print("numba threads %d (layer %s), torch threads %d" % (numba.get_num_threads(), numba.threading_layer(), torch.get_num_threads()))