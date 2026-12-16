#!/usr/bin/env python3
"""Checks for the MPPI, an episode log and the GP.

  python3 check_mppi.py speed [gp_file]           solve time like the node (K, N from params_mppi), without/with the GP,
                                                       for 4 numba thread counts, split into begin_step / GP / end_step
  python3 check_mppi.py episode logs/episode_X.csv     how the run went: wheelie, PID copy, model error (+ GP)
  python3 check_mppi.py heldout logs/episode_*.csv     train the GP on all logs but the last, test it on the last:
                                                       one-step error and pitch predicted 0.3 / 0.5 s ahead
"""
import sys
import math
import time
import tempfile
from pathlib import Path
import numpy as np
import numba
import torch

ROOT = Path(__file__).resolve().parent.parent
for sub in ("mppi", "rls", "gp"):
    sys.path.insert(0, str(ROOT / sub))

from params_mppi import WheelieParams, MPPIConfig, ABConfig
from rls import FirmwarePID, nominal_rls_parameters, ROLLOUT
import mppi_numba
from mppi_numba import MPPINumba, step_model
from train_gp import episode_samples, train_gp, signed_speed, V_MAX, DV_MAX, DT
from simple_svgp import SVGPRegressor

GP_FILE = ROOT / "gp" / "svgp_latest.pt"


def rms(a):
    value = np.sqrt(np.mean(np.square(a), axis=0))
    return value


def log_time(d):
    """seconds from the first sample; the ESP32 micros() counter wraps every 71.6 min"""
    t = np.cumsum(np.r_[0.0, np.diff(d["mcu_time_us"]) % 2**32]) * 1e-6
    return t


# ============================================================
# 1. SPEED: like the node (K, N from params_mppi), without and with the GP
# ============================================================

SPLIT = {"begin_step": 0.0, "gp": 0.0, "end_step": 0.0}       # seconds, summed over the timed solves


def timed(name, function):
    """the same function, adding its time to SPLIT[name]"""
    def wrapper(*args):
        t0 = time.perf_counter()
        result = function(*args)
        SPLIT[name] += time.perf_counter() - t0
        return result
    return wrapper


def check_speed(gp_file=GP_FILE, solves=500, warm_up=50):
    p = WheelieParams()
    cfg = MPPIConfig()
    ctrl = MPPINumba(p, cfg, nominal_rls_parameters(), integrator="rk4")
    ROLLOUT.latency_steps = 1
    ROLLOUT.set_initial((4.0, 0.0, True, False), [1900.0, 1900.0, 1880.0, 1850.0, 1800.0, 1750.0], -60.0)
    state = np.array([1.2, 1.8, math.radians(-48.0), -2.0])          # mid-wheelie
    goal = ABConfig.goal_x
    u_prev = np.array([-60.0, 1500.0])                                 # last command: wheelie
    gp = None
    if Path(gp_file).exists():
        gp = SVGPRegressor.load(gp_file)

    # time the three parts of every horizon step: begin_step (numba), GP (torch), end_step (numba)
    gp_call = ctrl.gp_residual
    mppi_numba.begin_step = timed("begin_step", mppi_numba.begin_step)
    mppi_numba.end_step = timed("end_step", mppi_numba.end_step)
    ctrl.gp_residual = timed("gp", gp_call)

    max_threads = numba.get_num_threads()
    print(f"K {ctrl.K}, N {cfg.N}, numba layer {numba.threading_layer()}, {max_threads} threads at most. "
          f"ms per solve; OK if 99% < 20 ms (50 Hz)")
    print("                    threads  median    99%    max | begin_step     GP  end_step  rest")
    for label, g in (("two RLS", None), ("two RLS + GP", gp)):
        if label == "two RLS + GP" and g is None:
            print(f"two RLS + GP: no {gp_file} yet, skipped")
            continue
        ctrl.set_gp(g)
        for threads in range(max_threads, max(max_threads - 4, 0), -1):
            numba.set_num_threads(threads)
            for i in range(warm_up):                 # the first solves after set_gp / a thread change are slower
                ctrl.solve(state, goal, u_prev)
            for name in SPLIT:
                SPLIT[name] = 0.0
            times = []
            for i in range(solves):
                t0 = time.perf_counter()
                ctrl.solve(state, goal, u_prev)
                times.append(1e3 * (time.perf_counter() - t0))

            begin = 1e3 * SPLIT["begin_step"] / solves
            gp_ms = 1e3 * SPLIT["gp"] / solves
            end = 1e3 * SPLIT["end_step"] / solves
            rest = np.mean(times) - begin - gp_ms - end
            p99 = np.percentile(times, 99)
            if p99 < 20.0:
                verdict = "OK"
            else:
                verdict = "TOO SLOW"
            print(f"{label:20s} {threads:3d}  {np.median(times):7.1f} {p99:6.1f} {max(times):6.1f} | "
                  f"{begin:10.1f} {gp_ms:6.1f} {end:9.1f} {rest:5.1f}  {verdict}")
    numba.set_num_threads(max_threads)

    if gp is None:
        return
    # the same N GP calls back to back, without numba in between: if this is much faster than the GP column
    # above, the time is lost between numba and the GPU (clocks, threads), not in the GP itself
    rng = np.random.default_rng(0)
    S = np.column_stack([rng.uniform(0.0, 5.0, ctrl.K), rng.uniform(-0.5, 3.0, ctrl.K),
                         rng.uniform(-1.1, 0.05, ctrl.K), rng.normal(0.0, 2.0, ctrl.K)])
    pwm = rng.uniform(1300.0, 1800.0, ctrl.K)
    times = []
    for i in range(50):
        t0 = time.perf_counter()
        for n in range(cfg.N):
            gp_call(S, pwm)
        times.append(1e3 * (time.perf_counter() - t0))
    n_inducing = gp.models[0].variational_strategy.inducing_points.shape[0]
    print(f"GP alone, {cfg.N} calls back to back ({n_inducing} inducing points on {gp.device}, "
          f"CUDA graph {ctrl.graph is not None}): median {np.median(times):.1f} ms per solve")

    # the GP as the solve sees it must give your predict_torch_fast's numbers
    gv, gw = gp_call(S, pwm)
    X = torch.from_numpy(np.column_stack([S, pwm]).astype(np.float32))
    reference = gp.predict_torch_fast(X).numpy()
    diff = max(np.abs(gv - reference[:, 0]).max(), np.abs(gw - reference[:, 1]).max())
    print(f"GP in the solve vs gp.predict_torch_fast: max difference {diff:.1e} "
          f"(outputs up to {np.abs(reference).max():.1f})")


# ============================================================
# 2. ONE EPISODE: wheelie, PID copy, model error
# ============================================================

def check_episode(path):
    d = np.genfromtxt(path, delimiter=",", names=True)
    pitch_deg = np.degrees(d["pitch"])
    ref = d["ref_cmd_deg"]
    pwm = d["pwm"]
    t = log_time(d)
    print(f"{path}: {len(d)} samples, {t[-1]:.1f} s")

    # wheelie
    wheelie = ref <= -50.0
    if wheelie.any():
        t_first = t[np.argmax(wheelie)]
        up = np.nonzero((pitch_deg < -50.0) & (t >= t_first))[0]
        if len(up):
            lift = f"{t[up[0]] - t_first:.2f} s after the first wheelie reference"
        else:
            lift = "never reached -50 deg"
        flip = ""
        if pitch_deg.min() < -80.0:
            flip = "  FLIP (< -80 deg)"
        err = pitch_deg[wheelie] - ref[wheelie]
        print(f"  wheelie: {wheelie.mean() * t[-1]:.1f} s with a wheelie reference | -50 deg {lift} | "
              f"pitch error mean {err.mean():+.1f} deg, RMS {rms(err):.1f} deg | deepest {pitch_deg.min():.1f} deg{flip}")
    else:
        print("  wheelie: MPPI never sent a wheelie reference")

    # PID copy (the rollouts start from it): replay it like the node does and compare with the ESP32 PWM
    pid = FirmwarePID()
    mismatch = 0
    copy = np.zeros(len(d))
    for k in range(len(d)):
        copy[k] = pid.step(pitch_deg[k], math.floor(d["mcu_time_us"][k] / 1000.0), d["pitch_rate"][k], ref[k])
        if pwm[k] == 1500 and abs(copy[k] - pwm[k]) > 1:
            mismatch += 1
        else:
            mismatch = 0
        if mismatch >= 3:
            pid.reset()
    active = (pwm != 1500) & (ref < -10.0)      # ESP32 throttling in wheelie mode (before the start it ignores commands)
    if active.any():
        diff = np.abs(copy - pwm)[active]
        print(f"  PID copy vs ESP32 PWM (while throttling): median |diff| {np.median(diff):.0f} us, "
              f"within 10 us {100 * np.mean(diff <= 10):.0f} %, within 50 us {100 * np.mean(diff <= 50):.0f} %")

    # model error: one-step residual = what the GP has to learn
    X, Y = episode_samples(path)
    air = X[:, 2] < math.radians(-20.0)
    line = f"  two RLS one-step error RMS: all v_dot {rms(Y)[0]:.2f} m/s2, omega_dot {rms(Y)[1]:.1f} rad/s2"
    if air.any():
        line += f" | in wheelie (pitch < -20 deg) v_dot {rms(Y[air])[0]:.2f}, omega_dot {rms(Y[air])[1]:.1f}"
    print(line)
    if GP_FILE.exists():
        gp = SVGPRegressor.load(GP_FILE)
        E = Y - gp.predict(X, return_std=False)[0]
        line = f"  with the GP:                all v_dot {rms(E)[0]:.2f} m/s2, omega_dot {rms(E)[1]:.1f} rad/s2"
        if air.any():
            line += f" | in wheelie v_dot {rms(E[air])[0]:.2f}, omega_dot {rms(E[air])[1]:.1f}"
        print(line + "   (only fair if this log was NOT used to train the GP)")


# ============================================================
# 3. HELD-OUT: does the GP predict an episode it has not seen?
# ============================================================

def pitch_prediction_error(gp, path, steps=(15, 25), stride=5):
    """From the logged state every 0.1 s, predict the pitch 0.3 / 0.5 s ahead with the logged PWM (open loop,
    no PID: this tests the model alone, the same step_model as the rollouts) and compare with the measured
    pitch. Returns ({steps: mean error in deg}, number of starts) or None."""
    import torch
    a = nominal_rls_parameters()
    d = np.genfromtxt(path, delimiter=",", names=True)
    t = log_time(d)
    x = d["x"]
    th = d["pitch"]
    w = d["pitch_rate"]
    pwm = d["pwm"]
    v = signed_speed(x, d["v"], t)
    ok = ((np.abs(np.diff(t) - DT) < 0.25 * DT) & (np.abs(v[:-1]) < V_MAX) & (np.abs(v[1:]) < V_MAX)
          & (np.abs(np.diff(v)) / DT < DV_MAX) & (np.abs(np.diff(x)) < 1.5 * V_MAX * DT))
    H = max(steps)

    starts = []
    for k in range(5, len(d) - H - 1, stride):
        if ok[k - 5:k + H].all() and (pwm[k - 5:k + H] != 1500).any():
            starts.append(k)
    if len(starts) == 0:
        return None
    k0 = np.array(starts)

    S = np.column_stack([x[k0], v[k0], th[k0], w[k0]]).astype(float)
    err = {}
    for j in range(H):
        kk = k0 + j
        if gp is None:
            gv = np.zeros(len(k0))
            gw = np.zeros(len(k0))
        else:
            X = torch.from_numpy(np.column_stack([S, pwm[kk]]).astype(np.float32))
            r = gp.predict_torch_fast(X).numpy()
            gv = r[:, 0].astype(float)
            gw = r[:, 1].astype(float)
        for i in range(len(k0)):
            k = kk[i]
            s = (S[i, 0], S[i, 1], S[i, 2], S[i, 3])
            hist = pwm[k - 5:k + 1][::-1].copy()
            S[i] = step_model(s, hist, a, gv[i], gw[i], True, DT)
        if j + 1 in steps:
            err[j + 1] = np.degrees(np.abs(S[:, 2] - th[k0 + j + 1])).mean()

    n_starts = len(k0)
    return err, n_starts


def check_heldout(paths):
    if len(paths) < 2:
        raise SystemExit("give at least 2 logs: the last one is held out")
    train = paths[:-1]
    test = paths[-1]
    with tempfile.TemporaryDirectory() as tmp:
        gp = train_gp(Path(tmp) / "gp.pt", train)
    X, Y = episode_samples(test)
    E = Y - gp.predict(X, return_std=False)[0]
    before = rms(Y)
    after = rms(E)
    print(f"held out: {Path(test).name}")
    for o, name in enumerate(("v_dot", "omega_dot")):
        print(f"  one-step {name:9s} error RMS: two RLS {before[o]:.2f} -> two RLS+GP {after[o]:.2f} "
              f"({100 * (1 - after[o] / before[o]):+.0f} % better)")

    rls_only = pitch_prediction_error(None, test)
    with_gp = pitch_prediction_error(gp, test)
    if rls_only is None:
        print("  pitch prediction: no throttle in this log, skipped")
        return
    e0 = rls_only[0]
    n = rls_only[1]
    e1 = with_gp[0]
    for k, label in ((15, "0.3 s"), (25, "0.5 s")):
        print(f"  pitch predicted {label} ahead, mean error: two RLS {e0[k]:.1f} -> two RLS+GP {e1[k]:.1f} deg "
              f"({100 * (1 - e1[k] / e0[k]):+.0f} % better, {n} starts)  <- what matters for MPPI")


if __name__ == "__main__":
    mode = ""
    if len(sys.argv) > 1:
        mode = sys.argv[1]
    if mode == "speed" and len(sys.argv) > 2:
        check_speed(sys.argv[2])
    elif mode == "speed":
        check_speed()
    elif mode == "episode" and len(sys.argv) == 3:
        check_episode(sys.argv[2])
    elif mode == "heldout":
        check_heldout(sys.argv[2:])
    else:
        print(__doc__)