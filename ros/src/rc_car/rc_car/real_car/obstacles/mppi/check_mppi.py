#!/usr/bin/env python3
"""Checks for the MPPI, an episode log and the GP.

  python3 check_mppi.py speed [gp_file]           solve time like the node (K, N from params_mppi), without/with the GP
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

_ROOT = Path(__file__).resolve().parent.parent
for _sub in ("mppi", "rls", "gp"):
    sys.path.insert(0, str(_ROOT / _sub))

from params_mppi import WheelieParams, MPPIConfig, ABConfig
from rls import FirmwarePID, nominal_rls_parameters, ROLLOUT
from mppi_numba import MPPINumba, step_model, is_drive, DRIVE_C
from train_gp import episode_samples, train_gp, signed_speed, V_MAX, DV_MAX, DT
from simple_svgp import SVGPRegressor

GP_FILE = _ROOT / "gp" / "svgp_latest.pt"


def rms(a):
    return np.sqrt(np.mean(np.square(a), axis=0))


# ============================================================
# 1. SPEED: like the node (K, N from params_mppi), without and with the GP
# ============================================================

def check_speed(gp_file=GP_FILE):
    p, cfg = WheelieParams(), MPPIConfig()
    ctrl = MPPINumba(p, cfg, nominal_rls_parameters(), integrator="rk4")
    ROLLOUT.latency_steps = 1
    ROLLOUT.set_initial((4.0, 0.0, True, False), [1900.0, 1900.0, 1880.0, 1850.0, 1800.0, 1750.0], -60.0)
    state = np.array([1.2, 1.8, math.radians(-48.0), -2.0])          # mid-wheelie
    goal, u_prev = ABConfig.goal_x, np.array([-60.0, 1500.0])          # last command: wheelie
    gp = SVGPRegressor.load(gp_file) if Path(gp_file).exists() else None

    for label, g in (("RLS only", None), ("RLS + GP", gp)):
        if label == "RLS + GP" and g is None:
            print(f"RLS + GP: no {gp_file} yet, skipped")
            continue
        ctrl.set_gp(g)
        ctrl.solve(state, goal, u_prev)
        times = []
        for _ in range(200):
            t0 = time.perf_counter()
            ctrl.solve(state, goal, u_prev)
            times.append(1e3 * (time.perf_counter() - t0))
        extra = "" if g is None else f", {g.models[0].variational_strategy.inducing_points.shape[0]} inducing points on {g.device}"
        print(f"{label} (K {ctrl.K}, N {cfg.N}{extra}): median {np.median(times):.1f} ms, "
              f"99% {np.percentile(times, 99):.1f} ms, max {max(times):.1f} ms  -> "
              f"{'OK' if np.percentile(times, 99) < 20.0 else 'TOO SLOW for 50 Hz'}")


# ============================================================
# 2. ONE EPISODE: wheelie, PID copy, model error
# ============================================================

def check_episode(path):
    d = np.genfromtxt(path, delimiter=",", names=True)
    pitch_deg, ref, pwm = np.degrees(d["pitch"]), d["ref_cmd_deg"], d["pwm"]
    t = (d["mcu_time_us"] - d["mcu_time_us"][0]) * 1e-6
    print(f"{path}: {len(d)} samples, {t[-1]:.1f} s")

    # wheelie
    wheelie = ref <= -50.0
    if wheelie.any():
        t_first = t[np.argmax(wheelie)]
        up = np.nonzero((pitch_deg < -50.0) & (t >= t_first))[0]
        lift = f"{t[up[0]] - t_first:.2f} s after the first wheelie reference" if len(up) else "never reached -50 deg"
        err = pitch_deg[wheelie] - ref[wheelie]
        print(f"  wheelie: {wheelie.mean() * t[-1]:.1f} s with a wheelie reference | -50 deg {lift} | "
              f"pitch error mean {err.mean():+.1f} deg, RMS {rms(err):.1f} deg | deepest {pitch_deg.min():.1f} deg"
              f"{'  FLIP (< -80 deg)' if pitch_deg.min() < -80.0 else ''}")
    else:
        print("  wheelie: MPPI never sent a wheelie reference")

    # PID copy (the rollouts start from it): replay it like the node does and compare with the ESP32 PWM
    pid, mismatch, copy = FirmwarePID(), 0, np.zeros(len(d))
    for k in range(len(d)):
        copy[k] = pid.step(pitch_deg[k], math.floor(d["mcu_time_us"][k] / 1000.0), d["pitch_rate"][k], ref[k])
        mismatch = mismatch + 1 if (pwm[k] == 1500 and abs(copy[k] - pwm[k]) > 1) else 0
        if mismatch >= 3:
            pid.reset()
    active = ((pwm != 1500) | (copy != 1500)) & (ref < -10.0)      # wheelie mode only (drive mode: ESC = MPPI throttle)
    if active.any():
        diff = np.abs(copy - pwm)[active]
        print(f"  PID copy vs ESP32 PWM (while throttling): median |diff| {np.median(diff):.0f} us, "
              f"within 10 us {100 * np.mean(diff <= 10):.0f} %, within 50 us {100 * np.mean(diff <= 50):.0f} %")

    # model error: one-step residual = what the GP has to learn
    X, Y = episode_samples(path)
    air = X[:, 2] < math.radians(-20.0)
    print(f"  RLS one-step error RMS: all v_dot {rms(Y)[0]:.2f} m/s2, omega_dot {rms(Y)[1]:.1f} rad/s2"
          + (f" | in wheelie (pitch < -20 deg) v_dot {rms(Y[air])[0]:.2f}, omega_dot {rms(Y[air])[1]:.1f}" if air.any() else ""))
    if GP_FILE.exists():
        gp = SVGPRegressor.load(GP_FILE)
        E = Y - gp.predict(X, return_std=False)[0]
        print(f"  with the GP:            all v_dot {rms(E)[0]:.2f} m/s2, omega_dot {rms(E)[1]:.1f} rad/s2"
              + (f" | in wheelie v_dot {rms(E[air])[0]:.2f}, omega_dot {rms(E[air])[1]:.1f}" if air.any() else "")
              + "   (only fair if this log was NOT used to train the GP)")


# ============================================================
# 3. HELD-OUT: does the GP predict an episode it has not seen?
# ============================================================

def pitch_prediction_error(gp, path, steps=(15, 25), stride=5):
    """From the logged state every 0.1 s, predict the pitch 0.3 / 0.5 s ahead with the logged PWM and reference
    (open loop, no PID: this tests the model alone, the same step_model as the rollouts) and compare with the
    measured pitch. Returns deg."""
    import torch
    a = nominal_rls_parameters()
    d = np.genfromtxt(path, delimiter=",", names=True)
    t, x, th, w, pwm, ref = d["mcu_time_us"] * 1e-6, d["x"], d["pitch"], d["pitch_rate"], d["pwm"], d["ref_cmd_deg"]
    v = signed_speed(x, d["v"], t)
    ok = ((np.abs(np.diff(t) - DT) < 0.25 * DT) & (np.abs(v[:-1]) < V_MAX) & (np.abs(v[1:]) < V_MAX)
          & (np.abs(np.diff(v)) / DT < DV_MAX) & (np.abs(np.diff(x)) < 1.5 * V_MAX * DT))
    H = max(steps)
    k0 = np.array([k for k in range(5, len(d) - H - 1, stride) if ok[k - 5:k + H].all() and (pwm[k - 5:k + H] != 1500).any()])
    if len(k0) == 0:
        return None
    S = np.column_stack([x[k0], v[k0], th[k0], w[k0]]).astype(float)
    err = {}
    for j in range(H):
        kk = k0 + j
        if gp is None:
            gv = gw = np.zeros(len(k0))
        else:
            r = gp.predict_torch_fast(torch.from_numpy(np.column_stack([S, pwm[kk]]).astype(np.float32))).numpy()
            gv, gw = r[:, 0].astype(float), r[:, 1].astype(float)
        for i in range(len(k0)):
            xx, vv, tt, ww = S[i]
            k = kk[i]
            S[i] = step_model((xx, vv, tt, ww), pwm[k - 5:k + 1][::-1].copy(), a, DRIVE_C,
                              gv[i], gw[i], is_drive(ref[k], tt, ww), True, DT)
        if j + 1 in steps:
            err[j + 1] = np.degrees(np.abs(S[:, 2] - th[k0 + j + 1])).mean()
    return err, len(k0)


def check_heldout(paths):
    if len(paths) < 2:
        raise SystemExit("give at least 2 logs: the last one is held out")
    train, test = paths[:-1], paths[-1]
    with tempfile.TemporaryDirectory() as tmp:
        gp = train_gp(Path(tmp) / "gp.pt", train)
    X, Y = episode_samples(test)
    E = Y - gp.predict(X, return_std=False)[0]
    before, after = rms(Y), rms(E)
    print(f"held out: {Path(test).name}")
    for o, name in enumerate(("v_dot", "omega_dot")):
        print(f"  one-step {name:9s} error RMS: RLS {before[o]:.2f} -> RLS+GP {after[o]:.2f} ({100 * (1 - after[o] / before[o]):+.0f} % better)")
    rls_only, with_gp = pitch_prediction_error(None, test), pitch_prediction_error(gp, test)
    if rls_only is None:
        print("  pitch prediction: no throttle in this log, skipped")
        return
    (e0, n), (e1, _) = rls_only, with_gp
    for k, label in ((15, "0.3 s"), (25, "0.5 s")):
        print(f"  pitch predicted {label} ahead, mean error: RLS {e0[k]:.1f} -> RLS+GP {e1[k]:.1f} deg "
              f"({100 * (1 - e1[k] / e0[k]):+.0f} % better, {n} starts)  <- what matters for MPPI")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "speed":
        check_speed(*sys.argv[2:3])
    elif mode == "episode" and len(sys.argv) == 3:
        check_episode(sys.argv[2])
    elif mode == "heldout":
        check_heldout(sys.argv[2:])
    else:
        print(__doc__)