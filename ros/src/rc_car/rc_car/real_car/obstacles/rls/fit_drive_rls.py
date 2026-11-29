#!/usr/bin/env python3
"""Identify the drive-mode speed model with RLS (same update as rls.rls_update) from flat-ground logs:
    python3 fit_drive_rls.py logs/ground_*.csv
Prints the held-out speed error 0.5 s ahead (each log tested with the parameters from the others), then fits
on all logs and writes rls/drive_params.json, which mppi_numba.py loads at start.
Features (signed speed v, P = PWM 5 samples back, u = (P - 1500)/100, r = (1500 - P)/100):
    forward  P >= 1560:          [1, u, v]
    coast    1475 < P < 1560:    [sign(v), v]
    brake    P <= 1475, v > 0:   [r, v]
    reverse  P <= 1475, v <= 0:  [r, v]
"""
import sys, json
from pathlib import Path
import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
for _sub in ("mppi", "rls", "gp"):
    sys.path.insert(0, str(_ROOT / _sub))

from mppi_numba import step_model, DRIVE_PWM_FWD, DRIVE_PWM_REV, DRIVE_V_STOP, DRIVE_PARAMS_FILE
from rls import nominal_rls_parameters
from train_gp import signed_speed, DT, V_MAX, KEEP_BEFORE, KEEP_AFTER

DELAY = 5                 # samples: the model uses P_j-5
LAMBDA = 1.0              # forgetting factor (0.999 is the lowest that did not hurt on the 27 Nov logs)
SIGMA = 2.0               # m/s^2, measurement noise of the speed derivative
NAMES = ["fwd_1", "fwd_u", "fwd_v", "coast_sign", "coast_v", "brake_r", "brake_v", "rev_r", "rev_v"]


def features(P, v):
    phi = np.zeros(9)
    if P >= DRIVE_PWM_FWD:
        phi[0:3] = [1.0, (P - 1500.0) / 100.0, v]
    elif P <= DRIVE_PWM_REV:
        r = (1500.0 - P) / 100.0
        phi[5:7] = [r, v] if v > DRIVE_V_STOP else [0.0, 0.0]
        phi[7:9] = [0.0, 0.0] if v > DRIVE_V_STOP else [r, v]
    else:
        phi[3:5] = [np.sign(v) * (abs(v) > DRIVE_V_STOP), v]
    return phi


def rls_update(a, P, phi, y, lam=LAMBDA, sigma=SIGMA):
    """One RLS step (Joseph form, as rls.rls_update)."""
    H = phi[None, :]
    Pp = P / lam
    K = Pp @ H.T / (H @ Pp @ H.T + sigma ** 2)[0, 0]
    a = a + (K * (y - H @ a)).ravel()
    I = np.eye(a.size)
    P = (I - K @ H) @ Pp @ (I - K @ H).T + sigma ** 2 * K @ K.T
    return a, 0.5 * (P + P.T)


def load(path):
    d = np.genfromtxt(path, delimiter=",", names=True)
    t = d["mcu_time_us"] * 1e-6
    x, pwm = d["x"], d["pwm"]
    v = signed_speed(x, d["v"], t)
    active = np.flatnonzero(pwm != 1500)
    ok = (t >= t[active[0]] - KEEP_BEFORE) & (t <= t[active[-1]] + KEEP_AFTER) & (np.abs(v) < V_MAX)
    ok &= np.r_[np.abs(np.diff(x)) < 1.5 * V_MAX * DT, True] & np.r_[np.abs(np.diff(t) - DT) < 0.25 * DT, True]
    v_dot = np.convolve(v, np.arange(4, -5, -1) / (60.0 * DT), mode="same")   # Savitzky-Golay (9, 2) derivative
    return dict(v=v, pwm=pwm, ok=ok, x=x, th=d["pitch"], w=d["pitch_rate"], v_dot=v_dot)


def fit(logs, a=None, P=None):
    a = np.zeros(9) if a is None else a.copy()
    P = 1e4 * np.eye(9) if P is None else P.copy()
    for L in logs:
        for k in range(max(DELAY, 4), len(L["v"]) - 4):
            if L["ok"][k - 4:k + 5].all():
                a, P = rls_update(a, P, features(L["pwm"][k - DELAY], L["v"][k]), L["v_dot"][k])
    return a, P


def speed_error(L, c, H=25, stride=10):
    """RMS speed error 0.5 s ahead, open loop from the measured state with the logged PWM (rollout step_model)."""
    a_rls, p, err = nominal_rls_parameters(), L["pwm"], []
    for k0 in range(6, len(p) - H - 1, stride):
        if not L["ok"][k0:k0 + H + 1].all():
            continue
        x, v, th, w = L["x"][k0], L["v"][k0], L["th"][k0], L["w"][k0]
        for j in range(H):
            k = k0 + j
            x, v, th, w = step_model((x, v, th, w), p[k - 5:k + 1][::-1].copy(), a_rls, c, 0.0, 0.0, True, True, DT)
        err.append(v - L["v"][k0 + H])
    return float(np.sqrt(np.mean(np.square(err))))


if __name__ == "__main__":
    paths = sys.argv[1:]
    if not paths:
        raise SystemExit(__doc__)
    logs = [load(p) for p in paths]
    if len(logs) > 1:
        for i, p in enumerate(paths):
            a, _ = fit([L for j, L in enumerate(logs) if j != i])
            print(f"held out {Path(p).name}: speed error 0.5 s ahead {speed_error(logs[i], a):.2f} m/s")
    a, P = fit(logs)
    json.dump({"a": a.tolist(), "P": P.tolist(), "names": NAMES, "lam": LAMBDA, "sigma_v_dot": SIGMA,
               "delay_samples": DELAY, "pwm_fwd": DRIVE_PWM_FWD, "pwm_rev": DRIVE_PWM_REV,
               "trained_on": [Path(p).name for p in paths]}, open(DRIVE_PARAMS_FILE, "w"), indent=1)
    print("parameters:", " ".join(f"{n}={x:+.3f}" for n, x in zip(NAMES, a)))
    print(f"saved {DRIVE_PARAMS_FILE} (mppi_numba.py loads it at start)")