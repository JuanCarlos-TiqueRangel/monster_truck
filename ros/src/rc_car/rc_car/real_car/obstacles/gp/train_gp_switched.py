#!/usr/bin/env python3
"""Train your SVGPRegressor on the logs the node writes (logs/episode_*.csv, logs/ground_*.csv):
    python3 train_gp.py gp/svgp_latest.pt logs/episode_*.csv
The GP learns what the model in mppi_numba.py gets wrong in one 20 ms step:
    input  X_k = [x, v, theta, omega, P_k]
    target Y_k = ([v, omega]_{k+1} measured - one model step from sample k, GP off) / dt,
             then a centred mean over SMOOTH samples (the model is subtracted first, so its PWM jumps never
             reach the targets).
The model step is mppi_numba.step_model: drive model on the ground in the drive band, RLS model otherwise,
chosen per sample with the reference the log shows (ref_cmd_deg), exactly as the rollouts choose it.
Dropped: speed-estimate glitches, OptiTrack/EKF position jumps, irregular intervals, and the parked part
before the first and after the last throttle command.
"""
import sys
from pathlib import Path
import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
for _sub in ("mppi", "rls", "gp"):
    sys.path.insert(0, str(_ROOT / _sub))

from mppi_numba import step_model, is_drive, DRIVE_C    # the exact model the rollouts use
from rls import nominal_rls_parameters
from simple_svgp import SVGPRegressor, SVGPConfig

LOG_COLUMNS = ["t", "mcu_time_us", "x", "v", "pitch", "pitch_rate", "pwm", "ref_cmd_deg"]   # one row per ESP32 sample
DT = 0.02
V_MAX = 8.0          # m/s: a faster speed estimate is a glitch (seen: 0.13 -> 86 m/s in one sample)
DV_MAX = 150.0        # m/s^2: a larger measured speed change in one sample is a glitch
SMOOTH = 5           # samples (0.1 s): centred mean of the one-step error, against sensor noise
KEEP_BEFORE = 0.5    # s of the log kept before the first PWM != 1500
KEEP_AFTER = 3.0     # s kept after the last PWM != 1500 (the truck rolls to a stop)


def model_step(v, th, w, hist, ref_deg, a, dt=DT):
    """One rollout step without the GP (as _end_step), hist = [P_k .. P_k-5]: returns (v1, w1)."""
    drive = is_drive(ref_deg, th, w)
    _, v1, _, w1 = step_model((0.0, v, th, w), hist, a, DRIVE_C, 0.0, 0.0, drive, True, dt)
    return v1, w1


def signed_speed(x, v, t):
    """Logs before 27 Nov store |v|: take the sign from the position. Logs with signed v are kept as they are."""
    if (v < -0.05).any():
        return v
    dx = np.convolve(np.gradient(x, t), np.ones(5) / 5, mode="same")
    return np.where(dx < -0.05, -np.abs(v), np.abs(v))


def episode_samples(csv_path, a=None):
    """GP training pairs from one log."""
    a = nominal_rls_parameters() if a is None else np.asarray(a, dtype=np.float64)
    d = np.genfromtxt(csv_path, delimiter=",", names=True)
    n = d.size
    if n < 10 + SMOOTH:
        return np.empty((0, 5)), np.empty((0, 2))
    
    t = np.cumsum(np.r_[0.0, np.diff(d["mcu_time_us"]) % 2**32]) * 1e-6
    x = d["x"]
    th = d["pitch"]
    w = d["pitch_rate"]
    pwm = d["pwm"]
    ref = d["ref_cmd_deg"]

    v = signed_speed(x, d["v"], t)

    ok_step = np.abs(np.diff(t) - DT) < 0.25 * DT                        # k -> k+1 is one ESP32 sample
    ok_step &= (np.abs(v[:-1]) < V_MAX) & (np.abs(v[1:]) < V_MAX) & (np.abs(np.diff(v)) / DT < DV_MAX)
    ok_step &= np.abs(np.diff(x)) < 1.5 * V_MAX * DT                     # OptiTrack / EKF position jump
    active = np.flatnonzero(pwm != 1500)
    if len(active) == 0:
        return np.empty((0, 5)), np.empty((0, 2))
    in_window = (t >= t[active[0]] - KEEP_BEFORE) & (t <= t[active[-1]] + KEEP_AFTER)

    Y = np.full((n, 2), np.nan)                                         # one-step error of the model
    for k in range(5, n - 1):
        if ok_step[k - 5:k + 1].all() and in_window[k]:                 # PWM history and this step are clean
            v1, w1 = model_step(v[k], th[k], w[k], pwm[k - 5:k + 1][::-1].copy(), ref[k], a)
            Y[k] = [(v[k + 1] - v1) / DT, (w[k + 1] - w1) / DT]

    kernel = np.ones(SMOOTH) / SMOOTH                                   # centred mean; NaN if any sample is missing
    Ys = np.column_stack([np.convolve(Y[:, j], kernel, mode="same") for j in range(2)])
    X = np.column_stack([x, v, th, w, pwm])
    good = np.isfinite(Ys).all(axis=1) & np.isfinite(X).all(axis=1)
    good[: SMOOTH // 2] = good[n - SMOOTH // 2:] = False
    return X[good], Ys[good]


def train_gp(gp_path, csv_paths, svgp_cfg=None):
    """Your class: observe every sample of every log, end_episode() fits, save()."""
    gp = SVGPRegressor(svgp_cfg if svgp_cfg is not None else SVGPConfig(n_inducing=64))
    n = 0
    for path in csv_paths:
        X, Y = episode_samples(path)
        for xi, yi in zip(X, Y):
            gp.observe(xi, yi)
        n += len(X)
        print(f"[train_gp] {path}: {len(X)} samples")
    if n == 0:
        raise SystemExit("no training samples in the logs")
    gp.end_episode()
    Path(gp_path).parent.mkdir(parents=True, exist_ok=True)
    gp.save(gp_path)
    print(f"[train_gp] trained on {n} samples ({len(gp.X_train)} used), saved {gp_path}")
    return gp


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(__doc__)
    else:
        train_gp(sys.argv[1], sys.argv[2:])