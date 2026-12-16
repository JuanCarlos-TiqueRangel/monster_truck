#!/usr/bin/env python3
"""Learning after each episode, kept only if it does not hurt (run after the episode, like train_gp.py):
    python3 update_rls.py logs/episode_<stamp>.csv [more episodes, oldest first]
For each episode the four RLS continue from rls/two_rls_params.json through the episode's samples (rls_update with
lambda LAMBDA and safe=True). The new parameters are kept only if the whole-run errors on the reference logs (the logs
the model was fitted on: wheelie runs closed loop with the PID copy, flat runs open loop with the logged PWM) stay within
1 % of the fitted model's errors, every metric; otherwise the parameter file stays as it was.
"""
import sys
import glob
import json
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "rls"))
import rls
from fit_rls import load, samples

REFERENCE = sorted(glob.glob(str(ROOT / "logs" / "episode_exp_*.csv"))) + sorted(glob.glob(str(ROOT / "logs" / "ground_*.csv")))
TOL = 1.01


def reference_runs(paths):
    """each run from 0.5 s before its first throttle to 3 s after its last; wheelie runs use the logged reference
    (0 outside the throttle pulses), flat runs the logged PWM"""
    runs = []
    for path in paths:
        log = load(path)
        t = log["t"]
        pwm = log["pwm"]
        active = np.flatnonzero(pwm != 1500)
        window = np.flatnonzero((t >= t[active[0]] - 0.5) & (t <= t[active[-1]] + 3.0))
        k0 = max(window[0], 6)
        k1 = window[-1]

        ref = np.zeros(len(pwm))
        on = np.diff(np.r_[0, (pwm != 1500).astype(int), 0])
        for k_on, k_end in zip(np.flatnonzero(on == 1), np.flatnonzero(on == -1)):
            ref[k_on:k_end] = log["ref"][k_on:k_end]

        h0 = []
        for j in range(6):
            h0.append(pwm[k0 - j])

        part = slice(k0, k1 + 1)
        run = {"n": k1 - k0 + 1,
               "wheelie": bool((ref < -27.5).any()),
               "s0": [log["x"][k0], log["v"][k0], log["theta"][k0], log["omega"][k0]],
               "h0": h0,
               "ref": ref[part],
               "pwm": pwm[part],
               "v": log["v"][part],
               "good": log["good"][part],
               "theta_deg": np.degrees(log["theta"][part])}
        runs.append(run)
    return runs


def padded(runs, key, length):
    """one row per run, each padded with its last value to the same length"""
    rows = []
    for run in runs:
        values = run[key]
        tail = np.full(length - run["n"], values[-1])
        rows.append(np.r_[values, tail])
    table = torch.tensor(np.array(rows), dtype=torch.float64)
    return table


def derivative(s, h, a):
    """d/dt [x, v, theta, omega] for all runs, PWM history held"""
    v_dot, omega_dot = rls.accel_torch(s, h, a)
    x_dot = torch.stack([s[:, 1], v_dot, s[:, 3], omega_dot], dim=-1)
    return x_dot


def robust_median(values):
    """median that counts a run whose simulation blew up (nan) as infinitely bad"""
    values = np.array(values)
    values = np.where(np.isfinite(values), values, np.inf)
    med = np.median(values)
    return med


def errors(a, runs):
    """[nose-up pitch error (median over wheelie runs), wheelie speed RMS (median), flat speed RMS (mean),
    flat pitch RMS (mean)]; wheelie runs whose pitch passed -80 deg are left out (flips are not modelled)"""
    n_runs = len(runs)
    length = 0
    for run in runs:
        length = max(length, run["n"])

    wheelie = []
    s0 = []
    h0 = []
    for run in runs:
        wheelie.append(run["wheelie"])
        s0.append(run["s0"])
        h0.append(run["h0"])
    wheelie = torch.tensor(wheelie)
    s = torch.tensor(s0, dtype=torch.float64)
    h = torch.tensor(h0, dtype=torch.float64)
    ref = padded(runs, "ref", length)
    logged_pwm = padded(runs, "pwm", length)
    a = torch.as_tensor(a, dtype=torch.float64)
    c = rls.FirmwareConfig()
    pid = {"err_sum": torch.zeros(n_runs, dtype=torch.float64),
           "last_err": torch.zeros(n_runs, dtype=torch.float64),
           "running": torch.ones(n_runs, dtype=torch.bool),
           "flipped": torch.zeros(n_runs, dtype=torch.bool)}

    states = [s]
    for i in range(length - 1):
        h = torch.cat([h[:, :1], h[:, :-1]], dim=1)
        pid_pwm, pid = rls.pid_step_torch(pid, s[:, 2], s[:, 3], ref[:, i], c)
        h[:, 0] = torch.where(wheelie, pid_pwm, logged_pwm[:, i])
        k1 = derivative(s, h, a)
        k2 = derivative(s + 0.5 * rls.DT * k1, h, a)
        k3 = derivative(s + 0.5 * rls.DT * k2, h, a)
        k4 = derivative(s + rls.DT * k3, h, a)
        s = s + rls.DT / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        states.append(s)
    simulated = torch.stack(states, dim=1).numpy()

    nose_up = []
    wheelie_speed = []
    flat_speed = []
    flat_pitch = []
    with np.errstate(all="ignore"):
        for run, traj in zip(runs, simulated):
            pitch_sim = np.degrees(traj[:run["n"], 2])
            speed_sim = traj[:run["n"], 1]
            if run["wheelie"] and run["theta_deg"].min() > -80.0:
                up = run["theta_deg"] < -10.0
                nose_up.append(np.mean(np.abs(pitch_sim - run["theta_deg"])[up]))
                wheelie_speed.append(np.sqrt(np.mean((speed_sim - run["v"])[run["good"]] ** 2)))
            elif not run["wheelie"]:
                flat_speed.append(np.sqrt(np.mean((speed_sim - run["v"]) ** 2)))
                flat_pitch.append(np.sqrt(np.mean((pitch_sim - run["theta_deg"]) ** 2)))

    result = np.array([robust_median(nose_up), robust_median(wheelie_speed), np.mean(flat_speed), np.mean(flat_pitch)])
    return result


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)

    runs = reference_runs(REFERENCE)
    with open(rls.PARAMS_FILE) as f:
        info = json.load(f)
    a = rls.nominal_rls_parameters()
    P = rls.nominal_rls_covariance()
    base = errors(np.array(info["a_fit"]), runs)
    print("fitted model: nose-up %.2f deg, wheelie speed %.3f m/s, flat speed %.3f m/s, flat pitch %.2f deg" % tuple(base))

    for path in sys.argv[1:]:
        name = Path(path).name
        a_new = a
        P_new = P
        n_samples = 0
        n_skipped = 0
        for state_prev, pwm_hist, state_next, v_dot in samples(path):
            a_new, P_new, step = rls.rls_update(state_prev, pwm_hist, state_next, rls.DT, a_new, P_new, v_dot,
                                                rls.LAMBDA, safe=True)
            n_samples += 1
            n_skipped += len(step["skipped"])
        if n_samples == 0:
            print(f"{name}: no usable samples, nothing learned")
            continue

        new = errors(a_new, runs)
        keep = bool(np.all(np.isfinite(new)) and np.all(new <= TOL * base))
        if keep:
            verdict = "KEPT"
        else:
            verdict = "rejected"
        print(f"{name}: {n_samples} samples ({n_skipped} row updates skipped) -> {new[0]:.2f} deg, {new[1]:.3f}, "
              f"{new[2]:.3f} m/s, {new[3]:.2f} deg  {verdict}", flush=True)

        if keep:
            a = a_new
            P = P_new
            if "updated_with" not in info:
                info["updated_with"] = []
            info["updated_with"].append(name)
            rls.save_parameters(a, P, trained_on=info["trained_on"], a_fit=info["a_fit"], updated_with=info["updated_with"])