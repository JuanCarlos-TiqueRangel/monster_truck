#!/usr/bin/env python3
"""Held-out validation of a fixed continuous-time RLS dynamics model.

Requires rls.py (features_numpy, rk4_step) in the same directory.
No training or weight updates are performed.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from rls import N, rk4_step

# ============================================================
# SETTINGS
# ============================================================
ROOT = Path('/ros_ws/src/rc_car/rc_car/real_car/wheelie/rosbags')
WEIGHTS_FILE = ROOT / 'rls_integral_weights.npz'
VALIDATION_EXPERIMENTS = ['exp_7']
OUTPUT_DIR = ROOT / 'rls_validation'
HORIZON_DT = 0.04
HORIZON_STEPS = 20
MIN_INTERVAL_S = 0.002
MAX_INTERVAL_S = 0.05
MAX_ABS_V = 20.0
MAX_ABS_OMEGA = 40.0
MAX_ABS_PREDICTED_STATE = 1e5
RESIDUAL_MAX_LAG = 20
SHOW_PLOTS = True
SAVE_PLOTS = True

STATE_NAMES = ('x', 'v', 'theta', 'omega')
STATE_UNITS = ('m', 'm/s', 'deg', 'rad/s')

# ============================================================
# DATA AND INTEGRATION
# ============================================================
def load_experiment(name):
    path = ROOT / name / f'rls_synchronized_{name}.csv'
    df = pd.read_csv(path)
    required = ['time_s', 'x', 'v', 'theta', 'omega', 'u']
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f'{path}: missing columns {sorted(missing)}')
    df = df.dropna(subset=required).sort_values('time_s').drop_duplicates('time_s')
    t = df['time_s'].to_numpy(dtype=float)
    states = df[['x', 'v', 'theta', 'omega']].to_numpy(dtype=float)
    u = df['u'].to_numpy(dtype=float)
    if len(t) < 3:
        raise ValueError(f'{name}: fewer than three valid rows')
    return t, states, u


def valid_step(dt, s0, s1, u0):
    return (MIN_INTERVAL_S <= dt <= MAX_INTERVAL_S
            and np.all(np.isfinite(s0)) and np.all(np.isfinite(s1))
            and np.isfinite(u0)
            and max(abs(s0[1]), abs(s1[1])) <= MAX_ABS_V
            and max(abs(s0[3]), abs(s1[3])) <= MAX_ABS_OMEGA)


def simulate_to(t, states, u, start_idx, end_time, weights):
    """Integrate from an observed initial state with measured ZOH commands.

    Never use subsequent measured states to correct the rollout. Stops at gaps.
    """
    s = states[start_idx].copy()
    current = float(t[start_idx])
    j = start_idx
    while current < end_time - 1e-10:
        if j >= len(t) - 1:
            return None
        dt_native = float(t[j+1] - t[j])
        if not valid_step(dt_native, states[j], states[j+1], u[j]):
            return None
        stop = min(float(t[j+1]), end_time)
        step = stop - current
        if step <= 0:
            return None
        s = rk4_step(s, float(u[j]), step, weights)
        if not np.all(np.isfinite(s)) or np.max(np.abs(s)) > MAX_ABS_PREDICTED_STATE:
            return None
        current = stop
        if current >= t[j+1] - 1e-10:
            j += 1
    return s


def observed_at(t, states, target_time):
    """Interpolate observed state at an exact evaluation horizon."""
    j = int(np.searchsorted(t, target_time, side='left'))
    if j == len(t):
        return None
    if abs(t[j] - target_time) < 1e-9:
        return states[j].copy()
    if j == 0:
        return None
    dt = t[j] - t[j-1]
    if not MIN_INTERVAL_S <= dt <= MAX_INTERVAL_S:
        return None
    fraction = (target_time - t[j-1]) / dt
    return states[j-1] + fraction * (states[j] - states[j-1])


def autocorrelation(values, max_lag):
    values = np.asarray(values, dtype=float)
    values = values - np.mean(values)
    scale = np.dot(values, values)
    result = np.full(max_lag + 1, np.nan)
    if scale < 1e-20:
        return result
    for lag in range(max_lag + 1):
        result[lag] = np.dot(values[:len(values)-lag], values[lag:]) / scale
    return result


def input_residual_correlation(inputs, residuals, max_lag):
    """Corr(e[k], u[k-lag]); descriptive only for closed-loop data."""
    inputs = np.asarray(inputs, dtype=float)
    residuals = np.asarray(residuals, dtype=float)
    result = np.full(max_lag + 1, np.nan)
    for lag in range(max_lag + 1):
        a = inputs[:len(inputs)-lag]
        b = residuals[lag:]
        if len(a) < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
            continue
        result[lag] = np.corrcoef(a, b)[0, 1]
    return result


# ============================================================
# VALIDATION
# ============================================================
def main():
    if not VALIDATION_EXPERIMENTS:
        raise ValueError('Specify at least one held-out validation experiment')
    with np.load(WEIGHTS_FILE) as saved:
        weights = np.asarray(saved['a'], dtype=float)
    if weights.shape != (N,) or not np.all(np.isfinite(weights)):
        raise ValueError(f'Expected {N} finite RLS weights, got {weights.shape}')

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    horizons = HORIZON_DT * np.arange(1, HORIZON_STEPS + 1)
    all_errors = [[] for _ in horizons]
    report = []

    for name in VALIDATION_EXPERIMENTS:
        t, states, u = load_experiment(name)
        dt = np.diff(t)
        valid = np.array([valid_step(dt[k], states[k], states[k+1], u[k]) for k in range(len(dt))])
        if not np.any(valid):
            print(f'{name}: no valid intervals')
            continue

        # One-step innovations from measured initial conditions.
        residuals = np.full((len(dt), 4), np.nan)
        for k in range(len(dt)):
            if valid[k]:
                predicted = rk4_step(states[k], float(u[k]), float(dt[k]), weights)
                if np.all(np.isfinite(predicted)):
                    residuals[k] = predicted - states[k+1]

        # Exact-time multi-step evaluation. Rollouts use the recorded PWM
        # sequence, without corrections from intermediate measured states.
        errors = [[] for _ in horizons]
        for k in range(len(t) - 1):
            for h_idx, horizon in enumerate(horizons):
                target_time = t[k] + horizon
                if target_time > t[-1]:
                    break
                measured = observed_at(t, states, target_time)
                if measured is None:
                    continue
                predicted = simulate_to(t, states, u, k, target_time, weights)
                if predicted is None:
                    break
                errors[h_idx].append(predicted - measured)
                all_errors[h_idx].append(predicted - measured)

        rmse = np.full((len(horizons), 4), np.nan)
        counts = np.zeros(len(horizons), dtype=int)
        for h_idx, err in enumerate(errors):
            counts[h_idx] = len(err)
            if err:
                rmse[h_idx] = np.sqrt(np.mean(np.square(err), axis=0))
        rmse[:, 2] = np.degrees(rmse[:, 2])

        # Full-experiment simulation from the initial observed state.
        # Restart after invalid gaps; mark the segments in the plot.
        simulation = np.full_like(states, np.nan)
        simulation[0] = states[0]
        for k in range(len(dt)):
            if not valid[k]:
                simulation[k+1] = states[k+1]
                continue
            simulation[k+1] = rk4_step(simulation[k], float(u[k]), float(dt[k]), weights)
            if not np.all(np.isfinite(simulation[k+1])) or np.max(np.abs(simulation[k+1])) > MAX_ABS_PREDICTED_STATE:
                simulation[k+1:] = np.nan
                break

        print(f'\n{name}: {len(t)} samples; {np.sum(valid)} valid one-step intervals')
        print('Horizon    N      x RMSE (m)   v RMSE (m/s)  pitch RMSE (deg)  omega RMSE (rad/s)')
        for target_h in (0.04, 0.20, 0.40, 0.80):
            idx = int(np.argmin(np.abs(horizons - target_h)))
            print(f'{horizons[idx]:6.2f}s  {counts[idx]:4d}     {rmse[idx,0]:10.4f}     {rmse[idx,1]:10.4f}        {rmse[idx,2]:10.3f}          {rmse[idx,3]:10.4f}')
        for h_idx, horizon in enumerate(horizons):
            for state_idx, state_name in enumerate(STATE_NAMES):
                report.append({'experiment': name, 'horizon_s': horizon, 'state': state_name,
                               'rmse': rmse[h_idx, state_idx], 'unit': STATE_UNITS[state_idx],
                               'n_windows': counts[h_idx]})

        fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
        for idx, ax in enumerate(axes.flat):
            ax.plot(horizons, rmse[:, idx], marker='.', label=name)
            ax.set_ylabel(f'{STATE_NAMES[idx]} RMSE ({STATE_UNITS[idx]})')
            ax.set_xlabel('Prediction horizon (s)')
            ax.grid(True, alpha=0.3)
        fig.suptitle(f'{name}: held-out multi-step prediction error (fixed RLS weights)')
        fig.tight_layout()
        if SAVE_PLOTS:
            fig.savefig(OUTPUT_DIR / f'{name}_horizon_rmse.png', dpi=200)

        fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
        for idx, ax in enumerate(axes.flat):
            actual = states[:, idx].copy()
            predicted = simulation[:, idx].copy()
            if idx == 2:
                actual = np.degrees(actual)
                predicted = np.degrees(predicted)
            ax.plot(t, actual, label='Measured', linewidth=1.7)
            ax.plot(t, predicted, label='Free-run simulation', linewidth=1.3)
            ax.set_ylabel(f'{STATE_NAMES[idx]} ({STATE_UNITS[idx]})')
            ax.grid(True, alpha=0.3)
            ax.legend()
        axes[1, 0].set_xlabel('Time (s)')
        axes[1, 1].set_xlabel('Time (s)')
        fig.suptitle(f'{name}: full-sequence simulation (restarted at invalid gaps)')
        fig.tight_layout()
        if SAVE_PLOTS:
            fig.savefig(OUTPUT_DIR / f'{name}_free_run.png', dpi=200)

        # Residual diagnostics on contiguous valid intervals only.
        # Autocorrelation is descriptive; naive confidence bounds are not
        # formal hypothesis tests for correlated, closed-loop KF data.
        indices = np.flatnonzero(valid & np.all(np.isfinite(residuals), axis=1))
        if len(indices) > RESIDUAL_MAX_LAG + 5:
            fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
            lags = np.arange(RESIDUAL_MAX_LAG + 1)
            for col, state_idx in enumerate((1, 3)):
                e = residuals[indices, state_idx]
                commands = u[indices]
                axes[0, col].stem(lags, autocorrelation(e, RESIDUAL_MAX_LAG), basefmt=' ')
                axes[0, col].set_title(f'{STATE_NAMES[state_idx]} innovation autocorrelation')
                axes[1, col].stem(lags, input_residual_correlation(commands, e, RESIDUAL_MAX_LAG), basefmt=' ')
                axes[1, col].set_title(f'{STATE_NAMES[state_idx]} innovation vs past PWM')
                for ax in (axes[0, col], axes[1, col]):
                    ax.axhline(0, color='black', linewidth=0.7)
                    ax.set_ylim(-1.05, 1.05)
                    ax.grid(True, alpha=0.3)
                    ax.set_xlabel('Lag (samples)')
            fig.suptitle(f'{name}: residual diagnostics (descriptive, closed-loop data)')
            fig.tight_layout()
            if SAVE_PLOTS:
                fig.savefig(OUTPUT_DIR / f'{name}_residuals.png', dpi=200)

    # Pool squared errors across experiments, not experiment-level RMSEs.
    pooled = []
    for h_idx, horizon in enumerate(horizons):
        if not all_errors[h_idx]:
            continue
        e = np.asarray(all_errors[h_idx])
        values = np.sqrt(np.mean(e**2, axis=0))
        values[2] = np.degrees(values[2])
        for state_idx, state_name in enumerate(STATE_NAMES):
            pooled.append({'experiment': 'ALL', 'horizon_s': horizon, 'state': state_name,
                           'rmse': values[state_idx], 'unit': STATE_UNITS[state_idx],
                           'n_windows': len(e)})
    report.extend(pooled)
    pd.DataFrame(report).to_csv(OUTPUT_DIR / 'horizon_rmse.csv', index=False)
    print(f'\nSaved results to {OUTPUT_DIR}')
    if SHOW_PLOTS:
        plt.show()
    else:
        plt.close('all')


if __name__ == '__main__':
    main()
