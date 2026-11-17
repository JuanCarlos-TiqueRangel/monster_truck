#!/usr/bin/env python3
"""Find an effective PWM-to-state delay for fixed-form, offline integral RLS.

For every candidate delay, retrain an 80-ms integral-RLS model, then evaluate
on the SAME held-out wheelie one-step intervals and 0.76-0.80 s rollouts.
PWM is reconstructed as a zero-order-held time series; delayed PWM transitions
inside a sample interval are handled explicitly. No derivatives are computed.

This is a model-selection diagnostic, not proof of physical actuator dead time.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from rls import N, N_V, N_W, FEATURES_V, FEATURES_W, features_numpy, rls_update, rk4_step

# ============================================================
# SETTINGS
# ============================================================
ROOT = Path('/ros_ws/src/rc_car/rc_car/real_car/wheelie/rosbags')
TRAIN_EXPERIMENTS = ['exp_2', 'exp_3', 'exp_4', 'exp_5', 'exp_6']
VALIDATION_EXPERIMENTS = ['exp_7']
TRAIN_WINDOW_STEPS = 4                 # Approximately 80 ms at 50 Hz
DELAY_VALUES_S = np.round(np.arange(0.0, 0.121, 0.01), 3)
FORGETTING_FACTOR = 1.0
PRIOR_VARIANCE = 100.0
NOISE_STD_V = 0.03
NOISE_STD_W = 0.05
MIN_INTERVAL_S = 0.002
MAX_INTERVAL_S = 0.05
MAX_ABS_V = 20.0
MAX_ABS_OMEGA = 40.0
WHEELIE_PITCH_MAX = np.deg2rad(-20.0)
MAX_ROLLOUT_S = 0.80
MIN_ROLLOUT_FRACTION = 0.95
MAX_PRED_ABS = 1e5
OUTPUT_DIR = ROOT / 'rls_delay_scan'
SHOW_PLOTS = True

# ============================================================
# CHECK FEATURE DEFINITIONS
# ============================================================
EXPECTED_V = ('u', 'v', '|v|v', 'uv')
EXPECTED_W = ('u', 'cos(theta)', 'omega', '|omega|omega', 'v', 'u omega')
if tuple(FEATURES_V) != EXPECTED_V or tuple(FEATURES_W) != EXPECTED_W:
    raise ValueError('rls.py FEATURE names/order do not match the latest 10-parameter model.')
if set(TRAIN_EXPERIMENTS) & set(VALIDATION_EXPERIMENTS):
    raise ValueError('Training and validation experiments must be separate.')
if TRAIN_WINDOW_STEPS < 1 or len(DELAY_VALUES_S) < 2:
    raise ValueError('Invalid window length or delay grid.')

# ============================================================
# DATA AND VALIDATION WINDOWS
# ============================================================
def load_experiment(name):
    path = ROOT / name / f'rls_synchronized_{name}.csv'
    df = pd.read_csv(path)
    columns = ['time_s', 'x', 'v', 'theta', 'omega', 'u']
    missing = set(columns) - set(df.columns)
    if missing:
        raise ValueError(f'{path}: missing columns {missing}')
    df = df.dropna(subset=columns).sort_values('time_s').drop_duplicates('time_s')
    t = df['time_s'].to_numpy(dtype=float)
    states = df[['x', 'v', 'theta', 'omega']].to_numpy(dtype=float)
    u = df['u'].to_numpy(dtype=float)
    if len(t) < 2:
        raise ValueError(f'{path}: too few samples')
    return t, states, u


def valid_interval(dt, s0, s1, u0):
    return (MIN_INTERVAL_S <= dt <= MAX_INTERVAL_S
            and np.all(np.isfinite(s0)) and np.all(np.isfinite(s1))
            and np.isfinite(u0)
            and max(abs(s0[1]), abs(s1[1])) <= MAX_ABS_V
            and max(abs(s0[3]), abs(s1[3])) <= MAX_ABS_OMEGA
            and s0[2] < WHEELIE_PITCH_MAX and s1[2] < WHEELIE_PITCH_MAX)


def validation_indices(t, states, u):
    # Common interval/rollout population for all candidate delays.
    eligible = np.zeros(len(t) - 1, dtype=bool)
    for k in range(len(eligible)):
        eligible[k] = (t[k] - t[0] >= max(DELAY_VALUES_S) - 1e-10
                       and valid_interval(t[k+1] - t[k], states[k], states[k+1], u[k]))

    rollouts = []
    for k in range(len(eligible)):
        if not eligible[k]:
            continue
        j = k
        while j < len(eligible) and eligible[j] and t[j+1] - t[k] <= MAX_ROLLOUT_S + 1e-10:
            j += 1
        if t[j] - t[k] >= MIN_ROLLOUT_FRACTION * MAX_ROLLOUT_S:
            rollouts.append((k, j))
    return np.flatnonzero(eligible), rollouts


# ============================================================
# DELAYED ZERO-ORDER-HELD INPUT (INCLUDING MID-SAMPLE SWITCHES)
# ============================================================
def delayed_segments(t, u, a, b, delay):
    # A logged command u[i] takes effect at timestamp t[i] + delay.
    switches = t + delay
    internal = switches[(switches > a + 1e-10) & (switches < b - 1e-10)]
    edges = np.concatenate(([a], internal, [b]))
    for left, right in zip(edges[:-1], edges[1:]):
        midpoint = 0.5 * (left + right)
        index = np.searchsorted(switches, midpoint, side='right') - 1
        if index < 0:
            raise ValueError('Insufficient recorded PWM history for requested delay')
        yield left, right, float(u[index])


def integrated_features(t, states, u, j, delay):
    # State varies linearly within one measured interval; input remains ZOH.
    start, finish = t[j], t[j+1]
    dt = finish - start
    Phi_v = np.zeros(N_V)
    Phi_w = np.zeros(N_W)
    for left, right, command in delayed_segments(t, u, start, finish, delay):
        s_left = states[j] + (left - start) / dt * (states[j+1] - states[j])
        s_right = states[j] + (right - start) / dt * (states[j+1] - states[j])
        p_v0, p_w0 = features_numpy(s_left, command)
        p_v1, p_w1 = features_numpy(s_right, command)
        Phi_v += 0.5 * (right - left) * (p_v0 + p_v1)
        Phi_w += 0.5 * (right - left) * (p_w0 + p_w1)
    return Phi_v, Phi_w


def delayed_rk4(state, t, u, j, delay, weights):
    # Split RK4 steps at all delayed PWM switching times.
    predicted = state.copy()
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        for left, right, command in delayed_segments(t, u, t[j], t[j+1], delay):
            predicted = rk4_step(predicted, command, right - left, weights)
            if not np.all(np.isfinite(predicted)) or np.max(np.abs(predicted)) > MAX_PRED_ABS:
                return None
    return predicted


# ============================================================
# FIT A FRESH MODEL FOR EACH DELAY
# ============================================================
def fit_model(experiments, delay):
    weights = np.zeros(N)
    P_v = np.eye(N_V) * PRIOR_VARIANCE
    P_w = np.eye(N_W) * PRIOR_VARIANCE
    counts = {}
    angular_regressors = []

    for name, (t, states, u) in experiments.items():
        count = 0
        for k in range(0, len(t) - TRAIN_WINDOW_STEPS, TRAIN_WINDOW_STEPS):
            end = k + TRAIN_WINDOW_STEPS
            if t[k] - t[0] < max(DELAY_VALUES_S) - 1e-10:
                continue

            valid = True
            for j in range(k, end):
                if not valid_interval(t[j+1] - t[j], states[j], states[j+1], u[j]):
                    valid = False
                    break
            if not valid:
                continue

            Phi_v = np.zeros(N_V)
            Phi_w = np.zeros(N_W)
            for j in range(k, end):
                part_v, part_w = integrated_features(t, states, u, j, delay)
                Phi_v += part_v
                Phi_w += part_w

            dv = states[end, 1] - states[k, 1]
            dw = states[end, 3] - states[k, 3]
            weights[:N_V], P_v, _ = rls_update(Phi_v, dv, weights[:N_V], P_v, NOISE_STD_V, FORGETTING_FACTOR)
            weights[N_V:], P_w, _ = rls_update(Phi_w, dw, weights[N_V:], P_w, NOISE_STD_W, FORGETTING_FACTOR)
            angular_regressors.append(Phi_w)
            count += 1
        counts[name] = count

    if not angular_regressors:
        raise RuntimeError('No valid training windows.')
    A = np.asarray(angular_regressors)
    A_normalized = A / np.maximum(np.linalg.norm(A, axis=0), 1e-12)
    condition = float(np.linalg.cond(A_normalized))
    rank = int(np.linalg.matrix_rank(A_normalized))
    P = np.zeros((N, N))
    P[:N_V, :N_V] = P_v
    P[N_V:, N_V:] = P_w
    return weights, P, counts, rank, condition


# ============================================================
# EVALUATE ON EXACTLY THE SAME MEASURED INTERVALS/ROLLOUTS
# ============================================================
def evaluate_model(experiments, eligible, delay, weights):
    one_step_errors = []
    rollout_errors = []
    failed = 0

    for name, (t, states, u) in experiments.items():
        indices, rollouts = eligible[name]
        for k in indices:
            prediction = delayed_rk4(states[k], t, u, k, delay, weights)
            if prediction is None:
                return np.inf, np.inf, 0, 0, 1
            one_step_errors.append(prediction - states[k+1])

        for k, end in rollouts:
            state = states[k].copy()
            for j in range(k, end):
                state = delayed_rk4(state, t, u, j, delay, weights)
                if state is None:
                    failed += 1
                    break
            if state is not None:
                rollout_errors.append(state - states[end])

    if not one_step_errors or not rollout_errors or failed:
        return np.inf, np.inf, len(one_step_errors), len(rollout_errors), failed
    one_step = np.asarray(one_step_errors)
    rollout = np.asarray(rollout_errors)
    omega_rmse = float(np.sqrt(np.mean(one_step[:, 3] ** 2)))
    pitch_rmse_deg = float(np.degrees(np.sqrt(np.mean(rollout[:, 2] ** 2))))
    return omega_rmse, pitch_rmse_deg, len(one_step_errors), len(rollout_errors), failed


# ============================================================
# RUN
# ============================================================
train_data = {name: load_experiment(name) for name in TRAIN_EXPERIMENTS}
validation_data = {name: load_experiment(name) for name in VALIDATION_EXPERIMENTS}
eligible = {name: validation_indices(*data) for name, data in validation_data.items()}

for name, (indices, rollouts) in eligible.items():
    print(f'{name}: {len(indices)} identical one-step intervals, {len(rollouts)} identical 0.76-0.80s rollouts')
    if not indices.size or not rollouts:
        raise RuntimeError(f'{name}: insufficient wheelie data after reserving delay history')

# Detect a possible stale order mismatch between NumPy and PyTorch dynamics.
import torch
from rls import rls_dynamics_numpy, rls_dynamics_torch
sample = next(iter(validation_data.values()))[1][0]
probe_w = np.arange(1, N+1, dtype=float) / 10
probe_u = 0.17
numpy_pred = rls_dynamics_numpy(sample, probe_u, probe_w)
torch_pred = rls_dynamics_torch(torch.tensor(sample, dtype=torch.float64), torch.tensor(probe_u, dtype=torch.float64), torch.tensor(probe_w, dtype=torch.float64))
np.testing.assert_allclose(numpy_pred, torch_pred.detach().numpy(), rtol=1e-10, atol=1e-10,
                           err_msg='NumPy and PyTorch RLS dynamics DISAGREE')

rows = []
models = {}
for delay in DELAY_VALUES_S:
    weights, P, counts, rank, condition = fit_model(train_data, float(delay))
    omega_rmse, pitch_rmse, n_one, n_roll, failed = evaluate_model(validation_data, eligible, float(delay), weights)
    rows.append({'delay_ms': int(round(1000*delay)), 'omega_rmse_rad_s': omega_rmse,
                 'pitch_0p8s_rmse_deg': pitch_rmse, 'train_windows': sum(counts.values()),
                 'one_step_intervals': n_one, 'rollouts': n_roll, 'failed_rollouts': failed,
                 'angular_rank': rank, 'angular_condition': condition})
    models[int(round(1000*delay))] = (weights, P)
    print(f'delay {1000*delay:5.0f} ms | omega {omega_rmse:7.4f} rad/s | '
          f'pitch {pitch_rmse:8.3f} deg | windows {sum(counts.values())} | '
          f'rank {rank}/{N_W} | cond {condition:.1f}')

results = pd.DataFrame(rows)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
results.to_csv(OUTPUT_DIR / 'delay_scan_results.csv', index=False)

finite = results[np.isfinite(results['pitch_0p8s_rmse_deg'])]
if finite.empty:
    raise RuntimeError('Every delay produced failed/divergent rollouts. Check the model and data.')
best_index = finite['pitch_0p8s_rmse_deg'].idxmin()
best = results.loc[best_index]
best_delay_ms = int(best['delay_ms'])
best_weights, best_P = models[best_delay_ms]
np.savez(OUTPUT_DIR / 'rls_integral_delay_candidate.npz', a=best_weights, P=best_P,
         effective_input_delay_s=best_delay_ms/1000, train_window_steps=TRAIN_WINDOW_STEPS,
         features_v=np.array(FEATURES_V), features_w=np.array(FEATURES_W))

zero = results.loc[results['delay_ms'] == 0].iloc[0]
print(f'\nBest candidate: {best_delay_ms} ms; 0.76-0.80s pitch RMSE {best["pitch_0p8s_rmse_deg"]:.3f} deg')
print(f'Zero delay on MATCHED rollouts: {zero["pitch_0p8s_rmse_deg"]:.3f} deg')
if np.isfinite(zero['pitch_0p8s_rmse_deg']) and zero['pitch_0p8s_rmse_deg'] > 0:
    reduction = 100 * (1 - best['pitch_0p8s_rmse_deg']/zero['pitch_0p8s_rmse_deg'])
    print(f'Reduction relative to matched zero-delay model: {reduction:.1f}%')
print(f'Saved diagnostic CSV and candidate weights to: {OUTPUT_DIR}')
print('IMPORTANT: This is an effective data-alignment delay, not a verified physical motor lag.')

fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
axes[0].plot(results['delay_ms'], results['omega_rmse_rad_s'], '-o')
axes[0].set_ylabel('One-step pitch-rate RMSE (rad/s)')
axes[1].plot(results['delay_ms'], results['pitch_0p8s_rmse_deg'], '-o')
axes[1].set_ylabel('0.76-0.80s pitch RMSE (deg)')
axes[1].set_xlabel('Candidate effective PWM delay (ms)')
for ax in axes:
    ax.grid(True, alpha=0.3)
fig.suptitle('Effective PWM delay scan, 80ms integral RLS, fixed validation windows')
fig.tight_layout()
fig.savefig(OUTPUT_DIR / 'delay_scan.png', dpi=200)
if SHOW_PLOTS:
    plt.show()
else:
    plt.close(fig)
