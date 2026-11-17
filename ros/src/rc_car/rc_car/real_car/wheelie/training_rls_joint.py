#!/usr/bin/env python3
"""Joint integral-RLS identification from pitch-rate AND pitch increments.

Keeps the original 80-ms RLS model untouched unless an independent comparison
supports the candidate. Uses the existing 10 features and rk4_step in rls.py.
This is a wheelie-region identification method, not a complete contact model.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from rls import N, N_V, N_W, FEATURES_V, FEATURES_W, features_numpy, rls_update, rk4_step

# ============================================================
# SETTINGS
# ============================================================
ROOT = Path('/ros_ws/src/rc_car/rc_car/real_car/wheelie/rosbags')
TRAIN_EXPERIMENTS = ['exp_2', 'exp_3', 'exp_4', 'exp_5', 'exp_6']
VALIDATION_EXPERIMENTS = ['exp_7']
BASELINE_WEIGHTS = ROOT / 'rls_delay_scan' / 'rls_integral_delay_candidate.npz'
CANDIDATE_WEIGHTS = ROOT / 'rls_integral_joint_candidate.npz'
OMEGA_WINDOW_STEPS = 4            # ~80 ms; baseline identification interval
PITCH_WINDOW_STEPS = 8            # ~160 ms; additional position constraint
PRIOR_VARIANCE = 100.0
NOISE_STD_DOMEGA = 0.05            # rad/s over an 80-ms window
NOISE_STD_DTHETA = np.deg2rad(0.8) # rad over a 160-ms window
MIN_INTERVAL_S = 0.002
MAX_INTERVAL_S = 0.05
WHEELIE_PITCH_MAX = np.deg2rad(-20.0)
MAX_ABS_V = 20.0
MAX_ABS_OMEGA = 40.0
MAX_ROLLOUT_S = 0.80
MIN_ROLLOUT_FRACTION = 0.95
MAX_PRED_ABS = 1e5

# ============================================================
# DATA AND INTEGRAL FEATURES
# ============================================================
def load_experiment(name):
    path = ROOT / name / f'rls_synchronized_{name}.csv'
    df = pd.read_csv(path)
    cols = ['time_s', 'x', 'v', 'theta', 'omega', 'u']
    missing = set(cols) - set(df.columns)
    if missing:
        raise ValueError(f'{path}: missing columns {missing}')
    df = df.dropna(subset=cols).sort_values('time_s').drop_duplicates('time_s')
    return df['time_s'].to_numpy(dtype=float), df[['x', 'v', 'theta', 'omega']].to_numpy(dtype=float), df['u'].to_numpy(dtype=float)


def interval_ok(t, states, u, j):
    dt = t[j+1] - t[j]
    return (MIN_INTERVAL_S <= dt <= MAX_INTERVAL_S
            and np.all(np.isfinite(states[j:j+2])) and np.isfinite(u[j])
            and states[j, 2] < WHEELIE_PITCH_MAX and states[j+1, 2] < WHEELIE_PITCH_MAX
            and np.max(np.abs(states[j:j+2, 1])) <= MAX_ABS_V
            and np.max(np.abs(states[j:j+2, 3])) <= MAX_ABS_OMEGA)


def integral_features(t, states, u, k, end):
    """Return ∫φ_w dt, ∫(t_end-t)φ_w dt over a contiguous held-PWM window.

    Simpson integration is applied within each measured sampling interval.
    The measured state is linearly interpolated to the midpoint (approximation).
    """
    Phi = np.zeros(N_W, dtype=float)
    Psi = np.zeros(N_W, dtype=float)
    for j in range(k, end):
        if not interval_ok(t, states, u, j):
            return None, None
        dt = t[j+1] - t[j]
        s_mid = 0.5 * (states[j] + states[j+1])
        _, f0 = features_numpy(states[j], u[j])
        _, fm = features_numpy(s_mid, u[j])
        _, f1 = features_numpy(states[j+1], u[j])
        Phi += dt * (f0 + 4*fm + f1) / 6.0
        t_left = t[end] - t[j]
        t_middle = t[end] - 0.5*(t[j] + t[j+1])
        t_right = t[end] - t[j+1]
        Psi += dt * (t_left*f0 + 4*t_middle*fm + t_right*f1) / 6.0
    return Phi, Psi


def train_angular():
    weights_w = np.zeros(N_W, dtype=float)
    covariance_w = np.eye(N_W) * PRIOR_VARIANCE
    count_omega = 0
    count_pitch = 0
    theta_consistency = []
    regressor_rows = []

    for name in TRAIN_EXPERIMENTS:
        t, states, u = load_experiment(name)
        # Standard 80-ms angular-rate increment updates.
        for k in range(0, len(t)-OMEGA_WINDOW_STEPS, OMEGA_WINDOW_STEPS):
            end = k + OMEGA_WINDOW_STEPS
            Phi, _ = integral_features(t, states, u, k, end)
            if Phi is None:
                continue
            domega = states[end, 3] - states[k, 3]
            weights_w, covariance_w, _ = rls_update(Phi, domega, weights_w, covariance_w,
                                                     NOISE_STD_DOMEGA, 1.0)
            regressor_rows.append(Phi)
            count_omega += 1

        # Additional pitch-increment constraints across longer windows.
        # theta_end-theta_start-omega_start*T = (∫(t_end-t)φ_w dt)^T weights_w
        for k in range(0, len(t)-PITCH_WINDOW_STEPS, PITCH_WINDOW_STEPS):
            end = k + PITCH_WINDOW_STEPS
            _, Psi = integral_features(t, states, u, k, end)
            if Psi is None:
                continue
            T = t[end] - t[k]
            dtheta = states[end, 2] - states[k, 2] - states[k, 3]*T
            gyro_theta = np.sum(0.5*np.diff(t[k:end+1]) *
                                (states[k:end, 3] + states[k+1:end+1, 3]))
            discrepancy = (states[end, 2] - states[k, 2]) - gyro_theta
            # Reduce the influence of intervals where pitch and gyro disagree.
            sigma = np.hypot(NOISE_STD_DTHETA, abs(discrepancy))
            weights_w, covariance_w, _ = rls_update(Psi, dtheta, weights_w, covariance_w,
                                                     sigma, 1.0)
            theta_consistency.append(np.degrees(discrepancy))
            count_pitch += 1

        print(f'{name}: processed')

    if not count_omega or not count_pitch:
        raise RuntimeError('Insufficient continuous wheelie data for the joint regression')
    mat = np.asarray(regressor_rows)
    scaled = mat / np.maximum(np.linalg.norm(mat, axis=0), 1e-12)
    rank = np.linalg.matrix_rank(scaled)
    cond = np.linalg.cond(scaled)
    print(f'RLS observations: {count_omega} rate increments + {count_pitch} pitch increments')
    print(f'Angular matrix: rank {rank}/{N_W}, normalized condition {cond:.2f}')
    print(f'Training pitch/gyro inconsistency: {np.sqrt(np.mean(np.square(theta_consistency))):.3f} deg (160-ms windows)')
    return weights_w, covariance_w


# ============================================================
# SAME HELD-OUT INTERVALS AND ROLLOUTS FOR BOTH MODELS
# ============================================================
def validation_cases(names):
    cases = []
    for name in names:
        t, states, u = load_experiment(name)
        intervals = []
        rollouts = []
        for k in range(len(t)-1):
            if not interval_ok(t, states, u, k):
                continue
            intervals.append(k)
            j = k
            while j < len(t)-1 and t[j+1]-t[k] <= MAX_ROLLOUT_S + 1e-10:
                if not interval_ok(t, states, u, j):
                    break
                j += 1
            if t[j]-t[k] >= MAX_ROLLOUT_S*MIN_ROLLOUT_FRACTION:
                rollouts.append((k, j))
        cases.append((name, t, states, u, intervals, rollouts))
        print(f'{name}: {len(intervals)} one-step intervals, {len(rollouts)} matched rollouts')
    return cases


def evaluate(weights, cases):
    one_step_omega = []
    terminal_theta = []
    terminal_omega = []
    failed = 0
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        for _, t, states, u, intervals, rollouts in cases:
            for k in intervals:
                pred = rk4_step(states[k], u[k], t[k+1]-t[k], weights)
                if np.all(np.isfinite(pred)) and np.max(np.abs(pred)) < MAX_PRED_ABS:
                    one_step_omega.append(pred[3] - states[k+1, 3])
                else:
                    failed += 1
            for k, end in rollouts:
                s = states[k].copy()
                for j in range(k, end):
                    s = rk4_step(s, u[j], t[j+1]-t[j], weights)
                    if not np.all(np.isfinite(s)) or np.max(np.abs(s)) > MAX_PRED_ABS:
                        failed += 1
                        break
                else:
                    terminal_theta.append(s[2] - states[end, 2])
                    terminal_omega.append(s[3] - states[end, 3])
    if failed or not terminal_theta or not one_step_omega:
        return (np.inf, np.inf, np.inf, failed)
    return (float(np.sqrt(np.mean(np.square(one_step_omega)))),
            float(np.degrees(np.sqrt(np.mean(np.square(terminal_theta))))),
            float(np.sqrt(np.mean(np.square(terminal_omega)))), failed)


# ============================================================
# TRAIN, COMPARE, AND SAVE ONLY IF ACTUALLY BETTER
# ============================================================
if set(TRAIN_EXPERIMENTS) & set(VALIDATION_EXPERIMENTS):
    raise ValueError('Training and validation experiments must be separate')
if OMEGA_WINDOW_STEPS < 1 or PITCH_WINDOW_STEPS < 1:
    raise ValueError('Invalid training window settings')

expected_v = ('u', 'v', '|v|v', 'uv')
expected_w = ('u', 'cos(theta)', 'omega', '|omega|omega', 'v', 'u omega')
if tuple(FEATURES_V) != expected_v or tuple(FEATURES_W) != expected_w:
    raise ValueError('Update FEATURES_W and angular feature order in rls.py to match the latest model')

with np.load(BASELINE_WEIGHTS) as data:
    baseline = np.asarray(data['a'], dtype=float).copy()
    if baseline.shape != (N,):
        raise ValueError('Baseline model has incorrect number of weights')
    if 'features_w' in data and tuple(data['features_w'].tolist()) != tuple(FEATURES_W):
        raise ValueError('Baseline weight feature order disagrees with rls.py')
    P_baseline = np.asarray(data['P'], dtype=float) if 'P' in data else np.eye(N)
    extra_delay = float(data['effective_input_delay_s']) if 'effective_input_delay_s' in data else 0.0
    if abs(extra_delay) > 1e-12:
        raise ValueError('Expected the baseline with zero additional PWM alignment delay')

candidate = baseline.copy()
candidate[N_V:], P_angular = train_angular()
P_candidate = P_baseline.copy()
P_candidate[N_V:, N_V:] = P_angular

cases = validation_cases(VALIDATION_EXPERIMENTS)
original_metrics = evaluate(baseline, cases)
candidate_metrics = evaluate(candidate, cases)
print('\n                 one-step omega    terminal pitch    terminal omega    failed')
print(f'Original RLS:   {original_metrics[0]:10.4f}        {original_metrics[1]:8.3f} deg    {original_metrics[2]:8.4f}       {original_metrics[3]}')
print(f'Joint RLS:      {candidate_metrics[0]:10.4f}        {candidate_metrics[1]:8.3f} deg    {candidate_metrics[2]:8.4f}       {candidate_metrics[3]}')

improved = (np.isfinite(candidate_metrics[1]) and candidate_metrics[1] < original_metrics[1]
            and candidate_metrics[2] <= 1.10*original_metrics[2]
            and candidate_metrics[0] <= 1.10*original_metrics[0])
if improved:
    CANDIDATE_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CANDIDATE_WEIGHTS, a=candidate, P=P_candidate, features_v=np.array(FEATURES_V),
             features_w=np.array(FEATURES_W), method='joint_integral_pitch_and_gyro',
             train_window_steps=OMEGA_WINDOW_STEPS, pitch_window_steps=PITCH_WINDOW_STEPS,
             validation_experiments=np.array(VALIDATION_EXPERIMENTS))
    print(f'Candidate improves the fixed held-out metrics. Saved: {CANDIDATE_WEIGHTS}')
else:
    print('Joint model did not improve held-out accuracy. Keep the original 80-ms model.')
print('Do not deploy either wheelie-only model for ground-contact transitions.')
