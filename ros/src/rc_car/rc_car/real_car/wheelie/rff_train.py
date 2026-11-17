#!/usr/bin/env python3
"""Train and test nonlinear RFF residual dynamics on existing wheelie CSV data.

Model: fixed 80-ms integral RLS baseline + ridge-fit random Fourier features.
Train on exp_2..5, select RFF settings on exp_6, retrain on exp_2..6,
then compare once to the baseline on exp_7. No test-data normalization leakage.
Uses measured-PWM zero-order hold and actual timestamps throughout.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from rff_dynamics import rff_features_numpy, dynamics_numpy, rk4_step_numpy

# ============================================================
# SETTINGS - EDIT HERE
# ============================================================
ROOT = Path('/ros_ws/src/rc_car/rc_car/real_car/wheelie/rosbags')
TRAIN_EXPERIMENTS = ['exp_2', 'exp_3', 'exp_4', 'exp_5']
TUNING_EXPERIMENTS = ['exp_6']
TEST_EXPERIMENTS = ['exp_7']
MODEL_FILE = ROOT / 'rff_wheelie_candidate.npz'
RESULTS_FILE = ROOT / 'rff_wheelie_results.csv'
FIGURE_FILE = ROOT / 'rff_wheelie_comparison.png'

TRAIN_WINDOW_STEPS = 4           # approximately 80 ms; same as best RLS model
WHEELIE_MAX_DEG = -20.0
MIN_INTERVAL_S = 0.002
MAX_INTERVAL_S = 0.05
MAX_ABS_V = 20.0
MAX_ABS_OMEGA = 40.0
HORIZON_S = 0.80
MIN_HORIZON_FRACTION = 0.95
PRIOR_VARIANCE = 100.0
NOISE_STD_V = 0.03
NOISE_STD_W = 0.05
RANDOM_SEED = 13
FIT_V_RESIDUAL = False          # initially learn angular residual only
SHOW_PLOTS = True

RFF_ALPHA = 1.0  # 0.0 = RLS, 1.0 = full RFF

# (number of Fourier features, kernel lengthscale, ridge penalty)
# Selection uses exp_6 only; exp_7 is evaluated after selection.
CANDIDATES = [
    (32, 0.75, 0.01),
    (32, 1.50, 0.01),
    (64, 0.75, 0.01),
    (64, 1.50, 0.01),
    (64, 0.75, 0.10),
    (64, 1.50, 0.10),
    (128, 1.50, 0.01),
    (128, 1.50, 0.10),
]

# ============================================================
# DATA AND TRAINING WINDOWS
# ============================================================
def load_experiment(name):
    path = ROOT / name / f'rls_synchronized_{name}.csv'
    df = pd.read_csv(path)
    required = ['time_s', 'x', 'v', 'theta', 'omega', 'u']
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f'{path}: missing columns {missing}')
    df = df.dropna(subset=required).sort_values('time_s').drop_duplicates('time_s')
    t = df['time_s'].to_numpy(dtype=float)
    states = df[['x', 'v', 'theta', 'omega']].to_numpy(dtype=float)
    u = df['u'].to_numpy(dtype=float)
    return t, states, u


def valid_interval(t, states, u, j):
    dt = t[j+1] - t[j]
    s0, s1 = states[j], states[j+1]
    if not MIN_INTERVAL_S <= dt <= MAX_INTERVAL_S:
        return False
    if not (np.all(np.isfinite(s0)) and np.all(np.isfinite(s1)) and np.isfinite(u[j])):
        return False
    if max(abs(s0[1]), abs(s1[1])) > MAX_ABS_V:
        return False
    if max(abs(s0[3]), abs(s1[3])) > MAX_ABS_OMEGA:
        return False
    return s0[2] < np.deg2rad(WHEELIE_MAX_DEG) and s1[2] < np.deg2rad(WHEELIE_MAX_DEG)


def rls_features(state, u):
    _, v, theta, omega = state
    return (np.array([u, v, abs(v)*v, u*v]),
            np.array([u, np.cos(theta), omega, abs(omega)*omega, v, u*omega]))


def collect_windows(experiments):
    windows = []
    feature_states = []
    for name in experiments:
        t, states, u = load_experiment(name)
        count = 0
        for k in range(0, len(t) - TRAIN_WINDOW_STEPS, TRAIN_WINDOW_STEPS):
            end = k + TRAIN_WINDOW_STEPS
            if not all(valid_interval(t, states, u, j) for j in range(k, end)):
                continue
            windows.append((t[k:end+1].copy(), states[k:end+1].copy(), u[k:end].copy()))
            feature_states.extend(np.column_stack((states[k:end, 1:4], u[k:end])))
            count += 1
        print(f'{name}: {count} valid {TRAIN_WINDOW_STEPS}-step training windows')
    if not windows:
        raise RuntimeError('No valid training windows: check experiment CSVs and pitch threshold.')
    z = np.asarray(feature_states, dtype=float)
    return windows, z


def fit_baseline_rls(windows):
    weights = np.zeros(10, dtype=float)
    P_v = PRIOR_VARIANCE*np.eye(4)
    P_w = PRIOR_VARIANCE*np.eye(6)
    for t, s, u in windows:
        Phi_v = np.zeros(4)
        Phi_w = np.zeros(6)
        for j in range(len(u)):
            pv0, pw0 = rls_features(s[j], u[j])
            pv1, pw1 = rls_features(s[j+1], u[j])
            dt = t[j+1] - t[j]
            Phi_v += 0.5*dt*(pv0 + pv1)
            Phi_w += 0.5*dt*(pw0 + pw1)
        for phi, delta, sl, P, sigma in [
            (Phi_v, s[-1, 1]-s[0, 1], slice(0, 4), P_v, NOISE_STD_V),
            (Phi_w, s[-1, 3]-s[0, 3], slice(4, 10), P_w, NOISE_STD_W),
        ]:
            denom = float(phi @ P @ phi + sigma*sigma)
            gain = P @ phi / denom
            weights[sl] += gain * (delta - phi @ weights[sl])
            P -= np.outer(gain, phi) @ P
            P[:] = 0.5*(P + P.T)
    return weights


def fit_rff(windows, training_states, baseline, n_features, bandwidth, ridge):
    mean = training_states.mean(axis=0)
    scale = np.maximum(training_states.std(axis=0), [0.30, np.deg2rad(10.0), 0.75, 0.05])
    rng = np.random.default_rng(RANDOM_SEED)
    frequency = rng.standard_normal((4, n_features)) / bandwidth
    phase = rng.uniform(0, 2*np.pi, n_features)
    model = {'baseline': baseline, 'mean': mean, 'scale': scale,
             'frequency': frequency, 'phase': phase,
             'coef_v': np.zeros(n_features), 'coef_w': np.zeros(n_features)}

    A = []
    y_v = []
    y_w = []
    for t, states, u in windows:
        Phi_rff = np.zeros(n_features)
        nominal_v = 0.0
        nominal_w = 0.0
        for j in range(len(u)):
            dt = t[j+1] - t[j]
            f0 = rff_features_numpy(states[j], u[j], model)
            f1 = rff_features_numpy(states[j+1], u[j], model)
            Phi_rff += 0.5*dt*(f0 + f1)
            pv0, pw0 = rls_features(states[j], u[j])
            pv1, pw1 = rls_features(states[j+1], u[j])
            nominal_v += 0.5*dt*((pv0 + pv1) @ baseline[:4])
            nominal_w += 0.5*dt*((pw0 + pw1) @ baseline[4:])
        T = t[-1] - t[0]
        A.append(Phi_rff / T)
        y_v.append((states[-1, 1] - states[0, 1] - nominal_v) / T)
        y_w.append((states[-1, 3] - states[0, 3] - nominal_w) / T)

    A = np.asarray(A)
    y_v = np.asarray(y_v)
    y_w = np.asarray(y_w)
    lhs = A.T @ A / len(A) + ridge*np.eye(n_features)
    rhs_w = A.T @ y_w / len(A)
    model['coef_w'] = np.linalg.solve(lhs, rhs_w)
    if FIT_V_RESIDUAL:
        rhs_v = A.T @ y_v / len(A)
        model['coef_v'] = np.linalg.solve(lhs, rhs_v)
    return model


# ============================================================
# EVALUATION: EXACTLY THE SAME MEASURED WINDOWS FOR EVERY MODEL
# ============================================================
def build_validation(name):
    t, states, u = load_experiment(name)
    accepted = np.array([valid_interval(t, states, u, j) for j in range(len(t)-1)])
    starts_ends = []
    for k in range(len(t)-1):
        j = k
        while j < len(t)-1 and t[j+1]-t[k] <= HORIZON_S + 1e-10:
            if not accepted[j]:
                break
            j += 1
        if j > k and t[j]-t[k] >= MIN_HORIZON_FRACTION*HORIZON_S:
            starts_ends.append((k, j))
    return t, states, u, accepted, starts_ends


def evaluate(data, model):
    t, states, u, accepted, windows = data
    one_errors = []
    for k in np.flatnonzero(accepted):
        step = rk4_step_numpy(states[k], u[k], t[k+1]-t[k], model)
        if np.all(np.isfinite(step)):
            one_errors.append(step-states[k+1])
    if not one_errors:
        return {'one_omega': np.inf, 'pitch': np.inf, 'omega': np.inf, 'velocity': np.inf, 'failed': len(windows), 'windows': len(windows)}
    one_rmse = np.sqrt(np.mean(np.square(one_errors), axis=0))
    terminal_errors = []
    failed = 0
    for k, end in windows:
        state = states[k].copy()
        for j in range(k, end):
            with np.errstate(over='ignore', invalid='ignore'):
                state = rk4_step_numpy(state, u[j], t[j+1]-t[j], model)
            if not np.all(np.isfinite(state)) or abs(state[1]) > 100 or abs(state[2]) > 10 or abs(state[3]) > 100:
                failed += 1
                break
        else:
            terminal_errors.append(state-states[end])
    if failed or not terminal_errors:
        pitch = np.inf
        omega = np.inf
        velocity = np.inf
    else:
        rmse = np.sqrt(np.mean(np.square(terminal_errors), axis=0))
        pitch = np.degrees(rmse[2])
        omega = rmse[3]
        velocity = rmse[1]
    return {'one_omega': one_rmse[3], 'pitch': pitch, 'omega': omega, 'velocity': velocity,
            'failed': failed, 'windows': len(windows)}


def baseline_model(weights):
    return {'baseline': weights, 'mean': np.zeros(4), 'scale': np.ones(4),
            'frequency': np.zeros((4, 1)), 'phase': np.zeros(1),
            'coef_v': np.zeros(1), 'coef_w': np.zeros(1)}


def print_metrics(label, metrics):
    print(f"{label:>20} | one-step omega {metrics['one_omega']:.4f} rad/s | "
          f"terminal pitch {metrics['pitch']:.3f} deg | terminal omega {metrics['omega']:.4f} rad/s | "
          f"failed {metrics['failed']}/{metrics['windows']}")


# ============================================================
# MAIN
# ============================================================
if __name__ == '__main__':
    if set(TRAIN_EXPERIMENTS) & set(TUNING_EXPERIMENTS + TEST_EXPERIMENTS):
        raise ValueError('Training, tuning, and test experiments must be distinct.')
    if set(TUNING_EXPERIMENTS) & set(TEST_EXPERIMENTS):
        raise ValueError('Tuning and test experiments must be distinct.')

    tune_windows, tune_states = collect_windows(TRAIN_EXPERIMENTS)
    tune_base = fit_baseline_rls(tune_windows)
    tuning_data = [build_validation(name) for name in TUNING_EXPERIMENTS]
    print('Inner validation: ' + ', '.join(TUNING_EXPERIMENTS))
    base_metrics = [evaluate(data, baseline_model(tune_base)) for data in tuning_data]
    for name, metric in zip(TUNING_EXPERIMENTS, base_metrics):
        print_metrics(f'{name}: baseline', metric)

    configurations = []
    for n_features, bandwidth, ridge in CANDIDATES:
        candidate = fit_rff(tune_windows, tune_states, tune_base, n_features, bandwidth, ridge)
        scores = [evaluate(data, candidate) for data in tuning_data]
        score_pitch = np.mean([metric['pitch'] for metric in scores])
        score_omega = np.mean([metric['omega'] for metric in scores])
        baseline_omega = np.mean([metric['omega'] for metric in base_metrics])
        acceptable = np.isfinite(score_pitch) and score_omega <= 1.10*baseline_omega
        configurations.append((score_pitch if acceptable else np.inf, n_features, bandwidth, ridge))
        print(f'RFF {n_features:3d} features, lengthscale {bandwidth:4.2f}, ridge {ridge:4.2f} | '
              f'pitch {score_pitch:8.3f} deg | omega {score_omega:8.4f} rad/s | '
              f'{"eligible" if acceptable else "rejected"}')

    configurations.sort(key=lambda item: item[0])
    choice = configurations[0]
    if not np.isfinite(choice[0]):
        print('No RFF candidate met the inner-validation stability and angular-rate criteria.')
        print('Keeping RLS baseline; no RFF candidate model saved.')
    else:
        print(f'Selected RFF: {choice[1]} features, lengthscale {choice[2]:.2f}, ridge {choice[3]:.2f}')
        final_windows, final_states = collect_windows(TRAIN_EXPERIMENTS + TUNING_EXPERIMENTS)
        final_base = fit_baseline_rls(final_windows)
        final_rff = fit_rff(final_windows, final_states, final_base, *choice[1:])
        final_rff['coef_w'] *= RFF_ALPHA
        print('Model comparison on exp_7 (already used in earlier experiments; NOT untouched test):')

        records = []
        for name in TEST_EXPERIMENTS:
            data = build_validation(name)
            print(f'{name}: {np.count_nonzero(data[3])} one-step intervals, {len(data[4])} matched rollouts')
            for label, model in [('RLS', baseline_model(final_base)), ('RFF', final_rff)]:
                metrics = evaluate(data, model)
                print_metrics(f'{name}: {label}', metrics)
                records.append({'experiment': name, 'model': label, **metrics})
        pd.DataFrame(records).to_csv(RESULTS_FILE, index=False)

        # Model is saved as a candidate regardless of test performance to allow inspection.
        np.savez(MODEL_FILE, **final_rff, n_features=choice[1], bandwidth=choice[2], ridge=choice[3],
                 training_experiments=np.array(TRAIN_EXPERIMENTS + TUNING_EXPERIMENTS),
                 tuning_experiments=np.array(TUNING_EXPERIMENTS), test_experiments=np.array(TEST_EXPERIMENTS))
        print(f'Saved candidate: {MODEL_FILE}')
        print(f'Saved evaluation: {RESULTS_FILE}')

        if SHOW_PLOTS:
            fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
            names = [record['experiment'] for record in records if record['model'] == 'RLS']
            x = np.arange(len(names))
            rls = [record for record in records if record['model'] == 'RLS']
            rff = [record for record in records if record['model'] == 'RFF']
            axes[0].bar(x-0.18, [r['pitch'] for r in rls], width=0.36, label='RLS')
            axes[0].bar(x+0.18, [r['pitch'] for r in rff], width=0.36, label='RFF')
            axes[0].set_ylabel('0.76–0.80 s terminal pitch RMSE (deg)')
            axes[1].bar(x-0.18, [r['omega'] for r in rls], width=0.36, label='RLS')
            axes[1].bar(x+0.18, [r['omega'] for r in rff], width=0.36, label='RFF')
            axes[1].set_ylabel('Terminal pitch-rate RMSE (rad/s)')
            axes[1].set_xticks(x, names)
            for ax in axes:
                ax.legend()
                ax.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(FIGURE_FILE, dpi=180)
            plt.show()
        else:
            print('SHOW_PLOTS=False; numerical results are still saved.')
