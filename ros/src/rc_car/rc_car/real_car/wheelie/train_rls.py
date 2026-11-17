from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from rls import N, N_V, N_W, nominal_rls_parameters, rls_update, rls_predict

# ============================================================
# SETTINGS
# ============================================================
ROOT = Path(__file__).resolve().parent / 'rosbags'
TRAIN_EXPERIMENTS = ['exp_2', 'exp_3', 'exp_4', 'exp_5', 'exp_6']
VALIDATION_EXPERIMENTS = ['exp_2']
WEIGHTS_FILE = ROOT / 'rls_original_18features_new_data.npz'
LOAD_PREVIOUS_WEIGHTS = False
FORGETTING_FACTOR = 0.999
PRIOR_VARIANCE = 1000.0
SIGMA_V_DOT = 2.0
SIGMA_OMEGA_DOT = 5.0
MIN_DT = 0.002
MAX_DT = 0.05
MAX_ABS_V = 20.0
MAX_ABS_OMEGA = 40.0
WHEELIE_ONLY = False
MAX_PITCH_DEG = -20.0
TELEMETRY_MATCH_TOLERANCE_S = 0.015
AX_SCALE = 1.0  # Set to 9.81 if telemetry ax is in g instead of m/s^2
PITCH_ACCEL_SCALE = 1.0  # Set to np.pi / 180 if telemetry pitch_accel is deg/s^2
SHOW_PLOTS = True
SAVE_PLOTS = True


def load_experiment(name):
    state_path = ROOT / name / f'rls_synchronized_{name}.csv'
    telemetry_path = ROOT / name / f'telemetry_{name}.csv'
    if not state_path.exists():
        raise FileNotFoundError(state_path)
    if not telemetry_path.exists():
        raise FileNotFoundError(telemetry_path)

    state_df = pd.read_csv(state_path)
    telemetry_df = pd.read_csv(telemetry_path)
    state_columns = ['time_s', 'x', 'v', 'theta', 'omega', 'u']
    telemetry_columns = ['time_s', 'ax', 'pitch_accel']
    for path, df, columns in ((state_path, state_df, state_columns), (telemetry_path, telemetry_df, telemetry_columns)):
        missing = [column for column in columns if column not in df.columns]
        if missing:
            raise ValueError(f'{path}: missing columns {missing}')

    state_df = state_df[state_columns].dropna().sort_values('time_s').drop_duplicates('time_s')
    telemetry_df = telemetry_df[telemetry_columns].dropna().sort_values('time_s').drop_duplicates('time_s')
    merged = pd.merge_asof(state_df, telemetry_df, on='time_s', direction='nearest', tolerance=TELEMETRY_MATCH_TOLERANCE_S)
    matched = merged['ax'].notna() & merged['pitch_accel'].notna()
    print(f'{name}: telemetry matched {matched.sum()}/{len(merged)} synchronized samples')
    if matched.sum() < 3:
        raise ValueError(f'{name}: too few matched telemetry samples; check timestamp alignment and tolerance')

    t = merged['time_s'].to_numpy(dtype=float)
    states = merged[['x', 'v', 'theta', 'omega']].to_numpy(dtype=float)
    u = merged['u'].to_numpy(dtype=float)
    v_dot = merged['ax'].to_numpy(dtype=float) * AX_SCALE
    omega_dot = merged['pitch_accel'].to_numpy(dtype=float) * PITCH_ACCEL_SCALE
    return t, states, u, v_dot, omega_dot


def valid_samples(t, states, u):
    dt = np.diff(t)
    good_dt = (dt >= MIN_DT) & (dt <= MAX_DT)
    good = np.isfinite(states).all(axis=1) & np.isfinite(u)
    good &= np.abs(states[:, 1]) <= MAX_ABS_V
    good &= np.abs(states[:, 3]) <= MAX_ABS_OMEGA
    if WHEELIE_ONLY:
        good &= states[:, 2] < np.deg2rad(MAX_PITCH_DEG)
    # Telemetry accelerations are measured, so no central differences are needed.
    valid = good.copy()
    valid[1:] &= good_dt
    return valid


def train_experiment(name, a, P):
    t, states, u, v_dot, omega_dot = load_experiment(name)
    valid = valid_samples(t, states, u) & np.isfinite(v_dot) & np.isfinite(omega_dot)
    indices = np.flatnonzero(valid)
    for i in indices:
        a, P, _ = rls_update(states[i], float(u[i]), float(v_dot[i]), float(omega_dot[i]),
                             a, P, forgetting_factor=FORGETTING_FACTOR,
                             sigma_v_dot=SIGMA_V_DOT, sigma_omega_dot=SIGMA_OMEGA_DOT)
    print(f'{name}: {len(indices)} RLS updates / {len(t)} samples')
    return a, P


def integrate_predictions(t, measured, acceleration, valid):
    """Integrate predicted acceleration over consecutive valid samples.

    Each valid segment starts from its measured initial velocity. The acceleration
    samples are evaluated at measured states (not recursively predicted states).
    """
    estimated = np.full(len(t), np.nan)
    for i in range(len(t)):
        if not valid[i]:
            continue
        if i == 0 or not valid[i - 1]:
            estimated[i] = measured[i]
            continue
        dt = t[i] - t[i - 1]
        estimated[i] = estimated[i - 1] + 0.5 * dt * (acceleration[i - 1] + acceleration[i])
    return estimated


def evaluate_experiment(name, a):
    t, states, u, v_dot, omega_dot = load_experiment(name)
    valid = valid_samples(t, states, u) & np.isfinite(v_dot) & np.isfinite(omega_dot)
    v_pred = np.full(len(t), np.nan)
    w_pred = np.full(len(t), np.nan)

    for i in np.flatnonzero(valid):
        v_pred[i], w_pred[i] = rls_predict(states[i], float(u[i]), a)

    if not np.any(valid):
        print(f'{name}: no valid samples')
        return

    # Reconstruct linear velocity and pitch rate by integrating RLS accelerations.
    v_integrated = integrate_predictions(t, states[:, 1], v_pred, valid)
    omega_integrated = integrate_predictions(t, states[:, 3], w_pred, valid)

    rmse_v_dot = np.sqrt(np.mean((v_dot[valid] - v_pred[valid])**2))
    rmse_w_dot = np.sqrt(np.mean((omega_dot[valid] - w_pred[valid])**2))
    rmse_v = np.sqrt(np.mean((states[valid, 1] - v_integrated[valid])**2))
    rmse_w = np.sqrt(np.mean((states[valid, 3] - omega_integrated[valid])**2))

    print(f'{name}: {valid.sum()} valid samples')
    print(f'  Linear acceleration RMSE: {rmse_v_dot:.4f} m/s²')
    print(f'  Angular acceleration RMSE: {rmse_w_dot:.4f} rad/s²')
    print(f'  Integrated velocity RMSE: {rmse_v:.4f} m/s')
    print(f'  Integrated pitch-rate RMSE: {rmse_w:.4f} rad/s')

    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True)
    axes[0, 0].plot(t, v_dot, color='black', label=r'Measured $\dot v$')
    axes[0, 0].plot(t, v_pred, color='crimson', label=r'RLS $\hat{\dot v}$')
    axes[0, 0].set_ylabel('Linear acceleration (m/s²)')

    axes[0, 1].plot(t, states[:, 1], color='black', label=r'Measured $v$')
    axes[0, 1].plot(t, v_integrated, color='crimson', label=r'Integrated RLS $\hat v$')
    axes[0, 1].set_ylabel('Linear velocity (m/s)')

    axes[1, 0].plot(t, omega_dot, color='black', label=r'Measured $\dot\omega$')
    axes[1, 0].plot(t, w_pred, color='darkcyan', label=r'RLS $\hat{\dot\omega}$')
    axes[1, 0].set_ylabel('Angular acceleration (rad/s²)')

    axes[1, 1].plot(t, states[:, 3], color='black', label=r'Measured $\omega$')
    axes[1, 1].plot(t, omega_integrated, color='darkcyan', label=r'Integrated RLS $\hat\omega$')
    axes[1, 1].set_ylabel('Pitch rate (rad/s)')

    for ax in axes.flat:
        ax.set_xlabel('Time (s)')
        ax.legend()
        ax.grid(True, alpha=0.3)

    fig.suptitle(f'{name}: RLS accelerations and integrated velocities')
    fig.tight_layout()
    if SAVE_PLOTS:
        fig.savefig(ROOT / f'rls_original_validation_{name}.png', dpi=200, bbox_inches='tight')
    if not SHOW_PLOTS:
        plt.close(fig)


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    a = nominal_rls_parameters()
    P = np.eye(N) * PRIOR_VARIANCE
    if LOAD_PREVIOUS_WEIGHTS and WEIGHTS_FILE.exists():
        with np.load(WEIGHTS_FILE) as saved:
            a = saved['a'].copy()
            P = saved['P'].copy()
        if a.shape != (N,) or P.shape != (N, N):
            raise ValueError(f'Expected weights ({N},) and covariance ({N},{N})')
        print(f'Loaded {WEIGHTS_FILE}')

    for name in TRAIN_EXPERIMENTS:
        a, P = train_experiment(name, a, P)

    np.savez(WEIGHTS_FILE, a=a, P=P)
    print(f'Saved {WEIGHTS_FILE}')
    print('Linear weights:', np.array2string(a[:N_V], precision=6))
    print('Angular weights:', np.array2string(a[N_V:], precision=6))

    for name in VALIDATION_EXPERIMENTS:
        evaluate_experiment(name, a)
    if SHOW_PLOTS:
        plt.show()


if __name__ == '__main__':
    main()
