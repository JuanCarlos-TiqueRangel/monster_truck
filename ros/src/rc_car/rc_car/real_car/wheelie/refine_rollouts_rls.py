#!/usr/bin/env python3
"""Refine fixed integral-RLS weights for multi-step wheelie prediction.

The 80-ms integral RLS model provides the initial weights. PyTorch then
optimizes the SAME 10 coefficients to predict measured state trajectories
using RK4 and recorded zero-order-held PWM. This is multi-step output-error
refinement, not another RLS update. exp_7 is used only for comparison.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from rls import N, FEATURES_V, FEATURES_W, rk4_step, rls_dynamics_torch

# ============================================================
# SETTINGS
# ============================================================
ROOT = Path('/ros_ws/src/rc_car/rc_car/real_car/wheelie/rosbags')
INITIAL_WEIGHTS = ROOT / 'rls_delay_scan' / 'rls_integral_delay_candidate.npz'
OUTPUT_WEIGHTS = ROOT / 'rls_multistep_refined_candidate.npz'
TRAIN_EXPERIMENTS = ['exp_2', 'exp_3', 'exp_4', 'exp_5', 'exp_6']
VALIDATION_EXPERIMENTS = ['exp_7']
WHEELIE_PITCH_MAX = np.deg2rad(-20.0)
MIN_INTERVAL_S = 0.002
MAX_INTERVAL_S = 0.05
MIN_ROLLOUT_S = 0.76
MAX_ROLLOUT_S = 0.80
MAX_ROLLOUT_STEPS = 60
TRAIN_START_STRIDE = 8
EPOCHS = 160
LEARNING_RATE = 0.004
MAX_RELATIVE_WEIGHT_CHANGE = 0.30
REGULARIZATION = 0.02
DEVICE = 'cpu'
MAX_ABS_PREDICTION = 1e5

# ============================================================
# DATA AND VALIDITY
# ============================================================
def load_experiment(name):
    path = ROOT / name / f'rls_synchronized_{name}.csv'
    df = pd.read_csv(path)
    required = ['time_s', 'x', 'v', 'theta', 'omega', 'u']
    if not set(required).issubset(df.columns):
        raise ValueError(f'{path}: required columns missing')
    df = df.dropna(subset=required).sort_values('time_s').drop_duplicates('time_s')
    t = df['time_s'].to_numpy(dtype=float)
    states = df[['x', 'v', 'theta', 'omega']].to_numpy(dtype=float)
    u = df['u'].to_numpy(dtype=float)
    return t, states, u


def interval_ok(dt, s0, s1, u):
    return (MIN_INTERVAL_S <= dt <= MAX_INTERVAL_S
            and np.all(np.isfinite(s0)) and np.all(np.isfinite(s1))
            and np.isfinite(u) and s0[2] < WHEELIE_PITCH_MAX
            and s1[2] < WHEELIE_PITCH_MAX
            and max(abs(s0[1]), abs(s1[1])) <= 20.0
            and max(abs(s0[3]), abs(s1[3])) <= 40.0)


def make_rollouts(names, stride):
    windows = []
    for name in names:
        t, states, u = load_experiment(name)
        count = 0
        for k in range(0, len(t) - 1, stride):
            j = k
            while j < len(t) - 1 and j - k < MAX_ROLLOUT_STEPS:
                if t[j+1] - t[k] > MAX_ROLLOUT_S + 1e-10:
                    break
                if not interval_ok(t[j+1] - t[j], states[j], states[j+1], u[j]):
                    break
                j += 1
            if j == k or t[j] - t[k] < MIN_ROLLOUT_S:
                continue
            windows.append((name, t[k:j+1], states[k:j+1], u[k:j]))
            count += 1
        print(f'{name}: {count} valid multi-step rollouts')
    if not windows:
        raise RuntimeError('No wheelie-only rollouts: inspect time ranges and pitch limits.')
    return windows


def batch_tensors(windows):
    batches = len(windows)
    steps = MAX_ROLLOUT_STEPS
    initial = np.zeros((batches, 4))
    controls = np.zeros((batches, steps))
    dt = np.zeros((batches, steps))
    targets = np.zeros((batches, steps, 4))
    valid = np.zeros((batches, steps))
    terminal_index = np.zeros(batches, dtype=int)
    for i, (_, t, states, u) in enumerate(windows):
        n = len(t) - 1
        initial[i] = states[0]
        controls[i, :n] = u
        dt[i, :n] = np.diff(t)
        targets[i, :n] = states[1:]
        valid[i, :n] = 1.0
        terminal_index[i] = n - 1
    opts = {'device': DEVICE, 'dtype': torch.float64}
    return (torch.tensor(initial, **opts), torch.tensor(controls, **opts),
            torch.tensor(dt, **opts), torch.tensor(targets, **opts),
            torch.tensor(valid, **opts), torch.tensor(terminal_index, dtype=torch.long, device=DEVICE))

# ============================================================
# DIFFERENTIABLE BATCHED RK4
# ============================================================
def rk4_batch(state, u, dt, weights):
    h = dt[:, None]
    k1 = rls_dynamics_torch(state, u, weights)
    k2 = rls_dynamics_torch(state + 0.5*h*k1, u, weights)
    k3 = rls_dynamics_torch(state + 0.5*h*k2, u, weights)
    k4 = rls_dynamics_torch(state + h*k3, u, weights)
    return state + (h/6.0)*(k1 + 2*k2 + 2*k3 + k4)


def objective(weights, arrays, initial_weights):
    initial, controls, dt, targets, valid, terminal_index = arrays
    state = initial
    losses = []
    terminal_states = []
    scales = torch.tensor([0.0, 1.0/0.5, 1.0/np.deg2rad(15.0), 1.0/1.5],
                          dtype=torch.float64, device=DEVICE)
    for j in range(dt.shape[1]):
        state = rk4_batch(state, controls[:, j], dt[:, j], weights)
        error = (state - targets[:, j]) * scales
        losses.append((error.square().sum(dim=1)) * valid[:, j])
        terminal_states.append(state)
    loss_sequence = torch.stack(losses, dim=1)
    predicted = torch.stack(terminal_states, dim=1)
    row = torch.arange(len(terminal_index), device=DEVICE)
    terminal = predicted[row, terminal_index]
    measured = targets[row, terminal_index]
    terminal_loss = (((terminal - measured)*scales).square().sum(dim=1)).mean()
    trajectory_loss = loss_sequence.sum() / valid.sum().clamp_min(1.0)
    scale = torch.maximum(initial_weights.abs(), torch.ones_like(initial_weights))
    penalty = (((weights - initial_weights) / scale).square()).mean()
    return trajectory_loss + terminal_loss + REGULARIZATION*penalty


def evaluate(windows, weights):
    final_errors = []
    failed = 0
    for _, t, states, u in windows:
        state = states[0].copy()
        for j in range(len(t) - 1):
            with np.errstate(over='ignore', invalid='ignore'):
                state = rk4_step(state, u[j], t[j+1] - t[j], weights)
            if not np.all(np.isfinite(state)) or np.max(np.abs(state)) > MAX_ABS_PREDICTION:
                failed += 1
                break
        else:
            final_errors.append(state - states[-1])
    if failed or not final_errors:
        return np.inf, np.inf, failed
    err = np.asarray(final_errors)
    pitch_rmse = float(np.degrees(np.sqrt(np.mean(err[:, 2]**2))))
    omega_rmse = float(np.sqrt(np.mean(err[:, 3]**2)))
    return pitch_rmse, omega_rmse, failed

# ============================================================
# INITIALIZE FROM RLS; REFINE ONLY ON TRAINING EXPERIMENTS
# ============================================================
if set(TRAIN_EXPERIMENTS) & set(VALIDATION_EXPERIMENTS):
    raise ValueError('Training and validation sets must not overlap')
with np.load(INITIAL_WEIGHTS) as data:
    initial_np = np.asarray(data['a'], dtype=np.float64)
    features_v = tuple(data['features_v'].tolist())
    features_w = tuple(data['features_w'].tolist())
    delay = float(data['effective_input_delay_s']) if 'effective_input_delay_s' in data else 0.0
if initial_np.shape != (N,):
    raise ValueError('Saved RLS weights have incorrect dimensions')
if features_v != tuple(FEATURES_V) or features_w != tuple(FEATURES_W):
    raise ValueError('Saved RLS feature order disagrees with current rls.py')
if abs(delay) > 1e-12:
    raise ValueError('This refinement expects the zero-added-delay candidate')

train_windows = make_rollouts(TRAIN_EXPERIMENTS, TRAIN_START_STRIDE)
validation_windows = make_rollouts(VALIDATION_EXPERIMENTS, 1)
train_batch = batch_tensors(train_windows)
initial_weights = torch.tensor(initial_np, dtype=torch.float64, device=DEVICE)
change_limits = MAX_RELATIVE_WEIGHT_CHANGE * torch.maximum(initial_weights.abs(), torch.ones_like(initial_weights))
parameter = torch.nn.Parameter(torch.zeros(N, dtype=torch.float64, device=DEVICE))
optimizer = torch.optim.Adam([parameter], lr=LEARNING_RATE)

start_pitch, start_omega, start_fail = evaluate(validation_windows, initial_np)
print(f'Initial RLS: held-out pitch {start_pitch:.3f} deg, omega {start_omega:.4f} rad/s; failed {start_fail}')

best_loss = np.inf
best_weights = initial_np.copy()
for epoch in range(1, EPOCHS+1):
    optimizer.zero_grad()
    weights = initial_weights + change_limits*torch.tanh(parameter)
    loss = objective(weights, train_batch, initial_weights)
    if not torch.isfinite(loss):
        print(f'Nonfinite training loss at epoch {epoch}; retaining best finite weights')
        break
    value = float(loss.item())
    if value < best_loss:
        best_loss = value
        best_weights = weights.detach().cpu().numpy().copy()
    loss.backward()
    torch.nn.utils.clip_grad_norm_([parameter], 5.0)
    optimizer.step()
    if epoch % 40 == 0 or epoch == 1:
        print(f'epoch {epoch:3d}: training loss {value:.5f}')

end_pitch, end_omega, end_fail = evaluate(validation_windows, best_weights)
print(f'Refined model: held-out pitch {end_pitch:.3f} deg, omega {end_omega:.4f} rad/s; failed {end_fail}')
if np.isfinite(end_pitch) and np.isfinite(end_omega) and end_pitch < start_pitch and end_omega <= 1.10 * start_omega:
    np.savez(OUTPUT_WEIGHTS, a=best_weights, features_v=np.array(FEATURES_V),
             features_w=np.array(FEATURES_W), source=str(INITIAL_WEIGHTS),
             method='multistep_output_error_refinement', train_window_steps=4)
    print(f'Saved candidate: {OUTPUT_WEIGHTS}')
else:
    print('No acceptable improvement in pitch and pitch-rate accuracy: KEEP the initial 80-ms integral-RLS model.')
print('Note: exp_7 has been used for model selection. Collect an untouched experiment for final evaluation.')
