"""RFF residual dynamics for RC-car MPPI (wheelie region only).

States are [x, v, theta, omega] (SI units), u is normalized PWM.
The saved model contains a fixed RLS baseline plus nonlinear RFF corrections.
"""
import numpy as np
import torch


def rff_features_numpy(state, u, model):
    z = np.array([state[1], state[2], state[3], u], dtype=float)
    z = (z - model['mean']) / model['scale']
    return np.sqrt(2.0 / model['frequency'].shape[1]) * np.cos(z @ model['frequency'] + model['phase'])


def dynamics_numpy(state, u, model):
    _, v, theta, omega = state
    a = model['baseline']
    c = np.cos(theta)
    v_dot = a[0]*u + a[1]*v + a[2]*abs(v)*v + a[3]*u*v
    omega_dot = a[4]*u + a[5]*c + a[6]*omega + a[7]*abs(omega)*omega + a[8]*v + a[9]*u*omega
    if model['coef_v'].size and np.any(model['coef_v']):
        phi = rff_features_numpy(state, u, model)
        v_dot += float(phi @ model['coef_v'])
        omega_dot += float(phi @ model['coef_w'])
    elif model['coef_w'].size and np.any(model['coef_w']):
        phi = rff_features_numpy(state, u, model)
        omega_dot += float(phi @ model['coef_w'])
    if theta >= 0.0 and omega_dot > 0.0:
        omega_dot = 0.0
    return np.array([v, v_dot, omega, omega_dot], dtype=float)


def rk4_step_numpy(state, u, dt, model):
    k1 = dynamics_numpy(state, u, model)
    k2 = dynamics_numpy(state + 0.5*dt*k1, u, model)
    k3 = dynamics_numpy(state + 0.5*dt*k2, u, model)
    k4 = dynamics_numpy(state + dt*k3, u, model)
    return state + (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)


def load_rff_numpy(path):
    with np.load(path) as data:
        return {key: data[key].copy() for key in ('baseline', 'mean', 'scale', 'frequency', 'phase', 'coef_v', 'coef_w')}


def load_rff_torch(path, device='cpu', dtype=torch.float32):
    model = load_rff_numpy(path)
    return {key: torch.as_tensor(value, dtype=dtype, device=device) for key, value in model.items()}


def rff_dynamics_torch(state: torch.Tensor, u: torch.Tensor, model: dict) -> torch.Tensor:
    """Evaluate batched fixed RFF dynamics; load model tensors once outside MPPI."""
    v = state[..., 1]
    theta = state[..., 2]
    omega = state[..., 3]
    u = torch.broadcast_to(u, v.shape)
    a = model['baseline']
    c = torch.cos(theta)
    v_dot = a[0]*u + a[1]*v + a[2]*torch.abs(v)*v + a[3]*u*v
    omega_dot = a[4]*u + a[5]*c + a[6]*omega + a[7]*torch.abs(omega)*omega + a[8]*v + a[9]*u*omega
    z = torch.stack((v, theta, omega, u), dim=-1)
    z = (z - model['mean']) / model['scale']
    phi = (2.0/model['frequency'].shape[1])**0.5 * torch.cos(z @ model['frequency'] + model['phase'])
    v_dot = v_dot + phi @ model['coef_v']
    omega_dot = omega_dot + phi @ model['coef_w']
    omega_dot = torch.where((theta >= 0.0) & (omega_dot > 0.0), torch.zeros_like(omega_dot), omega_dot)
    return torch.stack((v, v_dot, omega, omega_dot), dim=-1)
