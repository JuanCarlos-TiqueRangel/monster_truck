import numpy as np
import torch

N_V = 7
N_W = 11
N = N_V + N_W


def nominal_rls_parameters(p=None):
    return np.zeros(N, dtype=float)


def rls_features(state, tau):
    _, v, theta, omega = state
    s = np.sin(theta)
    c = np.cos(theta)
    phi_v = np.array([tau, v, abs(v) * v, s, omega**2 * s, tau * v, 1.0], dtype=float)
    phi_w = np.array([tau, omega, abs(omega) * omega, s, c, s * c,
                      tau * c, omega**2 * s * c, v * c, abs(v) * omega, 1.0], dtype=float)
    return phi_v, phi_w


def rls_predict(state, tau, a):
    phi_v, phi_w = rls_features(state, tau)
    return float(phi_v @ a[:N_V]), float(phi_w @ a[N_V:N])


def rls_update(state, tau, vx_dot, omega_pitch_dot, a, P,
               forgetting_factor=0.999, sigma_v_dot=2.0, sigma_omega_dot=5.0,
               update_angular=True, features=None):
    phi_v, phi_w = rls_features(state, tau)
    a_new = np.asarray(a, dtype=float).copy()
    P_new = np.asarray(P, dtype=float).copy()
    v_hat_before, w_hat_before = rls_predict(state, tau, a_new)

    for offset, phi, target, sigma, enabled in (
        (0, phi_v, vx_dot, sigma_v_dot, True),
        (N_V, phi_w, omega_pitch_dot, sigma_omega_dot, update_angular),
    ):
        if not enabled:
            continue
        n = len(phi)
        w = a_new[offset:offset + n]
        covariance = P_new[offset:offset + n, offset:offset + n]
        prior = covariance / forgetting_factor
        denominator = float(phi @ prior @ phi + sigma**2)
        if not np.isfinite(denominator) or denominator <= 1e-12:
            continue
        gain = prior @ phi / denominator
        w = w + gain * (target - phi @ w)
        covariance = prior - np.outer(gain, phi) @ prior
        a_new[offset:offset + n] = w
        P_new[offset:offset + n, offset:offset + n] = 0.5 * (covariance + covariance.T)

    v_hat_after, w_hat_after = rls_predict(state, tau, a_new)
    return a_new, P_new, {
        'v_dot_hat': v_hat_after,
        'omega_dot_hat': w_hat_after,
        'v_dot_hat_post': v_hat_after,
        'omega_dot_hat_post': w_hat_after,
        'v_dot_error': float(vx_dot - v_hat_before),
        'omega_dot_error': float(omega_pitch_dot - w_hat_before),
        'n_v': N_V,
        'n_w': N_W,
        'skipped': False,
    }


def rls_dynamics_numpy(state, tau, a):
    v_dot, omega_dot = rls_predict(state, tau, a)
    if state[2] >= 0.0 and omega_dot > 0.0:
        omega_dot = 0.0
    return np.array([state[1], v_dot, state[3], omega_dot], dtype=float)


def rls_dynamics_torch(state: torch.Tensor, tau: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    v = state[..., 1]
    theta = state[..., 2]
    omega = state[..., 3]
    s = torch.sin(theta)
    c = torch.cos(theta)
    v_dot = (a[0] * tau + a[1] * v + a[2] * torch.abs(v) * v + a[3] * s
             + a[4] * omega**2 * s + a[5] * tau * v + a[6])
    omega_dot = (a[7] * tau + a[8] * omega + a[9] * torch.abs(omega) * omega
                 + a[10] * s + a[11] * c + a[12] * s * c + a[13] * tau * c
                 + a[14] * omega**2 * s * c + a[15] * v * c
                 + a[16] * torch.abs(v) * omega + a[17])
    omega_dot = torch.where((theta >= 0.0) & (omega_dot > 0.0), torch.zeros_like(omega_dot), omega_dot)
    return torch.stack([v, v_dot, omega, omega_dot], dim=-1)
