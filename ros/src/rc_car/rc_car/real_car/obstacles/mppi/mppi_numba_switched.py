#!/usr/bin/env python3

import json
import math
import os
import numpy as np
import torch
from numba import njit, prange

from params_mppi import MPPIConfig, ABConfig
import rls as _rls
from rls import ROLLOUT, FirmwareConfig, THETA_REST, U_POW

USE_DRIVE_MODEL = True        # False = RLS model everywhere (as before)

DRIVE_PARAMS_FILE = os.path.join(os.path.dirname(_rls.__file__), "drive_params.json")   # written by fit_drive_rls.py
DRIVE_C = np.array(json.load(open(DRIVE_PARAMS_FILE))["a"])
DRIVE_PWM_FWD = 1560.0              # us: 1550 does not move the truck from rest, 1570 does
DRIVE_PWM_REV = 1475.0              # us: 1450 drives backward, 1500 is neutral
DRIVE_V_STOP = 0.05                 # m/s: below this the truck counts as standing
DRIVE_OMEGA_DAMP = 30.0             # 1/s
DRIVE_BAND_MIN = -10.0              # deg: firmware drive band is -10..+10
DRIVE_MIN_PITCH = math.radians(-8.0)
DRIVE_MAX_RATE = 3.0                # rad/s


# ============================================================
# ESP32 PID COPY (one sample, one rollout)
# ============================================================

@njit(cache=True, inline="always")
def _pid_step(err_sum, running, flipped, theta, omega, ref, kp, ki, kd, out_lim, sp_ground, flip_deg, rearm_deg, dt):
    thd = math.degrees(theta)
    rd = math.degrees(omega)

    if flipped and abs(thd) < rearm_deg:
        flipped = False
    trip = (thd < flip_deg) or (abs(thd) > 90.0)
    running = running and (not trip) and (not flipped)
    flipped = flipped or trip

    e = thd - ref
    pd = kp * e + kd * rd
    cand = pd + ki * (err_sum + e * dt)
    ok = (cand < out_lim or e < 0.0) and (cand > -out_lim or e > 0.0)
    es_new = err_sum + e * dt if ok else err_sum

    out = min(max(pd + ki * es_new, -out_lim), out_lim)
    pwm_c = min(max(np.trunc(1500.0 + out), 1000.0), 2000.0)

    compute = running and (ref <= sp_ground) and (not flipped)
    if compute:
        return pwm_c, es_new, (not flipped), flipped
    return 1500.0, 0.0, (not flipped), flipped


@njit(cache=True, inline="always")
def _valid_reference(u):
    if u > -27.5:
        return 0.0
    return min(max(u, -62.0), -57.5)


# ============================================================
# RLS DYNAMICS (same as rls_dynamics_torch) + GP RESIDUAL
# ============================================================

@njit(cache=True, inline="always")
def _dynamics(v_state, theta, omega, h0, h1, h2, h5, a, gv, gw):
    v = max(v_state, 0.0)
    s = math.sin(theta)
    c = math.cos(theta)

    on1 = 1.0 if h1 > 1500.0 else 0.0
    on2 = 1.0 if h2 > 1500.0 else 0.0
    on5 = 1.0 if h5 > 1500.0 else 0.0
    u2 = max((h2 - 1500.0) / 200.0, 0.0) ** U_POW
    u1 = max((h1 - 1500.0) / 250.0, 0.0)

    v_dot = (a[0] * u2
             + a[1] * v * on2
             + a[2] * on2
             + a[3] * (1.0 - on2)
             + a[4] * v * (1.0 - on2)
             + a[5] * on2 * (c - 1.0)
             + a[6] * on2 * s
             + a[7] * on2 * (1.0 - on5))

    if v_state <= 0.0 and v_dot < 0.0:          # no reversing
        v_dot = 0.0

    omega_dot = (a[8] * s
                 + a[9] * c
                 + a[10] * omega
                 + a[11] * u1
                 + a[12] * v * on1
                 + a[13] * u1 * c
                 + a[14] * v_dot * c)

    v_dot = v_dot + gv                           # GP residual (gv = gw = 0 without a GP)
    omega_dot = omega_dot + gw
    if v_state <= 0.0 and v_dot < 0.0:
        v_dot = 0.0

    if theta >= THETA_REST and omega_dot > 0.0:  # nose pushed into the ground
        omega_dot = 0.0

    return v, v_dot, omega, omega_dot


@njit(cache=True, inline="always")
def _drive_dynamics(v, omega, h5, c, gv, gw):
    """Drive-mode model + GP residual. Returns (x_dot, v_dot, theta_dot, omega_dot)."""
    if h5 >= DRIVE_PWM_FWD:
        v_dot = c[0] + c[1] * (h5 - 1500.0) / 100.0 + c[2] * v
    elif h5 <= DRIVE_PWM_REV:
        r = (1500.0 - h5) / 100.0
        if v > DRIVE_V_STOP:
            v_dot = c[5] * r + c[6] * v           # brake
        else:
            v_dot = c[7] * r + c[8] * v           # reverse drive
    elif v > DRIVE_V_STOP:
        v_dot = c[3] + c[4] * v                   # coast forward
    elif v < -DRIVE_V_STOP:
        v_dot = -c[3] + c[4] * v                  # coast backward
    else:
        v_dot = 0.0                               # standing, neutral

    return v, v_dot + gv, omega, -DRIVE_OMEGA_DAMP * omega + gw


@njit(cache=True, inline="always")
def is_drive(ref_deg, theta, omega):
    """Drive model for this step? ESP32 in the drive band and the truck on its wheels."""
    return USE_DRIVE_MODEL and ref_deg >= DRIVE_BAND_MIN and theta > DRIVE_MIN_PITCH and abs(omega) < DRIVE_MAX_RATE


@njit(cache=True, inline="always")
def _deriv(s, h, a, c, gv, gw, drive):
    """d/dt (x, v, theta, omega): drive model on the ground in the drive band, RLS model otherwise (+ GP)."""
    if drive:
        return _drive_dynamics(s[1], s[3], h[5], c, gv, gw)
    return _dynamics(s[1], s[2], s[3], h[0], h[1], h[2], h[5], a, gv, gw)


@njit(cache=True, inline="always")
def _add(s, k, dt):
    """s + dt * k for the 4-state tuple."""
    return (s[0] + dt * k[0], s[1] + dt * k[1], s[2] + dt * k[2], s[3] + dt * k[3])


@njit(cache=True)
def step_model(s, h, a, c, gv, gw, drive, rk4, dt):
    """One 20 ms step, s = (x, v, theta, omega), h = [P_j .. P_j-5]: RK4 or Euler, then the clamps."""
    v0 = s[1]
    if rk4:
        k1 = _deriv(s, h, a, c, gv, gw, drive)
        k2 = _deriv(_add(s, k1, 0.5 * dt), h, a, c, gv, gw, drive)
        k3 = _deriv(_add(s, k2, 0.5 * dt), h, a, c, gv, gw, drive)
        k4 = _deriv(_add(s, k3, dt), h, a, c, gv, gw, drive)
        s = _add(s, _add(_add(k1, k4, 1.0), _add(k2, k3, 1.0), 2.0), dt / 6.0)   # k1 + 2 k2 + 2 k3 + k4
    else:
        s = _add(s, _deriv(s, h, a, c, gv, gw, drive), dt)

    x, v, th, w = s
    if drive:
        if h[5] > DRIVE_PWM_REV and v0 * v < 0.0 and abs(v0) > DRIVE_V_STOP:
            v = 0.0                              # coasting or throttle stops the truck, never reverses it
        return x, min(max(v, -10.0), 10.0), min(max(th, -0.2), 0.2), min(max(w, -30.0), 30.0)
    landing = th >= 0.0 and w > 0.0              # landing and clamps (as before)
    return x, min(max(v, -10.0), 10.0), min(th, 0.0), 0.0 if landing else min(max(w, -30.0), 30.0)


# ============================================================
# ONE STEP FOR ALL K ROLLOUTS (two halves: the GP is evaluated between them)
# ============================================================
# S = [x, v, theta, omega]   Q = [err_sum, running, flipped, ref applied]   H = [P_j, P_j-1, ..., P_j-5]
# U[k, n] = [pitch reference (deg), throttle (us)]

@njit(cache=True, parallel=True)
def _begin_step(n, U, S, Q, H, u_hold, p_hold, cost, pwm_log, goal_x, ref_now, pwm_now, latency,
                v_cruise, a_brake, q_wheelie, kp, ki, kd, out_lim, sp_ground, flip_deg, rearm_deg, pid_dt):
    """Cost: drive at the speed that still stops at B (+ a cost per wheelie step). Then what drives the
    ESC, as the firmware: drive band -> MPPI's throttle, wheelie band -> the PID copy."""
    for k in prange(U.shape[0]):
        x, v, th, w = S[k, 0], S[k, 1], S[k, 2], S[k, 3]
        u_r, u_p = U[k, n, 0], U[k, n, 1]

        v_des = min(v_cruise, math.sqrt(2.0 * a_brake * max(goal_x - x, 0.0)))   # cruise, then brake to stop at B
        cost[k] += (v - v_des) ** 2

        if n > 0:                                # PWM history: P_j-1 .. P_j-5
            H[k, 5], H[k, 4], H[k, 3], H[k, 2], H[k, 1] = H[k, 4], H[k, 3], H[k, 2], H[k, 1], H[k, 0]
        u_ref = _valid_reference(u_r)
        if latency == 0:
            r_pid, p_cmd = u_ref, u_p
        elif n == 0:
            r_pid, p_cmd = ref_now, pwm_now
        else:
            r_pid, p_cmd = u_hold[k], p_hold[k]
        u_hold[k] = u_ref
        p_hold[k] = u_p

        pwm, es, running, flipped = _pid_step(Q[k, 0], Q[k, 1] > 0.5, Q[k, 2] > 0.5, th, w, r_pid,
                                              kp, ki, kd, out_lim, sp_ground, flip_deg, rearm_deg, pid_dt)
        if r_pid >= DRIVE_BAND_MIN and not flipped:   # firmware drive mode: the ESC gets MPPI's throttle
            pwm = p_cmd
        else:                                         # wheelie mode
            cost[k] += q_wheelie
        H[k, 0] = pwm
        Q[k, 0] = es
        Q[k, 1] = 1.0 if running else 0.0
        Q[k, 2] = 1.0 if flipped else 0.0
        Q[k, 3] = r_pid
        pwm_log[k, n] = pwm


@njit(cache=True, parallel=True)
def _end_step(n, S, Q, H, gv, gw, a, c, rk4, dt, traj):
    """One step for every sample: drive model on the ground in the drive band, RLS model otherwise."""
    for k in prange(S.shape[0]):
        x, v, th, w = S[k, 0], S[k, 1], S[k, 2], S[k, 3]
        drive = is_drive(Q[k, 3], th, w)
        x, v, th, w = step_model((x, v, th, w), H[k], a, c, gv[k], gw[k], drive, rk4, dt)
        S[k, 0], S[k, 1], S[k, 2], S[k, 3] = x, v, th, w
        traj[k, n + 1, 0], traj[k, n + 1, 1], traj[k, n + 1, 2], traj[k, n + 1, 3] = x, v, th, w


# ============================================================
# CONTROLLER
# ============================================================

class MPPINumba:
    K = MPPIConfig.K            # number of sampled rollouts
    SIGMA = MPPIConfig.SIGMA    # exploration std on u
    LAM = MPPIConfig.LAM        # temperature (softmin sharpness)
    HOLD = ABConfig.HOLD

    def __init__(self, p, cfg, rls_parameters, gp=None, device=None, fast=True, integrator="rk4", dtype=None,
                 live_plot=False, seed=None):

        self.p = p
        self.cfg = cfg
        self.set_gp(gp)                    # your SVGPRegressor (or None): residual of the RLS model
        self.integrator = str(integrator).lower()
        self.rls_parameters = np.asarray(rls_parameters, dtype=np.float64).copy()
        self.rng = np.random.default_rng(seed)
        self.fw = FirmwareConfig()
        self.ab = ABConfig()

        self.last_solution = None

        self.mode, self.hold = False, 0     # wheelie chosen at the last solve, solves left to keep it

        self.last_costs = None
        self.last_prediction = None

        if live_plot:
            print("[MPPINumba] live plot is not available here; use last_prediction (mppi_plan_plotter.py) instead")

        # compile once now, so the first control step is not slow
        self.solve(np.array([0.0, 0.0, THETA_REST, 0.0]), self.ab.goal_x, np.array([0.0, 1500.0]))
        self.mode, self.hold = False, 0     # wheelie chosen at the last solve, solves left to keep it
        self.last_solution = None

    def set_rls_parameters(self, parameters):
        self.rls_parameters[:] = np.asarray(parameters, dtype=np.float64)


    def set_gp(self, gp):
        """Your GP's mean as a CUDA graph (same numbers as predict_torch_fast, Matern 3/2): one replay per horizon step."""
        self.gp, self.graph = gp, None
        if gp is None or not gp.ready or "cuda" not in str(gp.device):
            return
        fc, ch = gp.fast_cache, gp.fast_cache["channels"]
        il = torch.stack([c["inverse_lengthscale"] for c in ch])                    # outputs x inputs
        Zs = torch.stack([c["Z"] for c in ch]) * il[:, None, :]                      # inducing points / lengthscales
        z2 = (Zs * Zs).sum(-1)
        sa = torch.stack([c["alpha"] * c["outputscale"] * fc["y_std"][i] for i, c in enumerate(ch)])
        c0 = torch.stack([fc["y_mean"][i] + fc["y_std"][i] * c["prior_mean"] for i, c in enumerate(ch)])

        def mean(X):                                                                 # distances from one small matmul
            Xs = ((X - fc["x_mean"]) / fc["x_std"])[None] * il[:, None, :]
            r2 = ((Xs * Xs).sum(-1)[:, :, None] + z2[:, None, :] - 2 * Xs @ Zs.transpose(1, 2)).clamp_min(0)
            s = 1.7320508075688772 * torch.sqrt(r2 + 1e-12)
            return (c0[:, None] + torch.bmm((1 + s) * torch.exp(-s), sa[:, :, None])[..., 0]).T

        self.X_gpu = torch.zeros(self.K, 5, device=gp.device, dtype=gp.cfg.dtype)
        st = torch.cuda.Stream(); st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            for _ in range(3): mean(self.X_gpu)                                      # warm-up before recording
        torch.cuda.current_stream().wait_stream(st)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.Y_gpu = mean(self.X_gpu)



    def _gp_residual(self, S, pwm):
        """Your gp.predict_torch_fast for all K samples at once: input [x, v, theta, omega, pwm]."""
        if self.gp is None or not self.gp.ready:
            return np.zeros(S.shape[0]), np.zeros(S.shape[0])
        X = torch.from_numpy(np.column_stack([S, pwm]).astype(np.float32))
        if self.graph is None:
            r = self.gp.predict_torch_fast(X).numpy()
        else:
            self.X_gpu.copy_(X); self.graph.replay(); r = self.Y_gpu.cpu().numpy()
        r = r.astype(np.float64)
        return np.ascontiguousarray(r[:, 0]), np.ascontiguousarray(r[:, 1])

    def _warm_start(self, N, u_prev):
        if self.last_solution is None:
            return np.tile(u_prev, (N, 1))
        return np.concatenate([self.last_solution[1:], self.last_solution[-1:]])

    def _initial_hidden_state(self):
        init = ROLLOUT._init
        if init is None:                                # no telemetry yet: truck at rest, PID in ground mode
            init = (0.0, 0.0, True, False, [1500.0] * 5, 0.0)
        err_sum, _, running, flipped, prev, ref_now = init
        pid0 = np.array([err_sum, 1.0 if running else 0.0, 1.0 if flipped else 0.0, ref_now])
        hist0 = np.array([1500.0] + list(prev), dtype=np.float64)     # [P_j (recomputed), P_{j-1} .. P_{j-5}]
        return pid0, hist0, float(ref_now)

    def solve(self, state, goal_x, u_prev, eps=None):
        """u = [pitch reference (deg), throttle (us)]; u_prev = the last command sent."""
        p, cfg, fw, ab = self.p, self.cfg, self.fw, self.ab
        K, N, dt = self.K, int(cfg.N), float(cfg.dt)
        lam = float(self.LAM)
        lo = np.array([float(p.u_min), ab.pwm_min])
        hi = np.array([float(p.u_max), ab.pwm_max])
        sigma = np.array([float(self.SIGMA), ab.SIGMA_PWM])
        u_prev = np.asarray(u_prev, dtype=np.float64).reshape(2)
        goal_x = float(goal_x)

        s0 = np.asarray(state, dtype=np.float64).reshape(-1)

        U_nom = self._warm_start(N, u_prev)                     # (N, 2)
        if eps is None:
            eps = sigma * self.rng.standard_normal((K, N, 2))
        U = np.clip(U_nom[None] + eps, lo, hi)
        eps = U - U_nom[None]

        # ---- rollouts, one step at a time for all K samples
        pid0, hist0, ref_now = self._initial_hidden_state()
        S = np.tile(s0[:4], (K, 1))
        Q = np.tile(pid0, (K, 1))
        H = np.tile(hist0, (K, 1))
        u_hold, p_hold, cost = np.zeros(K), np.zeros(K), np.zeros(K)
        traj, pwm_log = np.empty((K, N + 1, 4)), np.empty((K, N))
        traj[:, 0] = S
        latency, rk4 = int(ROLLOUT.latency_steps), self.integrator == "rk4"

        for n in range(N):
            _begin_step(n, U, S, Q, H, u_hold, p_hold, cost, pwm_log, goal_x, ref_now, u_prev[1], latency,
                        ab.v_cruise, ab.a_brake, ab.q_wheelie,
                        fw.kp, fw.ki, fw.kd, fw.out_lim, fw.sp_ground_deg, fw.flip_deg, fw.rearm_deg, fw.dt)
            gv, gw = self._gp_residual(S, H[:, 0])
            _end_step(n, S, Q, H, gv, gw, self.rls_parameters, DRIVE_C, rk4, dt, traj)

        J = np.nan_to_num(cost, nan=1e12, posinf=1e12, neginf=1e12)

        # ---- MPPI update
        # mode commit: drive or wheelie by total weight, then average only rollouts of that mode
        wb = U[:, 0, 0] <= -27.5                            # rollouts whose next command is a wheelie
        rho = J.min()
        w = np.exp(-(J - rho) / lam)
        mode = w[wb].sum() > w[~wb].sum()
        if self.hold > 0:                                   # keep the wheelie we started, unless the nose is past -65
            self.hold -= 1
            if np.degrees(s0[2]) > -65.0: mode = True
            else: self.hold = 0
        elif mode and not self.mode:
            self.hold = self.HOLD
        self.mode = mode
        sel = wb == mode
        if not sel.any(): sel[:] = True
        w = np.where(sel, np.exp(-(J - J[sel].min()) / lam), 0.0)


        du = np.einsum("k,knj->nj", w, eps) / (w.sum() + 1e-8)
        U_opt = np.clip(U_nom + du, lo, hi)

        self.last_solution = U_opt
        self.last_costs = J

        # ---- what MPPI expects (for the plot): weighted mean of the sampled trajectories
        wn = w / w.sum()
        mean_traj = np.einsum("k,knj->nj", wn, traj)
        refs = [_valid_reference(u) for u in U_opt[:, 0]]
        self.last_prediction = {
            "t": dt * np.arange(N + 1),
            "x": mean_traj[:, 0],
            "v": mean_traj[:, 1],
            "theta_deg": np.degrees(mean_traj[:, 2]),
            "omega": mean_traj[:, 3],
            "ref_pid_deg": np.array(([ref_now] + refs[:-1]) if latency else refs),
            "pwm": wn @ pwm_log,
            "throttle": U_opt[:, 1].copy(),
        }

        return U_opt[0].copy(), {"success": True, "cost": float(rho),
                                 "best_theta_N_deg": float(np.degrees(mean_traj[-1, 2]))}