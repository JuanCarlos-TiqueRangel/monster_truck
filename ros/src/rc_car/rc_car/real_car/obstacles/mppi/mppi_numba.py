#!/usr/bin/env python3
"""MPPI for the real truck: drive from A to B over the obstacle, with or without a wheelie.

The rollouts run on the CPU (numba, parallel over the K samples) and the GP runs on the GPU, once per
horizon step for all samples. One horizon step has three parts:
    begin_step    the ESP32: the command it applies (one step late) and the PWM it sends to the ESC
                  (drive mode: MPPI's throttle; wheelie mode: its pitch PID, copied here)
    gp_residual   the GP's correction of the two RLS, for all K rollouts at once
    end_step      one RK4 step of the two RLS + GP
After the rollouts, stage_cost scores every rollout at every step (numpy, weights from params_mppi).

Each rollout is a plan, not independent noise per step:
    throttle      one value per step, used in drive mode, Gaussian around the last plan
    wheelie       one window [start, end) of the horizon in wheelie mode (empty: no wheelie), with one
                  reference held over the whole window
So "start a wheelie in 0.3 s and keep it" is one sample, and the model decides between a wheelie now,
later or never. A wheelie that starts lasts at least HOLD + 1 commands, in the rollouts and on the truck.
"""
import math
from collections import namedtuple
import numpy as np
import torch
from numba import njit, prange

from params_mppi import MPPIConfig, ABConfig
from rls import ROLLOUT, FirmwareConfig, THETA_REST, TH_C, TH_W, REF_BAND

REF_LO = REF_BAND[0]                # deg: wheelie references the firmware gets (same band as rls.valid_reference)
REF_HI = REF_BAND[1]
DRIVE_BAND_MIN = -10.0              # deg: firmware drive band is -10..+10 (the ESC gets MPPI's throttle)
RELEASE_DEG = -65.0                 # deg: nose up past this, a wheelie may end before its HOLD
CRASH_COST = 1000.0                 # per step after the firmware cut (pitch past -80 or beyond 90 deg)

# the firmware settings the numba kernels read by name
Firmware = namedtuple("Firmware", ["kp", "ki", "kd", "out_lim", "sp_ground", "flip_deg", "rearm_deg", "dt"])


# ============================================================
# ESP32 COPY (one sample, one rollout)
# ============================================================

@njit(cache=True, inline="always")
def pid_step(err_sum, running, flipped, theta, omega, ref, kp, ki, kd, out_lim, sp_ground, flip_deg, rearm_deg, dt):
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
    if ok:
        es_new = err_sum + e * dt
    else:
        es_new = err_sum

    out = min(max(pd + ki * es_new, -out_lim), out_lim)
    pwm_c = min(max(np.trunc(1500.0 + out), 1000.0), 2000.0)

    compute = running and (ref <= sp_ground) and (not flipped)
    if compute:
        pwm = pwm_c
        err_sum = es_new
    else:
        pwm = 1500.0
        err_sum = 0.0
    running = not flipped
    return pwm, err_sum, running, flipped


@njit(cache=True, inline="always")
def firmware_step(err_sum, running, flipped, theta, omega, ref, throttle, fw):
    """One ESP32 sample: the PWM it sends to the ESC. Drive band: MPPI's throttle; wheelie band: the pitch
    PID; after a flip (pitch past flip_deg or beyond 90 deg): neutral."""
    pwm, err_sum, running, flipped = pid_step(err_sum, running, flipped, theta, omega, ref, fw.kp, fw.ki, fw.kd,
                                              fw.out_lim, fw.sp_ground, fw.flip_deg, fw.rearm_deg, fw.dt)
    drive = ref >= DRIVE_BAND_MIN and not flipped
    wheelie = ref < DRIVE_BAND_MIN and not flipped
    if drive:
        pwm = throttle
    return pwm, err_sum, running, flipped, wheelie


@njit(cache=True, inline="always")
def valid_reference(u):
    """sampled control (deg) -> reference the firmware will get: > -27.5 -> 0 (ground), else clip to REF_BAND"""
    if u > -27.5:
        ref = 0.0
    else:
        ref = min(max(u, REF_LO), REF_HI)
    return ref


# ============================================================
# MODEL: TWO RLS (same as rls.accel_torch) + GP RESIDUAL
# ============================================================

@njit(cache=True, inline="always")
def two_rls(v, theta, omega, h1, h2, h5, a):
    """(v_dot, omega_dot): wheelie RLS and flat RLS blended by the pitch gate; a = 24 coefficients
    [wheelie_v 0-5, wheelie_w 6-13, flat_v 14-18, flat_w 19-23], h_j = PWM j samples back."""
    s = math.sin(theta)
    c = math.cos(theta)
    u1 = (h1 - 1500.0) / 500.0
    u2 = (h2 - 1500.0) / 500.0
    u5 = (h5 - 1500.0) / 500.0
    g = 1.0 / (1.0 + math.exp((theta - TH_C) / TH_W))       # 1 nose up (wheelie), 0 on four wheels

    v_dot_wheelie = a[0] * u2 + a[1] * u5 + a[2] * v + a[3] + a[4] * (c - 1.0) + a[5] * s
    v_dot_flat = a[14] * u5 + a[15] * u5 ** 2 + a[16] * u5 ** 3 + a[17] * v + a[18]
    v_dot = g * v_dot_wheelie + (1.0 - g) * v_dot_flat

    omega_dot_wheelie = (a[6] * s
                         + a[7] * c
                         + a[8] * omega
                         + a[9] * u2
                         + a[10] * u2 ** 2
                         + a[11] * v
                         + a[12] * u2 * c
                         + a[13] * v_dot * c)
    omega_dot_flat = a[19] + a[20] * theta + a[21] * omega + a[22] * u1 + a[23] * u1 ** 3
    omega_dot = g * omega_dot_wheelie + (1.0 - g) * omega_dot_flat
    return v_dot, omega_dot


@njit(cache=True, inline="always")
def deriv(s, h, a, gv, gw):
    """d/dt (x, v, theta, omega): the two RLS + the GP residual (gv = gw = 0 without a GP)."""
    v_dot, omega_dot = two_rls(s[1], s[2], s[3], h[1], h[2], h[5], a)
    x_dot = (s[1], v_dot + gv, s[3], omega_dot + gw)
    return x_dot


@njit(cache=True, inline="always")
def add(s, k, dt):
    """s + dt * k for the 4-state tuple."""
    out = (s[0] + dt * k[0], s[1] + dt * k[1], s[2] + dt * k[2], s[3] + dt * k[3])
    return out


@njit(cache=True)
def step_model(s, h, a, gv, gw, rk4, dt):
    """One 20 ms step, s = (x, v, theta, omega), h = [P_j .. P_j-5] held over the step: RK4 or Euler."""
    if rk4:
        k1 = deriv(s, h, a, gv, gw)
        k2 = deriv(add(s, k1, 0.5 * dt), h, a, gv, gw)
        k3 = deriv(add(s, k2, 0.5 * dt), h, a, gv, gw)
        k4 = deriv(add(s, k3, dt), h, a, gv, gw)
        slope = add(add(k1, k4, 1.0), add(k2, k3, 1.0), 2.0)       # k1 + 2 k2 + 2 k3 + k4
        s_next = add(s, slope, dt / 6.0)
    else:
        s_next = add(s, deriv(s, h, a, gv, gw), dt)
    return s_next


# ============================================================
# ONE HORIZON STEP FOR ALL K ROLLOUTS (two halves: the GP is evaluated between them)
# ============================================================
# S = [x, v, theta, omega]   H = [P_j, P_j-1, ..., P_j-5]   R, P = reference and throttle the ESP32 applies

@njit(cache=True, parallel=True)
def begin_step(n, R, P, S, H, err_sum, running, flipped, wheelie_log, pwm_log, fw):
    """The ESP32 at step n: shift the PWM history, apply command n and work out the PWM of the step."""
    for k in prange(S.shape[0]):
        if n > 0:                                # PWM history: P_j-1 .. P_j-5
            for j in range(5, 0, -1):
                H[k, j] = H[k, j - 1]
        pwm, es, run, flip, wheelie = firmware_step(err_sum[k], running[k], flipped[k], S[k, 2], S[k, 3],
                                                    R[k, n], P[k, n], fw)
        H[k, 0] = pwm
        err_sum[k] = es
        running[k] = run
        flipped[k] = flip
        wheelie_log[k, n] = wheelie
        pwm_log[k, n] = pwm


@njit(cache=True, parallel=True)
def end_step(n, S, H, gv, gw, a, rk4, dt, traj):
    """One step of the two RLS (+ GP) for every rollout."""
    for k in prange(S.shape[0]):
        s = (S[k, 0], S[k, 1], S[k, 2], S[k, 3])
        x, v, th, w = step_model(s, H[k], a, gv[k], gw[k], rk4, dt)
        S[k, 0] = x
        S[k, 1] = v
        S[k, 2] = th
        S[k, 3] = w
        traj[k, n + 1, 0] = x
        traj[k, n + 1, 1] = v
        traj[k, n + 1, 2] = th
        traj[k, n + 1, 3] = w


# ============================================================
# CONTROLLER
# ============================================================

class MPPINumba:
    K = MPPIConfig.K            # number of sampled plans
    LAM = MPPIConfig.LAM        # temperature of the weights
    HOLD = ABConfig.HOLD        # a wheelie that starts lasts at least HOLD + 1 commands

    def __init__(self, p, cfg, rls_parameters, gp=None, device=None, fast=True, integrator="rk4", dtype=None,
                 live_plot=False, seed=None):
        """device, fast, dtype and live_plot are not used (kept for the node's call)."""
        self.p = p
        self.cfg = cfg
        self.set_gp(gp)                    # your SVGPRegressor (or None): residual of the two RLS
        self.integrator = str(integrator).lower()
        self.rls_parameters = np.asarray(rls_parameters, dtype=np.float64).copy()
        self.rng = np.random.default_rng(seed)
        self.ab = ABConfig()
        f = FirmwareConfig()
        self.fw = Firmware(f.kp, f.ki, f.kd, f.out_lim, f.sp_ground_deg, f.flip_deg, f.rearm_deg, f.dt)

        self.last_solution = None          # (N, 2) [reference, throttle] of the last solve: warm start
        self.mode = False                  # in a wheelie after the last solve
        self.hold = 0                      # commands the current wheelie must still last
        self.last_costs = None
        self.last_prediction = None

        # compile once now, so the first control step is not slow
        self.solve(np.array([0.0, 0.0, THETA_REST, 0.0]), self.ab.goal_x, np.array([0.0, 1500.0]))
        self.last_solution = None
        self.mode = False
        self.hold = 0


    def set_rls_parameters(self, parameters):
        self.rls_parameters[:] = np.asarray(parameters, dtype=np.float64)


    # ========================================================
    # COST
    # ========================================================

    def stage_cost(self, s, throttle, throttle_prev, wheelie, goal_x):
        """Cost of every rollout at every step, on the state the step ends in. All (K, N):
        s = states (K, N, 4), throttle = drive command the ESP32 applies (us), wheelie = step driven by the PID.
        Weights: MPPIConfig (q_x, q_v, q_theta, q_omega, r_du), ABConfig (task, q_wheelie), WheelieParams (pitch limits)."""
        cfg = self.cfg
        p = self.p
        ab = self.ab
        x = s[..., 0]
        v = s[..., 1]
        theta = s[..., 2]
        omega = s[..., 3]
        theta_deg = np.degrees(theta)
        drive = np.logical_not(wheelie)                     # steps where MPPI's throttle reaches the ESC

        v_ref = np.minimum(ab.v_cruise, np.sqrt(2.0 * ab.a_brake * np.maximum(goal_x - x, 0.0)))   # cruise, then brake to stop at B
        crashed = np.maximum.accumulate((theta_deg < self.fw.flip_deg) | (np.abs(theta_deg) > 90.0), axis=-1)

        e_x = x - goal_x                                    # distance to B
        e_v = v - v_ref                                     # speed error
        e_up = np.maximum(np.degrees(p.theta_min) - theta_deg, 0.0)      # deg past the nose-up limit
        e_down = np.maximum(theta_deg - np.degrees(p.theta_max), 0.0)    # deg past the nose-down limit
        d_u = (throttle - throttle_prev) / 500.0            # throttle change since the last step (full range = 1)

        cost_goal = cfg.q_x * e_x ** 2
        cost_speed = cfg.q_v * e_v ** 2
        cost_pitch_deg = cfg.q_theta * (e_up ** 2 + e_down ** 2)
        cost_pitch_rate = cfg.q_omega * omega ** 2
        cost_smooth = cfg.r_du * d_u ** 2 * drive           # the throttle only acts in drive mode
        cost_wheelie = ab.q_wheelie * wheelie
        cost_crash = CRASH_COST * crashed                   # every step after the firmware cut

        cost = (cost_goal
                #+ cost_speed
                + cost_pitch_deg
                #+ cost_pitch_rate
                + cost_smooth
                #+ cost_wheelie
                #+ cost_crash
                )
        return cost


    # ========================================================
    # GP
    # ========================================================

    def set_gp(self, gp):
        """Your GP's mean as a CUDA graph (same numbers as predict_torch_fast, Matern 3/2): one replay per horizon step.
        Input and output go through fixed pinned buffers, so a step allocates nothing."""
        self.gp = gp
        self.graph = None
        if gp is None or not gp.ready or "cuda" not in str(gp.device):
            return

        fc = gp.fast_cache
        channels = fc["channels"]
        il_list = []
        z_list = []
        sa_list = []
        c0_list = []
        for i in range(len(channels)):
            ch = channels[i]
            il_list.append(ch["inverse_lengthscale"])
            z_list.append(ch["Z"])
            sa_list.append(ch["alpha"] * ch["outputscale"] * fc["y_std"][i])
            c0_list.append(fc["y_mean"][i] + fc["y_std"][i] * ch["prior_mean"])
        il = torch.stack(il_list)                          # outputs x inputs
        Zs = torch.stack(z_list) * il[:, None, :]          # inducing points / lengthscales
        z2 = (Zs * Zs).sum(-1)
        sa = torch.stack(sa_list)
        c0 = torch.stack(c0_list)

        def mean(X):                                       # distances from one small matmul
            Xs = ((X - fc["x_mean"]) / fc["x_std"])[None] * il[:, None, :]
            r2 = (Xs * Xs).sum(-1)[:, :, None] + z2[:, None, :] - 2 * Xs @ Zs.transpose(1, 2)
            r2 = r2.clamp_min(0)
            s = 1.7320508075688772 * torch.sqrt(r2 + 1e-12)
            kernel = (1 + s) * torch.exp(-s)
            y = c0[:, None] + torch.bmm(kernel, sa[:, :, None])[..., 0]
            y = y.T
            return y

        self.X_pin = torch.zeros(self.K, 5, dtype=torch.float32).pin_memory()     # [x, v, theta, omega, pwm]
        self.Y_pin = torch.zeros(self.K, 2, dtype=torch.float32).pin_memory()     # [v_dot, omega_dot] residual
        self.X_host = self.X_pin.numpy()                                          # numpy views of the same memory
        self.Y_host = self.Y_pin.numpy()
        self.X_gpu = torch.zeros(self.K, 5, device=gp.device, dtype=gp.cfg.dtype)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for i in range(3):                             # warm-up before recording
                mean(self.X_gpu)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            Y = mean(self.X_gpu)
            self.Y_gpu = Y.contiguous()


    def gp_residual(self, S, pwm):
        """Your gp.predict_torch_fast for all K samples at once: input [x, v, theta, omega, pwm]."""
        if self.gp is None or not self.gp.ready:
            gv = np.zeros(S.shape[0])
            gw = np.zeros(S.shape[0])
            return gv, gw
        if self.graph is None:
            X = torch.from_numpy(np.column_stack([S, pwm]).astype(np.float32))
            r = self.gp.predict_torch_fast(X).numpy()
        else:
            self.X_host[:, :4] = S
            self.X_host[:, 4] = pwm
            self.X_gpu.copy_(self.X_pin, non_blocking=True)
            self.graph.replay()
            self.Y_pin.copy_(self.Y_gpu, non_blocking=True)
            torch.cuda.current_stream().synchronize()
            r = self.Y_host
        gv = r[:, 0].astype(np.float64)
        gw = r[:, 1].astype(np.float64)
        return gv, gw


    # ========================================================
    # PLANS AND ROLLOUTS
    # ========================================================

    def sample_plans(self, N, in_wheelie, u_prev):
        """K plans for the next N commands. Returns (K, N) arrays: wheelie (bool), reference (deg),
        throttle (us), and the throttle plan they are sampled around (N,)."""
        K = self.K
        ab = self.ab
        if in_wheelie:                                   # the wheelie goes on until `end`, at least `hold` more
            start = np.zeros(K, dtype=np.int64)
            end = self.rng.integers(self.hold, N + 1, size=K)
        else:                                            # a wheelie may start at `start` (N: none this horizon)
            start = self.rng.integers(0, N + 1, size=K)
            length = self.rng.integers(self.HOLD + 1, N + 1, size=K)
            end = np.minimum(start + length, N)
        ref = self.rng.uniform(REF_LO, REF_HI, size=K)

        step = np.arange(N)
        wheelie = (step[None, :] >= start[:, None]) & (step[None, :] < end[:, None])
        reference = np.where(wheelie, ref[:, None], 0.0)

        if self.last_solution is None:                   # throttle: Gaussian around the last plan, shifted
            nominal = np.full(N, float(u_prev[1]))
        else:
            nominal = np.concatenate([self.last_solution[1:, 1], self.last_solution[-1:, 1]])
        noise = ab.SIGMA_PWM * self.rng.standard_normal((K, N))
        throttle = np.clip(nominal[None, :] + noise, ab.pwm_min, ab.pwm_max)
        return wheelie, reference, throttle, nominal


    def applied(self, command, now, latency):
        """What the ESP32 applies at each rollout step: the value it has now for the first `latency` steps,
        then the commands, `latency` steps late."""
        K, N = command.shape
        out = np.empty((K, N))
        out[:, :latency] = now
        out[:, latency:] = command[:, :N - latency]
        return out


    def initial_hidden_state(self):
        """PID copy (err_sum, running, flipped) and PWM history [P_j (recomputed), P_j-1 .. P_j-5] from ROLLOUT."""
        init = ROLLOUT.init_state
        if init is None:                                # no telemetry yet: truck at rest, PID in ground mode
            init = (0.0, 0.0, True, False, [1500.0] * 5, 0.0)
        pid0 = (float(init[0]), bool(init[2]), bool(init[3]))
        hist0 = np.array([1500.0] + list(init[4]), dtype=np.float64)
        return pid0, hist0


    def reference_now(self):
        """The reference the ESP32 is using now (telemetry), 0 before the first sample."""
        init = ROLLOUT.init_state
        ref = 0.0
        if init is not None:
            ref = float(init[5])
        return ref


    def rollout(self, s0, R, P):
        """All K plans through the ESP32 copy and the model; R, P = reference and throttle the ESP32 applies
        at each step (latency included). Returns traj (K, N+1, 4), pwm_log (K, N), wheelie_log (K, N)."""
        K, N = R.shape
        pid0, hist0 = self.initial_hidden_state()
        S = np.tile(s0[:4], (K, 1))
        H = np.tile(hist0, (K, 1))
        err_sum = np.full(K, pid0[0])
        running = np.full(K, pid0[1])
        flipped = np.full(K, pid0[2])
        traj = np.empty((K, N + 1, 4))
        pwm_log = np.empty((K, N))
        wheelie_log = np.zeros((K, N), dtype=np.bool_)
        traj[:, 0] = S
        rk4 = self.integrator == "rk4"
        dt = float(self.cfg.dt)

        for n in range(N):
            begin_step(n, R, P, S, H, err_sum, running, flipped, wheelie_log, pwm_log, self.fw)
            gv, gw = self.gp_residual(S, H[:, 0])
            end_step(n, S, H, gv, gw, self.rls_parameters, rk4, dt, traj)
        return traj, pwm_log, wheelie_log


    # ========================================================
    # SOLVE
    # ========================================================

    def solve(self, state, goal_x, u_prev):
        """u = [pitch reference (deg), throttle (us)]; u_prev = the last command sent."""
        N = int(self.cfg.N)
        lam = float(self.LAM)
        s0 = np.asarray(state, dtype=np.float64).reshape(-1)
        u_prev = np.asarray(u_prev, dtype=np.float64).reshape(2)
        goal_x = float(goal_x)

        in_wheelie = valid_reference(u_prev[0]) < DRIVE_BAND_MIN
        if in_wheelie and math.degrees(s0[2]) < RELEASE_DEG:      # nose past -65: the wheelie may end now
            self.hold = 0

        # ---- plans, what the ESP32 applies (one step late), rollouts, cost
        wheelie, reference, throttle, nominal = self.sample_plans(N, in_wheelie, u_prev)
        latency = int(ROLLOUT.latency_steps)
        R = self.applied(reference, self.reference_now(), latency)
        P = self.applied(throttle, u_prev[1], latency)
        traj, pwm_log, wheelie_log = self.rollout(s0, R, P)

        P_prev = np.concatenate([P[:, :1], P[:, :-1]], axis=1)
        cost = self.stage_cost(traj[:, 1:], P, P_prev, wheelie_log, goal_x).sum(axis=1)
        cost = np.nan_to_num(cost, nan=1e12, posinf=1e12, neginf=1e12)

        # ---- weights, the decision for the next command, the new throttle plan
        w = np.exp(-(cost - cost.min()) / lam)
        now = wheelie[:, 0]
        mode = bool(w[now].sum() > w[~now].sum())
        ref0 = 0.0
        if mode:
            ref0 = float((w[now] * reference[now, 0]).sum() / w[now].sum())

        W = w[:, None] * ~wheelie                          # throttle: average of the plans driving at that step
        num = (W * throttle).sum(axis=0)
        den = W.sum(axis=0)
        plan_throttle = nominal.copy()
        np.divide(num, den, out=plan_throttle, where=den > 0.0)

        if mode and not self.mode:                         # a wheelie starts now: it lasts HOLD more commands
            self.hold = self.HOLD
        elif mode:
            self.hold = max(self.hold - 1, 0)
        else:
            self.hold = 0
        self.mode = mode

        best = int(np.argmax(w))
        self.last_solution = np.column_stack([reference[best], plan_throttle])
        self.last_costs = cost

        # ---- what MPPI expects (for the plot): weighted mean of the trajectories, the best plan's references
        wn = w / w.sum()
        mean_traj = np.einsum("k,knj->nj", wn, traj)
        self.last_prediction = {
            "t": self.cfg.dt * np.arange(N + 1),
            "x": mean_traj[:, 0],
            "v": mean_traj[:, 1],
            "theta_deg": np.degrees(mean_traj[:, 2]),
            "omega": mean_traj[:, 3],
            "ref_pid_deg": R[best].copy(),
            "pwm": wn @ pwm_log,
            "throttle": plan_throttle.copy(),
        }

        start = np.flatnonzero(wheelie[best])
        wheelie_in = float("nan")
        if len(start):
            wheelie_in = float(start[0] * self.cfg.dt)
        u0 = np.array([ref0, plan_throttle[0]])
        info = {"success": True, "cost": float(cost.min()), "best_theta_N_deg": float(np.degrees(mean_traj[-1, 2])),
                "wheelie_in_s": wheelie_in, "ess": float(1.0 / np.square(wn).sum())}
        return u0, info