
from dataclasses import dataclass
import json, math, os
import numpy as np
import torch

NV, NW = 8, 7
NAMES_V = ["u2p", "v_on2", "on2", "off2", "v_off2", "on2_cos_minus_1", "on2_sin", "launch_on2_off5"]
NAMES_W = ["sin", "cos", "omega", "u1p", "v_on1", "u1p_cos", "vdot_cos"]
U_POW = 1.4142
THETA_REST = -0.016429          # rad, truck sitting on its wheels
_HERE = os.path.dirname(os.path.abspath(__file__))


@dataclass
class FirmwareConfig:
    dt: float = 0.02            # ESP32 PID period (s)
    kp: float = 3.75
    ki: float = 3.75
    kd: float = 0.5
    out_lim: float = 500.0
    sp_ground_deg: float = -2.0
    flip_deg: float = -80.0
    rearm_deg: float = 20.0


# ------------------------------------------------------------------ parameters
def nominal_rls_parameters(path: str | None = None) -> np.ndarray:
    """15 parameters identified by this RLS on all 20 logged runs (recording order, lambda = 1)."""
    d = json.load(open(path or os.path.join(_HERE, "rls_truck_params.json")))
    return np.array(d["a"], dtype=float)


def nominal_rls_covariance(path: str | None = None) -> np.ndarray:
    d = json.load(open(path or os.path.join(_HERE, "rls_truck_params.json")))
    return np.array(d["P"], dtype=float)


# ------------------------------------------------------------------ reference mapping (same as the node publishes)
def valid_reference(u):
    """Sampled control (deg) -> reference the firmware will get: > -27.5 -> 0 (ground), else clip to [-62, -55]."""
    if isinstance(u, torch.Tensor):
        return torch.where(u > -27.5, torch.zeros_like(u), u.clamp(-62.0, -55.0))
    return 0.0 if u > -27.5 else float(min(max(u, -62.0), -57.5))


# ------------------------------------------------------------------ firmware PID copies
class FirmwarePID:
    """Scalar copy of pitch_pid.ino. Call step() for EVERY /car/telemetry sample while the PID runs;
    its return value should equal the telemetry PWM (within 1 us)."""
    def __init__(self, c: FirmwareConfig = FirmwareConfig()):
        self.c = c
        self.reset()

    def reset(self):
        self.running, self.err_sum, self.last_err, self.last_ms, self.flipped, self.pwm = False, 0.0, 0.0, None, False, 1500

    def state(self):
        return (self.err_sum, self.last_err, self.running, self.flipped)

    def step(self, pitch_deg: float, now_ms: float, pitch_rate_rad_s: float, ref_deg: float) -> int:
        c = self.c
        if pitch_deg < c.flip_deg or abs(pitch_deg) > 90.0:
            self.flipped, self.running, self.err_sum, self.pwm = True, False, 0.0, 1500
        elif self.flipped and abs(pitch_deg) < c.rearm_deg:
            self.flipped = False
        if self.flipped:
            return 1500
        err = pitch_deg - ref_deg
        if not self.running:
            self.last_err, self.last_ms, self.running = err, now_ms, True
            return self.pwm
        dt = (now_ms - self.last_ms) / 1000.0
        if dt > 0 and ref_deg > c.sp_ground_deg:
            self.err_sum, self.pwm = 0.0, 1500
        elif dt > 0:
            pd = c.kp * err + c.kd * math.degrees(pitch_rate_rad_s)
            cand = pd + c.ki * (self.err_sum + err * dt)
            if (cand < c.out_lim or err < 0.0) and (cand > -c.out_lim or err > 0.0):
                self.err_sum += err * dt
            self.pwm = max(1000, min(2000, int(1500 + max(-c.out_lim, min(c.out_lim, pd + c.ki * self.err_sum)))))
        self.last_err, self.last_ms = err, now_ms
        return self.pwm


def pid_step_torch(pid: dict, theta, omega, ref_deg, c: FirmwareConfig):
    """Batched pitch_pid.ino step (fixed dt). pid = {err_sum, last_err, running, flipped}."""
    thd, rd = torch.rad2deg(theta), torch.rad2deg(omega)
    flipped = pid["flipped"] & ~(thd.abs() < c.rearm_deg)
    trip = (thd < c.flip_deg) | (thd.abs() > 90.0)
    running = pid["running"] & ~trip & ~flipped
    flipped = flipped | trip
    e = thd - ref_deg
    pd = c.kp * e + c.kd * rd
    cand = pd + c.ki * (pid["err_sum"] + e * c.dt)
    ok = ((cand < c.out_lim) | (e < 0)) & ((cand > -c.out_lim) | (e > 0))
    es_new = torch.where(ok, pid["err_sum"] + e * c.dt, pid["err_sum"])
    out = torch.clamp(pd + c.ki * es_new, -c.out_lim, c.out_lim)
    pwm_c = torch.clamp(torch.trunc(1500.0 + out), 1000.0, 2000.0)
    compute = running & ~(ref_deg > c.sp_ground_deg) & ~flipped
    pwm = torch.where(compute, pwm_c, torch.full_like(pwm_c, 1500.0))
    return pwm, {"err_sum": torch.where(compute, es_new, torch.zeros_like(es_new)), "last_err": e,
                 "running": ~flipped, "flipped": flipped}


# ------------------------------------------------------------------ hidden per-rollout state for mppi.py
class RolloutContext:
    def __init__(self, calls_per_step: int = 4, latency_steps: int = 1, c: FirmwareConfig = FirmwareConfig()):
        self.calls_per_step = calls_per_step      # 4 for mppi.py's "rk4", 1 for "euler"
        self.latency_steps = latency_steps        # steps the current reference keeps acting (0 or 1)
        self.c = c
        self._init = None                         # (err_sum, last_err, running, flipped, pwm_prev[5], ref_now)
        self._fresh = True
        self._K = None

    def set_initial(self, pid_state, pwm_hist, ref_now_deg: float):
        """pid_state: FirmwarePID.state() BEFORE the latest telemetry sample; pwm_hist: [P_k, P_k-1, ..., P_k-5]
        (latest first); ref_now_deg: the reference the ESP32 is using now (telemetry field 6)."""
        es, le, run, fl = pid_state
        self._init = (float(es), float(le), bool(run), bool(fl), [float(x) for x in pwm_hist[1:6]], float(ref_now_deg))
        self._fresh = True


    def _start(self, like: torch.Tensor):
        K, dev, dt = like.shape[0], like.device, like.dtype
        if self._init is None:                    # no telemetry yet: truck at rest, PID in ground mode
            self._init = (0.0, 0.0, True, False, [1500.0] * 5, 0.0)
        es, le, run, fl, prev, ref_now = self._init
        self._pid = {"err_sum": torch.full((K,), es, device=dev, dtype=dt), "last_err": torch.full((K,), le, device=dev, dtype=dt),
                     "running": torch.full((K,), run, device=dev), "flipped": torch.full((K,), fl, device=dev)}
        self._buf = torch.tensor(prev, device=dev, dtype=dt).repeat(K, 1)     # P_{j-1} .. P_{j-5}
        self._ref_now = torch.full((K,), ref_now, device=dev, dtype=dt)
        self._u_hold = None
        self._pwm = None
        self._call, self._K, self._fresh = 0, K, False


    def pwm_history(self, s: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """Called once per dynamics evaluation; returns [K,6] = P_j, P_{j-1}, ..., P_{j-5} for the current step."""
        if self._fresh or self._K != s.shape[0]:
            self._start(s)
        stage = self._call % self.calls_per_step
        if stage == 0:
            step = self._call // self.calls_per_step
            if step > 0:
                self._buf = torch.cat([self._pwm[:, None], self._buf[:, :-1]], dim=1)
            u_ref = valid_reference(u.to(s.dtype))
            if self.latency_steps == 0:
                ref = u_ref
            else:
                ref = self._ref_now if step == 0 else self._u_hold
            self._u_hold = u_ref
            self._pwm, self._pid = pid_step_torch(self._pid, s[:, 2], s[:, 3], ref, self.c)
        self._call += 1
        return torch.cat([self._pwm[:, None], self._buf], dim=1)


ROLLOUT = RolloutContext()


# ------------------------------------------------------------------ dynamics with mppi.py's signature
def rls_dynamics_torch(state: torch.Tensor, u: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """d/dt [x, v, theta, omega] for a batch; u = sampled pitch reference (deg) of this step."""
    h = ROLLOUT.pwm_history(state, u)
    v = state[..., 1].clamp(min=0.0)
    theta = state[..., 2]
    omega = state[..., 3]
    s, c = torch.sin(theta), torch.cos(theta)

    on1 = (h[:, 1] > 1500.0).to(state.dtype)
    on2 = (h[:, 2] > 1500.0).to(state.dtype)
    on5 = (h[:, 5] > 1500.0).to(state.dtype)
    u2 = torch.clamp((h[:, 2] - 1500.0) / 200.0, min=0.0) ** U_POW
    u1 = torch.clamp((h[:, 1] - 1500.0) / 250.0, min=0.0)

    v_dot = (a[0] * u2 
            + a[1] * v * on2 
            + a[2] * on2 
            + a[3] * (1.0 - on2) 
            + a[4] * v * (1.0 - on2)
            + a[5] * on2 * (c - 1.0) 
            + a[6] * on2 * s 
            + a[7] * on2 * (1.0 - on5))

    v_dot = torch.where((state[..., 1] <= 0.0) & (v_dot < 0.0), torch.zeros_like(v_dot), v_dot)   # no reversing

    omega_dot = (a[8] * s 
                + a[9] * c + a[10] * omega 
                + a[11] * u1 
                + a[12] * v * on1 
                + a[13] * u1 * c 
                + a[14] * v_dot * c)

    on_ground = (theta >= THETA_REST) & (omega_dot > 0.0)
    omega_dot = torch.where(on_ground, torch.zeros_like(omega_dot), omega_dot)

    return torch.stack([v, v_dot, omega, omega_dot], dim=-1)


# ------------------------------------------------------------------ RLS update (same method as the simulation)
def _phi_v(theta, v, h):
    u2 = max(0.0, (h[2] - 1500.0) / 200.0)
    on2 = float(h[2] > 1500.0)
    on5 = float(h[5] > 1500.0)
    phi_v = np.array([u2 ** U_POW, 
                        v * on2, 
                        on2, 
                        1.0 - on2, 
                        v * (1.0 - on2), 
                        on2 * (math.cos(theta) - 1.0),
                        on2 * math.sin(theta), 
                        on2 * (1.0 - on5)])

    return phi_v


def _phi_w(theta, omega, v, v_dot, h):
    u1 = max(0.0, (h[1] - 1500.0) / 250.0)
    on1 = float(h[1] > 1500.0)
    c = math.cos(theta)
    phi_w = np.array([math.sin(theta), 
                        c, 
                        omega, 
                        u1, 
                        v * on1, 
                        u1 * c, 
                        v_dot * c])

    return phi_w


def rls_update(state_prev, pwm_hist, state_next, dt, a, P, forgetting_factor=0.999,
               sigma_v_dot=2.0, sigma_omega_dot=5.0, v_dot_meas=None):
    """One joint RLS step (offline identification; online use is not recommended yet).
    pwm_hist[j] = PWM j samples before state_prev's sample; v_dot_meas = smoothed speed derivative."""
    _, v0, th0, w0 = (float(x) for x in state_prev)
    _, v1, th1, w1 = (float(x) for x in state_next)
    vd = (v1 - v0) / dt if v_dot_meas is None else float(v_dot_meas)
    y = np.array([vd, (w1 - w0) / dt])
    H = np.zeros((2, NV + NW))
    H[0, :NV] = _phi_v(th0, v0, pwm_hist)
    H[1, NV:] = _phi_w(th0, w0, v0, vd, pwm_hist)
    R = np.diag([sigma_v_dot ** 2, sigma_omega_dot ** 2])
    if not ((-1.3 < th0 < -0.06) and th1 < -0.06):
        H, y, R = H[:1], y[:1], R[:1, :1]
    y_hat = H @ a
    err = y - y_hat
    Pp = P / forgetting_factor
    S = H @ Pp @ H.T + R
    if np.linalg.cond(S) > 1e12:
        return a, P, {"skipped": True}
    K = Pp @ H.T @ np.linalg.inv(S)
    a = a + K @ err
    I = np.eye(a.size)
    P = (I - K @ H) @ Pp @ (I - K @ H).T + K @ R @ K.T

    return a, 0.5 * (P + P.T), {"skipped": False, "v_dot_error": float(err[0]),
                                "omega_dot_error": float(err[1]) if len(err) > 1 else float("nan")}