from dataclasses import dataclass
import json
import math
import os
import numpy as np
import torch

# Two RLS, one for the wheelie and one for flat ground, no switching terms, blended by a sigmoid gate on the pitch:
#   v_dot     = g * phi_wv . a_wv + (1 - g) * phi_fv . a_fv
#   omega_dot = g * phi_ww . a_ww + (1 - g) * phi_fw . a_fw,     g = 1 / (1 + exp((theta - TH_C) / TH_W))
# theta nose up negative (rad); u_j = (P_k-j - 1500) / 500 with P_k-j the PWM j samples (20 ms each) back.
NAMES = {"wheelie_v": ["u2", "u5", "v", "1", "cos_minus_1", "sin"],
         "wheelie_w": ["sin", "cos", "omega", "u2", "u2^2", "v", "u2_cos", "vdot_cos"],
         "flat_v": ["u5", "u5^2", "u5^3", "v", "1"],
         "flat_w": ["1", "theta", "omega", "u1", "u1^3"]}
ROWS = ["wheelie_v", "wheelie_w", "flat_v", "flat_w"]
OFF = [0, 6, 14, 19, 24]                        # row k = a[OFF[k]:OFF[k + 1]]; 24 coefficients
TH_C = math.radians(-3.0)                       # gate centre: the front tyres leave the floor at -3 deg (bench)
TH_W = math.radians(0.5)                        # gate width
SIGMA = np.array([2.0, 5.0, 2.0, 5.0])          # measurement noise of each row in the update (m/s^2, rad/s^2)
SCALE = np.array([1.14, 25.1, 0.70, 12.3])      # residual scale of each row after the fit (robust): outlier gate
NEG = [[], [2], [3], [1, 2]]                    # must stay negative: wheelie damping, flat drag, flat spring and damping
LAMBDA = 0.999                                  # learning after the fit: forgetting per unit gate weight
GATE = 5.0                                      # learning after the fit: a residual above GATE * SCALE is skipped
THETA_REST = -0.016429                          # rad, truck sitting on its wheels
REF_BAND = (-62.0, -57.5)                       # wheelie references the firmware gets (the node and the rollouts)
DT = 0.02
HERE = os.path.dirname(os.path.abspath(__file__))
PARAMS_FILE = os.path.join(HERE, "two_rls_params.json")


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
    """24 coefficients [wheelie_v, wheelie_w, flat_v, flat_w] (fit_rls.py, lambda 1; update_rls.py after episodes)."""
    if path is None:
        path = PARAMS_FILE
    with open(path) as f:
        d = json.load(f)
    rows = []
    for row in ROWS:
        rows.append(d["a"][row])
    a = np.concatenate(rows)
    return a


def nominal_rls_covariance(path: str | None = None) -> np.ndarray:
    """24 x 24 covariance, block-diagonal (one block per row)."""
    if path is None:
        path = PARAMS_FILE
    with open(path) as f:
        d = json.load(f)
    P = np.zeros((OFF[-1], OFF[-1]))
    for k in range(4):
        i = slice(OFF[k], OFF[k + 1])
        P[i, i] = d["P"][ROWS[k]]
    return P


def save_parameters(a, P, path: str | None = None, **info):
    """a and the diagonal blocks of P per row, plus extra fields (trained_on, a_fit, updated_with)."""
    if path is None:
        path = PARAMS_FILE
    data = {"a": {}, "P": {}, "names": NAMES, "gate_deg": [-3.0, 0.5]}
    for k in range(4):
        i = slice(OFF[k], OFF[k + 1])
        data["a"][ROWS[k]] = a[i].tolist()
        data["P"][ROWS[k]] = P[i, i].tolist()
    data.update(info)
    with open(path, "w") as f:
        json.dump(data, f, indent=1)


# ------------------------------------------------------------------ reference mapping (same as the node publishes)
def valid_reference(u):
    """Sampled control (deg) -> reference the firmware will get: > -27.5 -> 0 (ground), else clip to REF_BAND."""
    if isinstance(u, torch.Tensor):
        ref = torch.where(u > -27.5, torch.zeros_like(u), u.clamp(REF_BAND[0], REF_BAND[1]))
    elif u > -27.5:
        ref = 0.0
    else:
        ref = float(min(max(u, REF_BAND[0]), REF_BAND[1]))
    return ref


# ------------------------------------------------------------------ firmware PID copies
class FirmwarePID:
    """Scalar copy of pitch_pid.ino. Call step() for EVERY /car/telemetry sample while the PID runs;
    its return value should equal the telemetry PWM (within 1 us)."""

    def __init__(self, c: FirmwareConfig = FirmwareConfig()):
        self.c = c
        self.reset()


    def reset(self):
        self.running = False
        self.err_sum = 0.0
        self.last_err = 0.0
        self.last_ms = None
        self.flipped = False
        self.pwm = 1500


    def state(self):
        state = (self.err_sum, self.last_err, self.running, self.flipped)
        return state


    def step(self, pitch_deg: float, now_ms: float, pitch_rate_rad_s: float, ref_deg: float) -> int:
        c = self.c
        if pitch_deg < c.flip_deg or abs(pitch_deg) > 90.0:
            self.flipped = True
            self.running = False
            self.err_sum = 0.0
            self.pwm = 1500
        elif self.flipped and abs(pitch_deg) < c.rearm_deg:
            self.flipped = False
        if self.flipped:
            return 1500

        err = pitch_deg - ref_deg
        if not self.running:
            self.last_err = err
            self.last_ms = now_ms
            self.running = True
            return self.pwm

        dt = (now_ms - self.last_ms) / 1000.0
        if dt > 0 and ref_deg > c.sp_ground_deg:
            self.err_sum = 0.0
            self.pwm = 1500
        elif dt > 0:
            pd = c.kp * err + c.kd * math.degrees(pitch_rate_rad_s)
            cand = pd + c.ki * (self.err_sum + err * dt)
            if (cand < c.out_lim or err < 0.0) and (cand > -c.out_lim or err > 0.0):
                self.err_sum += err * dt
            out = pd + c.ki * self.err_sum
            out = max(-c.out_lim, min(c.out_lim, out))
            self.pwm = max(1000, min(2000, int(1500 + out)))
        self.last_err = err
        self.last_ms = now_ms
        return self.pwm


def pid_step_torch(pid: dict, theta, omega, ref_deg, c: FirmwareConfig):
    """Batched pitch_pid.ino step (fixed dt). pid = {err_sum, last_err, running, flipped}."""
    thd = torch.rad2deg(theta)
    rd = torch.rad2deg(omega)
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
    err_sum = torch.where(compute, es_new, torch.zeros_like(es_new))
    new_pid = {"err_sum": err_sum, "last_err": e, "running": ~flipped, "flipped": flipped}
    return pwm, new_pid


# ------------------------------------------------------------------ hidden per-rollout state for mppi.py
class RolloutContext:

    def __init__(self, calls_per_step: int = 4, latency_steps: int = 1, c: FirmwareConfig = FirmwareConfig()):
        self.calls_per_step = calls_per_step      # 4 for mppi.py's "rk4", 1 for "euler"
        self.latency_steps = latency_steps        # steps the current reference keeps acting (0 or 1)
        self.c = c
        self.init_state = None                    # (err_sum, last_err, running, flipped, pwm_prev[5], ref_now)
        self.fresh = True
        self.n_samples = None


    def set_initial(self, pid_state, pwm_hist, ref_now_deg: float):
        """pid_state: FirmwarePID.state() BEFORE the latest telemetry sample; pwm_hist: [P_k, P_k-1, ..., P_k-5]
        (latest first); ref_now_deg: the reference the ESP32 is using now (telemetry field 6)."""
        err_sum, last_err, running, flipped = pid_state
        prev = []
        for j in range(1, 6):
            prev.append(float(pwm_hist[j]))
        self.init_state = (float(err_sum), float(last_err), bool(running), bool(flipped), prev, float(ref_now_deg))
        self.fresh = True


    def start(self, like: torch.Tensor):
        K = like.shape[0]
        dev = like.device
        dt = like.dtype
        if self.init_state is None:              # no telemetry yet: truck at rest, PID in ground mode
            self.init_state = (0.0, 0.0, True, False, [1500.0] * 5, 0.0)
        err_sum, last_err, running, flipped, prev, ref_now = self.init_state
        self.pid = {"err_sum": torch.full((K,), err_sum, device=dev, dtype=dt),
                    "last_err": torch.full((K,), last_err, device=dev, dtype=dt),
                    "running": torch.full((K,), running, device=dev),
                    "flipped": torch.full((K,), flipped, device=dev)}
        self.buf = torch.tensor(prev, device=dev, dtype=dt).repeat(K, 1)     # P_j-1 .. P_j-5
        self.ref_now = torch.full((K,), ref_now, device=dev, dtype=dt)
        self.u_hold = None
        self.pwm = None
        self.call = 0
        self.n_samples = K
        self.fresh = False


    def pwm_history(self, s: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """Called once per dynamics evaluation; returns [K, 6] = P_j, P_j-1, ..., P_j-5 for the current step."""
        if self.fresh or self.n_samples != s.shape[0]:
            self.start(s)
        stage = self.call % self.calls_per_step
        if stage == 0:
            step = self.call // self.calls_per_step
            if step > 0:
                self.buf = torch.cat([self.pwm[:, None], self.buf[:, :-1]], dim=1)
            u_ref = valid_reference(u.to(s.dtype))
            if self.latency_steps == 0:
                ref = u_ref
            elif step == 0:
                ref = self.ref_now
            else:
                ref = self.u_hold
            self.u_hold = u_ref
            self.pwm, self.pid = pid_step_torch(self.pid, s[:, 2], s[:, 3], ref, self.c)
        self.call += 1
        h = torch.cat([self.pwm[:, None], self.buf], dim=1)
        return h


ROLLOUT = RolloutContext()


# ------------------------------------------------------------------ dynamics with mppi.py's signature
def rls_dynamics_torch(state: torch.Tensor, u: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """d/dt [x, v, theta, omega] for a batch; u = sampled pitch reference (deg) of this step; a = 24 coefficients."""
    h = ROLLOUT.pwm_history(state, u)
    a = torch.as_tensor(a, dtype=state.dtype, device=state.device)
    v_dot, omega_dot = accel_torch(state, h, a)
    x_dot = torch.stack([state[..., 1], v_dot, state[..., 3], omega_dot], dim=-1)
    return x_dot


def accel_torch(state: torch.Tensor, h: torch.Tensor, a: torch.Tensor):
    """(v_dot, omega_dot) for a batch; h[:, j] = PWM j samples back."""
    v = state[..., 1]
    theta = state[..., 2]
    omega = state[..., 3]
    s = torch.sin(theta)
    c = torch.cos(theta)
    one = torch.ones_like(theta)
    u1 = (h[:, 1] - 1500.0) / 500.0
    u2 = (h[:, 2] - 1500.0) / 500.0
    u5 = (h[:, 5] - 1500.0) / 500.0
    g = torch.sigmoid((TH_C - theta) / TH_W)

    phi_wv = torch.stack([u2, u5, v, one, c - 1.0, s], dim=-1)
    phi_fv = torch.stack([u5, u5 ** 2, u5 ** 3, v, one], dim=-1)
    v_dot = g * (phi_wv @ a[OFF[0]:OFF[1]]) + (1.0 - g) * (phi_fv @ a[OFF[2]:OFF[3]])

    phi_ww = torch.stack([s, c, omega, u2, u2 ** 2, v, u2 * c, v_dot * c], dim=-1)
    phi_fw = torch.stack([one, theta, omega, u1, u1 ** 3], dim=-1)
    omega_dot = g * (phi_ww @ a[OFF[1]:OFF[2]]) + (1.0 - g) * (phi_fw @ a[OFF[3]:OFF[4]])
    return v_dot, omega_dot


# ------------------------------------------------------------------ one sample (floats): model and RLS update
def gate(theta):
    """1 with the nose up (wheelie RLS), 0 on four wheels (flat RLS)."""
    g = 1.0 / (1.0 + math.exp((theta - TH_C) / TH_W))
    return g


def speed_features(v, theta, h):
    """features of the wheelie and the flat speed rows; h[j] = PWM j samples back."""
    u2 = (h[2] - 1500.0) / 500.0
    u5 = (h[5] - 1500.0) / 500.0
    phi_wv = np.array([u2, u5, v, 1.0, math.cos(theta) - 1.0, math.sin(theta)])
    phi_fv = np.array([u5, u5 * u5, u5 ** 3, v, 1.0])
    return phi_wv, phi_fv


def pitch_features(v, theta, omega, h, v_dot):
    """features of the wheelie and the flat pitch rows; v_dot = speed derivative."""
    u1 = (h[1] - 1500.0) / 500.0
    u2 = (h[2] - 1500.0) / 500.0
    s = math.sin(theta)
    c = math.cos(theta)
    phi_ww = np.array([s, c, omega, u2, u2 * u2, v, u2 * c, v_dot * c])
    phi_fw = np.array([1.0, theta, omega, u1, u1 ** 3])
    return phi_ww, phi_fw


def accel(v, theta, omega, h, a):
    """(v_dot, omega_dot) for one state; same model as accel_torch."""
    g = gate(theta)
    phi_wv, phi_fv = speed_features(v, theta, h)
    v_dot = g * (phi_wv @ a[OFF[0]:OFF[1]]) + (1.0 - g) * (phi_fv @ a[OFF[2]:OFF[3]])
    phi_ww, phi_fw = pitch_features(v, theta, omega, h, v_dot)
    omega_dot = g * (phi_ww @ a[OFF[1]:OFF[2]]) + (1.0 - g) * (phi_fw @ a[OFF[3]:OFF[4]])
    return v_dot, omega_dot


def rls_update(state_prev, pwm_hist, state_next, dt, a, P, v_dot_meas, forgetting_factor=1.0, safe=False):
    """One step of the four RLS: the wheelie rows learn with weight g, the flat rows with 1 - g (noise SIGMA^2 / weight).
    pwm_hist[j] = PWM j samples before state_prev; v_dot_meas = smoothed speed derivative; pitch target = forward
    difference of the rate. Fit (fit_rls.py): lambda 1, safe False. After the fit (update_rls.py): lambda LAMBDA,
    safe True = forgetting only in proportion to the sample's weight, a residual above GATE * SCALE is skipped,
    an update that would make a damping, the flat spring or the flat drag non-negative is skipped."""
    v = float(state_prev[1])
    theta = float(state_prev[2])
    omega = float(state_prev[3])
    omega_next = float(state_next[3])
    v_dot = float(v_dot_meas)
    omega_dot = (omega_next - omega) / dt

    g = gate(theta)
    phi_wv, phi_fv = speed_features(v, theta, pwm_hist)
    phi_ww, phi_fw = pitch_features(v, theta, omega, pwm_hist, v_dot)
    phi = [phi_wv, phi_ww, phi_fv, phi_fw]
    target = [v_dot, omega_dot, v_dot, omega_dot]
    weight = [g, g, 1.0 - g, 1.0 - g]

    a = a.copy()
    P = P.copy()
    skipped = []
    for k in range(4):
        x = phi[k]
        q = weight[k]
        i = slice(OFF[k], OFF[k + 1])
        if safe and q < 0.05:
            continue

        Pk = P[i, i] / (1.0 - (1.0 - forgetting_factor) * q)
        Px = Pk @ x
        d = SIGMA[k] ** 2 + q * (x @ Px)
        e = target[k] - x @ a[i]
        if safe and abs(e) > GATE * SCALE[k]:
            skipped.append(ROWS[k] + " outlier")
            continue

        a_new = a[i] + q * Px / d * e
        wrong_sign = False
        for j in NEG[k]:
            if a_new[j] >= 0.0:
                wrong_sign = True
        if safe and wrong_sign:
            skipped.append(ROWS[k] + " sign")
            continue

        a[i] = a_new
        P[i, i] = Pk - q * np.outer(Px, Px) / d

    P = 0.5 * (P + P.T)
    info = {"skipped": skipped}
    return a, P, info