"""Batched rollout model for MPPI on the LOSI LMT: firmware PID copy + truck (speed and pitch).

What MPPI controls: the pitch reference (degrees) sent to the ESP32. Each step of 0.02 s:
  1. PID copy (pitch_pid.ino, 2026-11-25): reference + measured pitch/rate -> PWM
  2. speed branch (motor model from pwm_weights.npz): PWM -> forward speed
  3. pitch model (fitted 2026-11-26 on exp_8..exp_026):  PWM (1 step delayed), speed, pitch, rate -> pitch accel,
     with ground contact (bounce) and a flip stop.
Units: pitch in rad (nose up negative, as logged), rates rad/s, speed m/s, PWM us, references in degrees.

Accuracy (checked 2026-11-26):
  - peak pitch, closed loop, runs held out of the fit: ~3.5 deg on held wheelies, ~5 deg on pops (refs -60/-62)
  - re-anchored like MPPI (exp_021-026): 0.2 s ahead 3 deg before launch and after release, 8 deg while rising,
    6 deg while holding (worse than assuming constant pitch there: the small hold wobbles are not matched);
    1.0 s ahead 4.8 deg on average
  - references between -2 and -55 deg are NOT valid: the real truck stalls 14-20 deg short there, the model does not.
    Use valid_references() on sampled references.
  - real peaks went up to ~11 deg deeper than predicted (90th pct 8 deg): keep that margin to the flip zone in the cost.
  - no data below 1500 us except overshoot corrections, and no direct-throttle driving: refit when that exists.

Backends: "torch" (default; GPU with device="cuda") or "numpy". Same code path for both.

    model = TruckModel("truck_params.json", backend="torch", device="cuda")
    s = model.init_state(1, pitch_rad, 0.0, 0.0)              # one tracked state, created once (truck at rest)

    every telemetry sample (pitch_deg, pitch_rate, pwm, reference, speed):
        s = model.set_measurement(s, pitch_deg, pitch_rate, speed)
        refs = model.valid_references(sampled_refs_deg)        # (K, H) MPPI samples; 25 Hz -> substeps=2
        traj = model.rollout(model.expand(s, K), refs, substeps=2)
        # traj["pitch"], ["rate"], ["speed"], ["x"], ["flipped"]: (K, H*substeps + 1);  traj["pwm"]: (K, H*substeps)
        s = model.observe(s, pwm, reference)                   # what the ESP32 actually did at this sample

The tracked state carries the hidden parts (PID integral, motor acceleration/launch state, PWM history), so
rollouts start exactly where the firmware is. Before S (PID off) call observe(s, 1500, 0.0).
"""
import json
import math


class _Ops:
    """Tiny shim so the same model code runs on torch tensors or numpy arrays."""
    def __init__(self, backend, device, dtype):
        self.backend = backend
        if backend == "torch":
            import torch
            self.m, self.dtype, self.device = torch, dtype or torch.float32, device or "cpu"
        elif backend == "numpy":
            import numpy as np
            self.m, self.dtype, self.device = np, dtype or np.float64, None
        else:
            raise ValueError("backend must be 'torch' or 'numpy'")

    def asarray(self, x, n):
        """Scalar or (n,) array -> (n,) array of the model's dtype/device (always a fresh copy)."""
        if self.backend == "torch":
            t = self.m.as_tensor(x, dtype=self.dtype, device=self.device)
            return t.expand(n).clone() if t.ndim == 0 else t.clone()
        return self.m.broadcast_to(self.m.asarray(x, dtype=self.dtype), (n,)).copy()

    def where(self, c, a, b):
        """Like where(); python scalars are broadcast against the array argument."""
        ref = a if hasattr(a, "shape") else b
        if not hasattr(a, "shape"): a = ref * 0 + a
        if not hasattr(b, "shape"): b = ref * 0 + b
        return self.m.where(c, a, b)

    def clip(self, x, lo=None, hi=None):
        return self.m.clamp(x, min=lo, max=hi) if self.backend == "torch" else self.m.clip(x, lo, hi)

    def stack(self, xs):
        return self.m.stack(xs, 1) if self.backend == "torch" else self.m.stack(xs, axis=1)


class TruckModel:
    def __init__(self, params="truck_params.json", backend="torch", device=None, dtype=None):
        P = json.load(open(params)) if isinstance(params, str) else params
        self.P, self.o = P, _Ops(backend, device, dtype)
        self.h = float(P["dt"])
        pid, mot, pit = P["pid"], P["motor"], P["pitch"]
        self.kp, self.ki, self.kd = pid["kp"], pid["ki"], pid["kd"]
        self.out_min, self.out_max = pid["out_min"], pid["out_max"]
        self.sp_ground, self.flip_deg = pid["sp_ground_deg"], pid["flip_deg"]
        self.m = mot
        self.motor_delay = max(1, math.ceil(mot["delay_s"] / self.h - 1e-9))   # 0.03 s at 0.02 s steps -> 2 steps
        self.a = (pit["a_sin"], pit["a_cos"], pit["a_rate"], pit["a_throttle"], pit["a_speed_powered"])
        self.e, self.rest, self.flip_stop = pit["restitution"], pit["rest_rad"], pit["flip_stop_rad"]
        self.pitch_delay = int(pit["throttle_delay_steps"])
        self.n_hist = max(self.motor_delay, self.pitch_delay)
        self.k_acc = 1.0 - math.exp(-self.h / mot["tau_a"])
        self.k_out = 1.0 - math.exp(-self.h / mot["tau_y"])

    # ------------------------------------------------------------------ references
    def valid_references(self, refs_deg, lo=-62.0, hi=-55.0):
        """Snap sampled references to the range the model and the truck support: 0 (no wheelie) or [lo, hi].
        Samples above the midpoint between 0 and hi become 0; the rest are clipped to [lo, hi]."""
        o = self.o
        return o.where(refs_deg > 0.5 * hi, 0.0, o.clip(refs_deg, lo, hi))

    # ------------------------------------------------------------------ state
    def init_state(self, K, pitch, rate, speed, pwm_prev=(1500.0, 1500.0), err_sum=0.0, accel=0.0,
                   motor_age=0.0, motor_active=None, x=0.0, flipped=False):
        """pwm_prev = (pwm one step ago, two steps ago). Scalars or (K,) arrays."""
        o = self.o
        s = {"pitch": o.asarray(pitch, K), "rate": o.asarray(rate, K), "speed": o.asarray(speed, K),
             "v_int": o.asarray(speed, K), "accel": o.asarray(accel, K), "age": o.asarray(motor_age, K),
             "x": o.asarray(x, K), "err_sum": o.asarray(err_sum, K), "flipped": o.asarray(float(flipped), K)}
        for i in range(self.n_hist):
            s[f"pwm{i + 1}"] = o.asarray(pwm_prev[i] if i < len(pwm_prev) else 1500.0, K)
        if motor_active is None:   # approximation; observe() keeps the exact value
            motor_active = float(pwm_prev[-1]) != 1500.0
        s["active"] = o.asarray(float(motor_active), K)
        return s

    def expand(self, s, K):
        """Copy a single tracked state (K=1) to K rollout samples."""
        return {k: self.o.asarray(v[0], K) if v.shape[0] == 1 else v for k, v in s.items()}

    # ------------------------------------------------------------------ pieces
    def _pid(self, s, ref_deg):
        """Firmware PID, already running. Returns (pwm, new err_sum, new flipped)."""
        o, h = self.o, self.h
        pitch_deg = s["pitch"] * (180.0 / math.pi)
        rate_deg = s["rate"] * (180.0 / math.pi)
        flipped = o.where((pitch_deg < self.flip_deg) | (abs(pitch_deg) > 90.0), 1.0, s["flipped"])
        ref = ref_deg if hasattr(ref_deg, "shape") else o.asarray(ref_deg, pitch_deg.shape[0])
        err = pitch_deg - ref
        pd = self.kp * err + self.kd * rate_deg
        cand = pd + self.ki * (s["err_sum"] + err * h)
        integrate = ((cand < self.out_max) | (err < 0.0)) & ((cand > self.out_min) | (err > 0.0))
        err_sum = o.where(integrate, s["err_sum"] + err * h, s["err_sum"])
        out = o.clip(pd + self.ki * err_sum, self.out_min, self.out_max)
        pwm = o.clip(o.m.trunc(1500.0 + out), 1000.0, 2000.0)
        ground = ref > self.sp_ground                     # no-wheelie reference: output 0, integral reset
        err_sum = o.where(ground, 0.0, err_sum)
        pwm = o.where(ground, 1500.0, pwm)
        off = flipped > 0.5                               # latched off after a flip
        pwm = o.where(off, 1500.0, pwm)
        err_sum = o.where(off, 0.0, err_sum)
        return pwm, err_sum, flipped

    def _motor(self, s, pwm_delayed):
        """Speed branch (same equations as PWMModel._speed). Returns v_int, accel, speed, age, active."""
        o, m, h = self.o, self.m, self.h
        u = (pwm_delayed - 1500.0) / 200.0
        on = u != 0.0
        age = o.where(on & (s["active"] > 0.5), s["age"] + h, 0.0)
        target = m["gain"] * o.clip(u, 0.0) ** m["power"]
        ramp = 1.0 - o.m.exp(-age / m["tau_launch"])
        req_on = ramp * o.clip((target - s["v_int"]) / m["drive"], -3.0)
        req_off = -m["friction"] - m["drag"] * s["v_int"]
        req = o.where(on, req_on, req_off)
        accel = s["accel"] + self.k_acc * (req - s["accel"])
        v_int = o.clip(s["v_int"] + h * accel, 0.0)
        speed = s["speed"] + self.k_out * (v_int - s["speed"])
        return v_int, accel, speed, age, on * 1.0

    def _pitch(self, s, pwm_pitch, speed_before):
        o, h = self.o, self.h
        a1, a2, a3, a4, a5 = self.a
        th, w = s["pitch"], s["rate"]
        u = o.clip((pwm_pitch - 1500.0) / 250.0, 0.0)
        dd = a1 * o.m.sin(th) + a2 * o.m.cos(th) + a3 * w + a4 * u + o.where(u > 0.0, a5 * speed_before, 0.0)
        hold = (th >= self.rest - 1e-9) & (dd >= 0.0)    # front wheels on the ground
        dd = o.where(hold, 0.0, dd)
        w = o.where(hold, 0.0, w)
        w = w + h * dd
        th = th + h * w
        land = th > self.rest
        w = o.where(land & (w > 0.0), -self.e * w, w)
        w = o.where(land & (abs(w) < 0.3), 0.0, w)
        th = o.where(land, self.rest, th)
        stop = th < self.flip_stop
        w = o.where(stop, 0.0, w)
        th = o.where(stop, self.flip_stop, th)
        return th, w

    def _shift(self, s, pwm):
        for i in range(self.n_hist, 1, -1):
            s[f"pwm{i}"] = s[f"pwm{i - 1}"]
        s["pwm1"] = pwm

    # ------------------------------------------------------------------ public
    def step(self, s, ref_deg):
        """One 0.02 s step. Returns (new state, pwm applied during the step)."""
        pwm, err_sum, flipped = self._pid(s, ref_deg)
        # delayed commands as seen at this step (pwm1 = previous step's command)
        hist = [pwm] + [s[f"pwm{i}"] for i in range(1, self.n_hist + 1)]
        pwm_motor, pwm_pitch = hist[self.motor_delay], hist[self.pitch_delay]
        v_int, accel, speed, age, active = self._motor(s, pwm_motor)
        th, w = self._pitch(s, pwm_pitch, s["speed"])
        n = dict(s)
        n.update(pitch=th, rate=w, speed=speed, v_int=v_int, accel=accel, age=age, active=active,
                 err_sum=err_sum, flipped=flipped, x=s["x"] + self.h * speed)
        self._shift(n, pwm)
        return n, pwm

    def rollout(self, s, refs_deg, substeps=2):
        """refs_deg: (K, H) references, each held for `substeps` steps of 0.02 s."""
        o = self.o
        H = refs_deg.shape[1]
        keys = ("pitch", "rate", "speed", "x", "flipped")
        out = {k: [s[k]] for k in keys}
        pwms = []
        for j in range(H):
            ref = refs_deg[:, j]
            for _ in range(substeps):
                s, pwm = self.step(s, ref)
                for k in keys:
                    out[k].append(s[k])
                pwms.append(pwm)
        traj = {k: o.stack(v) for k, v in out.items()}
        traj["pwm"] = o.stack(pwms)
        traj["final_state"] = s
        return traj

    def set_measurement(self, s, pitch_deg, rate, speed=None):
        """State at the current telemetry sample: measured pitch (deg, as in telemetry), pitch rate (rad/s)
        and, if given, forward speed (m/s). Hidden states (PID integral, motor, PWM history) are kept."""
        o = self.o
        K = s["pitch"].shape[0]
        n = dict(s)
        n["pitch"] = o.asarray(pitch_deg * math.pi / 180.0, K)
        n["rate"] = o.asarray(rate, K)
        if speed is not None:
            n["speed"] = o.asarray(speed, K)
            n["v_int"] = o.asarray(speed, K)
        return n

    def observe(self, s, pwm_applied, ref_deg):
        """Advance the hidden states by what really happened at this sample: the firmware PID ran on the
        measured pitch in `s` (call set_measurement first) and the ESP32 applied `pwm_applied` with
        reference `ref_deg`. Returns the hidden state for the next sample.

        Per telemetry sample k:
            s = model.set_measurement(s, pitch_deg_k, rate_k, speed_k)   # state at k
            ... MPPI rollouts from s ...
            s = model.observe(s, pwm_k, ref_k)                           # what happened at k
        Only valid while the PID is running (after S); before S keep pwm_applied=1500 and ref_deg=0.
        """
        o = self.o
        K = s["pitch"].shape[0]
        _, err_sum, flipped = self._pid(s, ref_deg)
        pwm = o.asarray(pwm_applied, K)
        hist = [pwm] + [s[f"pwm{i}"] for i in range(1, self.n_hist + 1)]
        v_int, accel, spd, age, active = self._motor(s, hist[self.motor_delay])
        n = dict(s)
        n.update(speed=spd, v_int=v_int, accel=accel, age=age, active=active, err_sum=err_sum, flipped=flipped,
                 x=s["x"] + self.h * spd)
        self._shift(n, pwm)
        return n