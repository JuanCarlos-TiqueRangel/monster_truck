"""Predict pitch rate (rad/s) and forward speed (m/s) from applied ESC PWM (µs).

Keep pwm_weights.npz next to this file. NumPy is the only external dependency.

    from pwm_model import PWMModel
    truck = PWMModel(dt=0.02)
    pitch_rate, linear_velocity = truck.step(1650)

Initialize once at a known near-level run start. For an existing recording use
pwm[k] over t[k+1] - t[k]. The output is at t[k+1]. The motor branch integrates
acceleration; the pitch branch uses powered-response regressions and recovery
waveforms. clone() copies the current command history for an independent rollout.

The default weights="evaluated" preserves the fit tested on 019 and 020.
weights="all_runs" selects the later fit using all eleven recordings.
"""
from collections import deque
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
import math
from typing import NamedTuple

import numpy as np


class Output(NamedTuple):
    pitch_rate: float       # signed rad/s, in the original sensor convention
    linear_velocity: float  # nonnegative longitudinal speed, m/s


@lru_cache(maxsize=2)
def _parameters(name):
    """Load one fitted parameter set and share it across rollout branches."""
    if name not in ("evaluated", "all_runs"):
        raise ValueError("weights must be 'evaluated' or 'all_runs'")
    path = Path(__file__).with_name("pwm_weights.npz")
    prefix = name + "__"
    with np.load(path, allow_pickle=False) as archive:
        params = {
            key[len(prefix):]: archive[key]
            for key in archive.files if key.startswith(prefix)
        }
    for array in params.values():
        array.flags.writeable = False
    return params


def _flight_time(angle, rate, coast):
    """Learned angular dynamics supply an uncorrected recovery timing feature."""
    angle = min(0., max(-1.55, angle))
    elapsed = .04
    step = .004
    c1, c2, c3 = coast
    for _ in range(170):
        if angle > .025:
            break
        accel = c1*math.sin(angle) + c2*math.cos(angle) + c3*rate
        angle += step*rate + .5*step**2*accel
        rate += step*accel
        elapsed += step
    return elapsed


class PWMModel:
    """Causal PWM-to-motion model for straight, forward wheelie runs (~50 Hz).

    One step consumes PWM applied over [time, time + dt). state contains the
    pitch rate and speed at the left endpoint before the call and at the right
    endpoint after it. Neutral is exactly 1500 us. Use a clone for each proposed
    trajectory, keeping the original instance for actually applied commands.
    """
    def __init__(self, dt=0.02, initial_velocity=0.0, initial_pitch_rate=0.0,
                 *, weights="evaluated"):
        self.dt = float(dt)
        initial_speed = abs(float(initial_velocity))
        self._w0 = float(initial_pitch_rate)
        if not all(map(math.isfinite, (self.dt, initial_speed, self._w0))) or self.dt <= 0:
            raise ValueError("Expected finite initial state and a positive finite dt.")
        _parameters(weights)
        self._bank = weights
        self._time = 0.0
        self._state = Output(self._w0, initial_speed)
        self._v = initial_speed
        self._accel = 0.
        self._motor_active = False
        self._motor_age = 0.
        self._delay_line = deque()
        self._history = np.zeros(40)
        self._rates = np.zeros(12)
        self._powered = False
        self._pulse_start = self._angle = self._integral = 0.
        self._pulse_samples = 0
        self._release_time = None
        self._mixture = self._peak = None

    @property
    def time(self):
        return self._time

    @property
    def state(self):
        return self._state

    def clone(self):
        """Copy the current boundary state, command history and landing phase."""
        return deepcopy(self)  # immutable fitted banks are shared at module level

    def _speed(self, pwm, h, p):
        drive, tau_a, friction, drag, gain, power, tau_y, tau_launch, delay = p["motor"]
        self._delay_line.append((self._time, (pwm-1500.)/200.))
        cutoff = self._time - delay
        while len(self._delay_line) > 1 and self._delay_line[1][0] <= cutoff:
            self._delay_line.popleft()
        t_del, u_del = self._delay_line[0]
        u = u_del if t_del <= cutoff else 0.
        if u != 0.:
            self._motor_age = self._motor_age+h if self._motor_active else 0.
            target = gain * max(0., u)**power
            requested = (1.-math.exp(-self._motor_age/tau_launch))*max(-3., (target-self._v)/drive)
        else:
            requested = -friction - drag*self._v
        self._motor_active = u != 0.
        self._accel += (1.-math.exp(-h/tau_a))*(requested-self._accel)
        self._v = max(0., self._v+h*self._accel)
        speed = self.state.linear_velocity
        return float(speed + (1.-math.exp(-h/tau_y))*(self._v-speed))

    def _drive(self, age, h, p):
        z = self._history
        windows = (3, 6, 10, 15, 25, 40)
        means = np.array([z[:n].mean() for n in windows])
        slow = math.exp(-max(age-.45, 0.)/.3)
        envelope = math.exp(-age/.3)
        transients = [(age/tau)*math.exp(-age/tau) for tau in (.075, .16, .32)]
        flags = (z[:9] != 0.).astype(float) - float(z[9] != 0.)
        phi = np.concatenate((z[:9]-z[9], flags, transients, [z[9]*slow, slow],
                              (z[:12]-z[12])*envelope, means*envelope,
                              [z[:12].min(), z[:8].std()], (z[:8]-z[8])*(means[1]-.4)))
        psi = np.concatenate((means, means**2,
                              [math.log1p(min(age,3.)), envelope, 1.-math.exp(-age/.12),
                               1.-math.exp(-age/.6)], phi))
        driven = float(p["rate_bias"] + p["rate_coef"] @ phi)
        self._angle = float(p["angle_bias"] + p["angle_coef"] @ psi)
        self._integral += h * .5 * (self._rates[0] + driven)
        self._rates[1:] = self._rates[:-1]
        self._rates[0] = driven
        self._pulse_samples += 1
        return driven

    def _prepare_release(self, p):
        z, r, n = self._history, self._rates, self._pulse_samples
        f = np.array([self._angle, self._integral, r[0], r[:min(4,n+1)].mean(),
                      z[:2].mean(), z[2:5].mean(), z[5:9].mean(), z[:12].mean(),
                      z[:min(30,n)].min(), z[:min(20,n)].std(),
                      min(1.8,self._time-self._pulse_start), r[:min(12,n)].std(),
                      z[:18].mean(), z[:2].mean()-z[2:6].mean()])
        angle, rate = p["init_bias"] + p["init_coef"] @ (f/p["scale"])
        flight = _flight_time(angle, rate, p["coast"])
        x = [flight/.1, f[0]/.3, f[2]/1.8, f[7]/.18, math.exp(-f[10]/.5), (f[4]-f[5])/.12]
        self._peak = float(np.clip(p["compact_bias"] + p["compact_coef"]@x, .065, .58))
        indices = [8, 9, 11]
        diff = (p["library_features"] - f[indices])/p["scale"][indices]
        distance = ((p["flight_times"]-flight)/.1)**2 + .45*np.mean(diff**2, axis=1)
        min_pwm = p["library_features"][:,0]
        brake = np.where((min_pwm<0.) | (f[8]<0.), np.minimum(45., ((min_pwm-f[8])/.13)**2), 0.)
        weights = np.exp(-.5*((distance-distance.min())/p["bandwidth"]**2 + brake))
        self._mixture = weights / weights.sum()
        self._release_time = self._time

    def _recover(self, age, p):
        if age > 2.:  # all time-aligned library waveforms are finished
            return 0.
        peak = p["peak_times"]
        tau = np.where(peak<0., age,
                       age*peak/self._peak if age<=self._peak else age+peak-self._peak)
        grid = p["grid"]
        i = np.clip(np.searchsorted(grid, tau, side="right")-1, 0, len(grid)-2)
        fraction = (tau-grid[i])/(grid[i+1]-grid[i])
        waves = p["waves"]
        rows = np.arange(len(i))
        values = waves[rows,i] + fraction*(waves[rows,i+1]-waves[rows,i])
        return float(self._mixture @ np.where(tau>grid[-1], 0., values))

    def step(self, pwm_us, dt=None):
        """Apply one PWM interval and return Output(pitch_rate, linear_velocity).

        dt is the interval in seconds (defaults to the constructor's dt).
        For logs pass dt=t[k+1]-t[k] with pwm_us=pwm[k].
        """
        pwm = float(pwm_us)
        h = self.dt if dt is None else float(dt)
        end = self._time+h
        if not (math.isfinite(pwm) and math.isfinite(end) and end>self._time):
            raise ValueError("Expected finite PWM and a positive finite, representable time increment.")
        p = _parameters(self._bank)
        powered = pwm != 1500.
        if self._powered and not powered:
            self._prepare_release(p)  # driven history through the release boundary
        elif powered and not self._powered:
            self._pulse_start = self._time
            self._pulse_samples = 0
            self._integral = 0.
            self._rates.fill(0.)
            self._release_time = None
        self._history[1:] = self._history[:-1]
        self._history[0] = (pwm-1500.)/250.
        speed = self._speed(pwm, h, p)
        omega = self._w0*math.exp(-end/.12)
        if powered:
            omega += self._drive(end-self._pulse_start, h, p)
        elif self._release_time is not None:
            omega = self._recover(end-self._release_time, p)
        self._powered = powered
        self._time = end
        self._state = Output(float(omega), speed)
        return self._state
