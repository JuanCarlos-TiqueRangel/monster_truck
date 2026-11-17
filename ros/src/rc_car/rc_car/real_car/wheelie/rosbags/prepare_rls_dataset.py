#!/usr/bin/env python3
"""Prepare synchronized RC-car RLS datasets directly from an MCAP rosbag.

Run in the ROS 2 environment with rosbag2_py and the MCAP storage plugin.
Clock alignment uses a lower-envelope fit to reduce positive USB/ROS jitter;
its absolute offset remains uncertain by the minimum transport latency.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

# ============================================================
# SETTINGS
# ============================================================
FILE_NAME = "exp_6"
BAG_PATH = Path(f"/ros_ws/src/rc_car/rc_car/real_car/wheelie/rosbags/{FILE_NAME}")
TIME_INTERVALS = [(3.73, 7.5)]
TELEMETRY_TOPIC = "/car/telemetry"
ESTIMATED_TOPIC = "/car/estimated_state"
PWM_NEUTRAL = 1500.0
PWM_RANGE = 500.0
WINDOW_SECONDS = 0.22
POLYORDER = 2
CLOCK_BIN_SECONDS = 0.5
CLOCK_LOW_QUANTILE = 0.1
SHOW_PLOTS = True

# ============================================================
# READ MCAP
# ============================================================
reader = rosbag2_py.SequentialReader()
reader.open(
    rosbag2_py.StorageOptions(uri=str(BAG_PATH), storage_id="mcap"),
    rosbag2_py.ConverterOptions(input_serialization_format="cdr", output_serialization_format="cdr"),
)
topic_types = {item.name: item.type for item in reader.get_all_topics_and_types()}
for topic in (TELEMETRY_TOPIC, ESTIMATED_TOPIC):
    if topic not in topic_types:
        raise RuntimeError(f"Missing topic: {topic}")
message_types = {topic: get_message(topic_types[topic]) for topic in (TELEMETRY_TOPIC, ESTIMATED_TOPIC)}
timestamps = {topic: [] for topic in message_types}
measurements = {topic: [] for topic in message_types}

while reader.has_next():
    topic, raw, stamp = reader.read_next()
    if topic not in message_types:
        continue
    msg = deserialize_message(raw, message_types[topic])
    timestamps[topic].append(stamp * 1e-9)
    measurements[topic].append(list(msg.data))

for topic in message_types:
    if not timestamps[topic]:
        raise RuntimeError(f"No messages recorded on {topic}")
    timestamps[topic] = np.asarray(timestamps[topic], dtype=np.float64)
    measurements[topic] = np.asarray(measurements[topic], dtype=np.float64)

# Match the exporter's original zero-time convention.
t0 = min(timestamps[topic][0] for topic in message_types)
t_ros = timestamps[TELEMETRY_TOPIC] - t0
t_state = timestamps[ESTIMATED_TOPIC] - t0
telemetry = measurements[TELEMETRY_TOPIC]
state = measurements[ESTIMATED_TOPIC]

if telemetry.ndim != 2 or telemetry.shape[1] < 6:
    raise RuntimeError("Telemetry must have at least six columns")
if state.ndim != 2 or state.shape[1] < 4:
    raise RuntimeError("Estimated state must have at least four columns")

# ============================================================
# CLEAN AND ALIGN CLOCKS USING FULL RECORDING
# ============================================================
valid = np.isfinite(t_ros) & np.all(np.isfinite(telemetry[:, :6]), axis=1)
t_ros = t_ros[valid]
telemetry = telemetry[valid]
order = np.argsort(t_ros)
t_ros = t_ros[order]
telemetry = telemetry[order]

# ESP32 micros() wraps after approximately 71.6 minutes.
# Unwrap in reception order, assuming no ambiguous multi-wrap gaps.
t_us = telemetry[:, 0].copy()
wraps = np.cumsum(np.r_[0, (np.diff(t_us) < -(2**31)).astype(np.int64)])
t_esp = (t_us + wraps * (2**32)) * 1e-6
if np.any(np.diff(t_esp) <= 0):
    raise RuntimeError("Nonmonotonic ESP32 time: reset, duplicates, or reordered telemetry detected")

# Bin the full telemetry recording and fit a lower-envelope clock mapping.
# Positive USB/scheduler delays mainly move ROS receipt timestamps upward.
bin_id = np.floor((t_esp - t_esp[0]) / CLOCK_BIN_SECONDS).astype(int)
clock = pd.DataFrame({"bin": bin_id, "esp": t_esp, "ros": t_ros})
clock["offset"] = clock["ros"] - clock["esp"]
low = clock.groupby("bin", sort=True)["offset"].quantile(CLOCK_LOW_QUANTILE)
center = clock.groupby("bin", sort=True)["esp"].median()
if len(low) >= 2:
    slope, intercept = np.polyfit(center.to_numpy(), low.to_numpy(), 1)
    a = 1.0 + slope
    b = intercept
else:
    a = 1.0
    b = np.quantile(t_ros - t_esp, CLOCK_LOW_QUANTILE)
t_sync = a * t_esp + b
receipt_delay = t_ros - t_sync

# Clean state timestamps; use first four columns only.
valid = np.isfinite(t_state) & np.all(np.isfinite(state[:, :4]), axis=1)
t_state = t_state[valid]
state = state[valid, :4]
order = np.argsort(t_state)
t_state = t_state[order]
state = state[order]
unique = np.r_[True, np.diff(t_state) > 0]
t_state = t_state[unique]
state = state[unique]

# Do not interpolate across large missing-state gaps.
state_dt = np.diff(t_state)
median_dt = np.median(state_dt)
max_gap = max(0.04, 3.0 * median_dt)
indices = np.searchsorted(t_state, t_sync, side="right")
inside = (indices > 0) & (indices < len(t_state))
left = np.clip(indices - 1, 0, len(t_state) - 1)
right = np.clip(indices, 0, len(t_state) - 1)
good_gap = (t_state[right] - t_state[left]) <= max_gap
selected = inside & good_gap

# Apply requested time windows AFTER full-recording clock alignment.
window_mask = np.zeros(len(t_sync), dtype=bool)
for start, end in TIME_INTERVALS:
    window_mask |= (t_sync >= start) & (t_sync <= end)
selected &= window_mask

if np.count_nonzero(selected) < 7:
    raise RuntimeError("Too few overlapping samples in the selected intervals")

t = t_sync[selected]
telemetry = telemetry[selected]
receipt_delay = receipt_delay[selected]
interpolated = np.column_stack([np.interp(t, t_state, state[:, i]) for i in range(4)])

sync = pd.DataFrame({
    "time_s": t,
    "x": interpolated[:, 0],
    "v": interpolated[:, 1],
    "theta": interpolated[:, 2],
    "omega": interpolated[:, 3],
    "pwm": telemetry[:, 5],
    "u": (telemetry[:, 5] - PWM_NEUTRAL) / PWM_RANGE,
    "pitch_deg_imu": telemetry[:, 1],
    "omega_imu": telemetry[:, 2],
    "omega_dot_imu": telemetry[:, 3],
    "ax_body_imu": telemetry[:, 4],
    "ros_receipt_delay_s": receipt_delay,
})
sync_path = BAG_PATH / f"rls_synchronized_{FILE_NAME}.csv"
sync.to_csv(sync_path, index=False)

# ============================================================
# DERIVATIVES FROM STATE ESTIMATES
# ============================================================
# Use local polynomial derivatives on approximately uniform 50 Hz samples.
# Do not smooth across separate selected intervals or significant data gaps.
training_parts = []
dt = np.diff(t)
median_sample_dt = np.median(dt)
cut = np.flatnonzero(dt > max(0.06, 3.0 * median_sample_dt)) + 1
starts = np.r_[0, cut]
ends = np.r_[cut, len(sync)]

for start, end in zip(starts, ends):
    part = sync.iloc[start:end].copy()
    if len(part) < POLYORDER + 3:
        continue
    local_t = part["time_s"].to_numpy()
    sample_dt = np.median(np.diff(local_t))
    window = max(POLYORDER + 3, int(round(WINDOW_SECONDS / sample_dt)))
    if window % 2 == 0:
        window += 1
    if window > len(part):
        window = len(part) if len(part) % 2 else len(part) - 1
    if window <= POLYORDER:
        continue

    # Smooth with a polynomial on the actual irregular timestamps.
    # For each sample, fit a centered local polynomial and take its derivative.
    half = window // 2
    v = part["v"].to_numpy()
    omega = part["omega"].to_numpy()
    v_dot = np.empty(len(part))
    omega_dot = np.empty(len(part))
    for i in range(len(part)):
        lo = min(max(i - half, 0), len(part) - window)
        hi = lo + window
        tau = local_t[lo:hi] - local_t[i]
        v_dot[i] = np.polynomial.polynomial.polyfit(tau, v[lo:hi], POLYORDER)[1]
        omega_dot[i] = np.polynomial.polynomial.polyfit(tau, omega[lo:hi], POLYORDER)[1]
    part["v_dot"] = v_dot
    part["omega_dot"] = omega_dot
    part["segment_id"] = len(training_parts)
    training_parts.append(part)

if not training_parts:
    raise RuntimeError("Not enough continuous data to estimate derivatives")
training = pd.concat(training_parts, ignore_index=True)
training_path = BAG_PATH / f"rls_training_{FILE_NAME}.csv"
training.to_csv(training_path, index=False)

print(f"Synchronized CSV: {sync_path}")
print(f"Training CSV:     {training_path}")
print(f"Clock mapping: ROS = {a:.10f} * ESP_seconds + {b:.6f}")
print(f"Estimated telemetry interval: {np.median(np.diff(t)):.5f} s")
print(f"ROS receipt residual median: {np.median(receipt_delay)*1000:.2f} ms")
print("Warning: absolute clock offset includes unknown minimum transport latency")
print("Warning: acceleration targets are derivatives of filtered KF states")
print("Warning: actuator delay has NOT been identified or compensated")

# ============================================================
# DIAGNOSTIC PLOTS
# ============================================================
if SHOW_PLOTS:
    fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
    axes[0].plot(sync["time_s"], sync["pwm"])
    axes[0].set_ylabel("PWM (us)")
    axes[1].plot(sync["time_s"], np.rad2deg(sync["theta"]), label="KF")
    axes[1].plot(sync["time_s"], sync["pitch_deg_imu"], alpha=0.6, label="IMU")
    axes[1].set_ylabel("Pitch (deg)")
    axes[1].legend()
    axes[2].plot(training["time_s"], training["omega_dot"], label="KF derivative")
    axes[2].plot(sync["time_s"], sync["omega_dot_imu"], alpha=0.6, label="IMU filtered")
    axes[2].set_ylabel("Pitch accel (rad/s²)")
    axes[2].legend()
    axes[3].plot(training["time_s"], training["v_dot"], label="KF velocity derivative")
    axes[3].plot(sync["time_s"], sync["ax_body_imu"], alpha=0.6, label="IMU body ax")
    axes[3].set_ylabel("Acceleration (m/s²)")
    axes[3].set_xlabel("Relative ROS bag time (s)")
    axes[3].legend()
    for ax in axes:
        ax.grid(True)
    fig.tight_layout()
    plt.show()
