#!/usr/bin/env python3

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np


# ============================================================
# SETTINGS
# ============================================================

FILE_NAME = "exp_010"
DATA_PATH = Path(f"/ros_ws/src/rc_car/rc_car/real_car/wheelie/rosbags/{FILE_NAME}")

TELEMETRY_FILE = DATA_PATH / f"telemetry_{FILE_NAME}.csv"
ESTIMATED_FILE = DATA_PATH / f"estimated_state_{FILE_NAME}.csv"


# ============================================================
# LOAD CSV
# ============================================================

telemetry = pd.read_csv(TELEMETRY_FILE)
estimated = pd.read_csv(ESTIMATED_FILE)

t_telemetry = telemetry["ros_time"].to_numpy()
t_estimated = estimated["ros_time"].to_numpy()


# ============================================================
# PLOT TELEMETRY
# ============================================================

fig, axes = plt.subplots(5, 1, figsize=(12, 11), sharex=True)

# Pitch
axes[0].plot(t_telemetry, telemetry["pitch_deg"], color="blue")
axes[0].set_ylabel("Pitch (deg)")
axes[0].grid(True)

# Pitch Rate
axes[1].plot(t_telemetry, telemetry["pitch_rate"], color="green")
axes[1].set_ylabel("Pitch Rate")
axes[1].grid(True)

# Pitch Acceleration
axes[2].plot(t_telemetry, telemetry["pitch_accel"], color="red")
axes[2].set_ylabel("Pitch Accel.")
axes[2].grid(True)

# Linear Acceleration
axes[3].plot(t_telemetry, telemetry["ax"], color="purple")
axes[3].set_ylabel("Accel. X")
axes[3].grid(True)

# PWM
axes[4].plot(t_telemetry, telemetry["pwm"], color="orange")
axes[4].set_ylabel("PWM")
axes[4].set_xlabel("Time (s)")
axes[4].grid(True)

fig.suptitle("Car Telemetry")
fig.tight_layout()


# ============================================================
# PLOT ESTIMATED STATE
# ============================================================

fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)

# Position
axes[0].plot(t_estimated, estimated["x"], color="blue")
axes[0].set_ylabel("Position (m)")
axes[0].grid(True)

# Velocity
axes[1].plot(t_estimated, estimated["velocity"], color="green")
axes[1].set_ylabel("Velocity (m/s)")
axes[1].grid(True)

# Pitch
axes[2].plot(t_estimated, estimated["pitch"] *(180/np.pi), color="red")
axes[2].set_ylabel("Pitch")
axes[2].grid(True)

# Pitch Rate
axes[3].plot(t_estimated, estimated["pitch_rate"], color="purple")
axes[3].set_ylabel("Pitch Rate")
axes[3].set_xlabel("Time (s)")
axes[3].grid(True)

fig.suptitle("Estimated State")
fig.tight_layout()


# ============================================================
# COMPARE MEASURED VS ESTIMATED
# ============================================================

fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)

# Pitch comparison
axes[0].plot(
    t_telemetry,
    telemetry["pitch_deg"],
    label="Measured Pitch",
    color="blue",
    linewidth=1.2,
)

axes[0].plot(
    t_estimated,
    estimated["pitch"]*(180/np.pi),
    label="Estimated Pitch",
    color="red",
    linewidth=1.2,
)

axes[0].set_ylabel("Pitch")
axes[0].legend()
axes[0].grid(True)

# Pitch rate comparison
axes[1].plot(
    t_telemetry,
    telemetry["pitch_rate"],
    label="Measured Pitch Rate",
    color="blue",
    linewidth=1.2,
)

axes[1].plot(
    t_estimated,
    estimated["pitch_rate"],
    label="Estimated Pitch Rate",
    color="red",
    linewidth=1.2,
)

axes[1].set_ylabel("Pitch Rate")
axes[1].set_xlabel("Time (s)")
axes[1].legend()
axes[1].grid(True)

fig.suptitle("Measured vs Estimated States")
fig.tight_layout()

plt.show()