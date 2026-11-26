
#!/usr/bin/env python3

from pathlib import Path
import pandas as pd

import matplotlib.pyplot as plt
import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message


# ============================================================
# SETTINGS
# ============================================================

FILE_NAME = "exp_024"
BAG_PATH = Path(f"/ros_ws/src/rc_car/rc_car/real_car/wheelie/rosbags/{FILE_NAME}")

# Time intervals to KEEP (seconds)
TIME_INTERVALS = [
    (0.35, 300.25),
]



TELEMETRY_TOPIC = "/car/telemetry"
ESTIMATED_TOPIC = "/car/estimated_state"

TELEMETRY_LABELS = [
    "Time (us)",
    "Pitch (deg)",
    "Pitch rate",
    "Pitch acceleration",
    "Acceleration X",
    "PWM",
]

# ============================================================
# READ ROSBAG
# ============================================================

reader = rosbag2_py.SequentialReader()

storage_options = rosbag2_py.StorageOptions(
    uri=str(BAG_PATH),
    storage_id="mcap",
)

converter_options = rosbag2_py.ConverterOptions(
    input_serialization_format="cdr",
    output_serialization_format="cdr",
)

reader.open(storage_options, converter_options)

topic_types = {
    topic.name: topic.type
    for topic in reader.get_all_topics_and_types()
}

topics = [TELEMETRY_TOPIC, ESTIMATED_TOPIC]

for topic in topics:
    if topic not in topic_types:
        raise RuntimeError(f"Topic not found: {topic}")

message_types = {
    topic: get_message(topic_types[topic])
    for topic in topics
}

timestamps = {topic: [] for topic in topics}
measurements = {topic: [] for topic in topics}

while reader.has_next():
    topic, data, timestamp = reader.read_next()

    if topic not in topics:
        continue

    msg = deserialize_message(data, message_types[topic])

    timestamps[topic].append(timestamp * 1e-9)
    measurements[topic].append(list(msg.data))

# ============================================================
# PREPARE DATA
# ============================================================

for topic in topics:
    if not measurements[topic]:
        raise RuntimeError(f"No messages recorded for {topic}")

    timestamps[topic] = np.asarray(timestamps[topic])
    measurements[topic] = np.asarray(measurements[topic])

t0 = min(timestamps[topic][0] for topic in topics)

for topic in topics:
    timestamps[topic] -= t0

telemetry = measurements[TELEMETRY_TOPIC]
estimated = measurements[ESTIMATED_TOPIC]

t_telemetry = timestamps[TELEMETRY_TOPIC]
t_estimated = timestamps[ESTIMATED_TOPIC]


# ============================================================
# FILTER DATA BY TIME
# ============================================================

mask_telemetry = np.zeros(len(t_telemetry), dtype=bool)
mask_estimated = np.zeros(len(t_estimated), dtype=bool)

for start, end in TIME_INTERVALS:
    mask_telemetry |= (t_telemetry >= start) & (t_telemetry <= end)
    mask_estimated |= (t_estimated >= start) & (t_estimated <= end)

t_telemetry = t_telemetry[mask_telemetry]
telemetry = telemetry[mask_telemetry]

t_estimated = t_estimated[mask_estimated]
estimated = estimated[mask_estimated]


# ============================================================
# PLOT TELEMETRY
# ============================================================

fig, axes = plt.subplots(
    5, 1, figsize=(12, 11), sharex=True
)

for i, ax in enumerate(axes):
    ax.plot(
        t_telemetry,
        telemetry[:, i + 1],
        linewidth=1.2,
    )

    ax.set_ylabel(TELEMETRY_LABELS[i + 1])
    ax.grid(True)

axes[-1].set_xlabel("Time (s)")
fig.suptitle("Car Telemetry")
fig.tight_layout()

# ============================================================
# PLOT ESTIMATED STATE
# ============================================================

# ============================================================
# PLOT ESTIMATED STATE
# ============================================================

fig, axes = plt.subplots(7, 1, figsize=(12, 10), sharex=True)

# Position
axes[0].plot(t_estimated, estimated[:, 0], label="Estimated Position", color="blue")
axes[0].set_ylabel("Position (m)")
axes[0].legend()
axes[0].grid(True)

# Velocity
axes[1].plot(t_estimated, estimated[:, 1], label="Estimated Velocity", color="green")
axes[1].set_ylabel("Velocity (m/s)")
axes[1].legend()
axes[1].grid(True)

# Pitch
axes[2].plot(t_estimated, estimated[:, 2]*(180/np.pi), label="Estimated Pitch", color="red")
axes[2].set_ylabel("Pitch (deg)")
axes[2].legend()
axes[2].grid(True)

# Pitch Rate
axes[3].plot(t_estimated, estimated[:, 3], label="Estimated Pitch Rate", color="purple")
axes[3].set_ylabel("Pitch Rate (deg/s)")
axes[3].set_xlabel("Time (s)")
axes[3].legend()
axes[3].grid(True)

# Angular acceleration
axes[4].plot(t_estimated, estimated[:, 6]*(180/np.pi), label=r"Estimated $\dot{\omega}$", color="red")
axes[4].set_ylabel(r"$\dot{\omega}$ (deg/s$^2$)")
axes[4].legend()
axes[4].grid(True)

# Linear acceleration
axes[5].plot(t_estimated, estimated[:, 7], label=r"Estimated $\dot{v}$", color="blue")
axes[5].set_ylabel(r"$\dot{v}$ (m/s$^2$)")
axes[5].set_xlabel("Time (s)")
axes[5].legend()
axes[5].grid(True)

# pwm
axes[6].plot(t_estimated, estimated[:, 8], label="pwm", color="purple")
axes[6].set_ylabel("pwm")
axes[6].set_xlabel("Time (s)")
axes[6].legend()
axes[6].grid(True)


fig.suptitle("Estimated State")
fig.tight_layout()


# ============================================================
# EXPORT CSV
# ============================================================

# Telemetry
df_telemetry = pd.DataFrame({
    "time_s": t_telemetry,
    "time_us": telemetry[:, 0],
    "pitch_deg": telemetry[:, 1],
    "pitch_rate": telemetry[:, 2],
    "pitch_accel": telemetry[:, 3],
    "ax": telemetry[:, 4],
    "pwm": telemetry[:, 5],
    "reference": telemetry[:, 6],
})

df_telemetry.to_csv(BAG_PATH / f"telemetry_{FILE_NAME}.csv", index=False)

# Estimated State full
df_estimated = pd.DataFrame({
    "x": estimated[:, 0],
    "velocity": estimated[:, 1],
    "pitch": estimated[:, 2],
    "pitch_rate": estimated[:, 3],
    "ros_time": estimated[:, 4],
    "mcu_sample_time": estimated[:, 5],
    "pitch_accl": estimated[:, 6],
    "linear_accl": estimated[:, 7],
    "pwm": estimated[:, 8],
})

df_estimated.to_csv(BAG_PATH / f"estimated_state_{FILE_NAME}.csv", index=False)

print(f"CSV files saved in: {BAG_PATH}")

plt.show()
