#!/usr/bin/env python3
"""Live plots of [x, v, theta, omega] from /car/estimated_state.

Input angles are radians. Plots display degrees and degrees/second.
Time is elapsed host receive time. Change SETTINGS below, then run in a
terminal with ROS 2 sourced and a graphical desktop available.
Uses TkAgg; on Ubuntu install Tk support with: sudo apt install python3-tk
"""

import math
import threading
import time
from collections import deque

import matplotlib

matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from std_msgs.msg import Float64MultiArray


# ============================================================
# SETTINGS
# ============================================================

STATE_TOPIC = "/car/estimated_state"
HISTORY_SECONDS = 30.0
PLOT_HZ = 20.0


class CarStatePlotter(Node):
    def __init__(self):
        super().__init__("car_state_plotter")
        self.samples = deque()
        self.lock = threading.Lock()
        self.start_time = None

        qos = QoSProfile(depth=20, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(Float64MultiArray, STATE_TOPIC, self.state_callback, qos)

        self.figure, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True, constrained_layout=True)
        self.axes = axes.ravel()
        self.figure.suptitle(f"Car state | {STATE_TOPIC}")
        titles = ("Position", "Linear velocity", "Pitch", "Pitch rate")
        labels = ("x (m)", "v (m/s)", "theta (deg)", "omega (deg/s)")
        colors = ("tab:blue", "tab:green", "tab:orange", "tab:red")
        self.lines = []
        for axis, title, label, color in zip(self.axes, titles, labels, colors):
            line, = axis.plot([], [], color=color, linewidth=1.7)
            axis.set_title(title)
            axis.set_ylabel(label)
            axis.set_xlim(0.0, HISTORY_SECONDS)
            axis.grid(True, alpha=0.3)
            axis.margins(y=0.15)
            axis.ticklabel_format(axis="y", useOffset=False)
            self.lines.append(line)
        self.axes[2].set_xlabel("Time (s)")
        self.axes[3].set_xlabel("Time (s)")


    def state_callback(self, msg):
        if len(msg.data) < 4:
            return
        x, v, theta, omega = msg.data[:4]
        if not (math.isfinite(x) and math.isfinite(v) and math.isfinite(theta) and math.isfinite(omega)):
            return

        now = time.monotonic()
        with self.lock:
            if self.start_time is None:
                self.start_time = now
            t = now - self.start_time
            self.samples.append((t, x, v, math.degrees(theta), math.degrees(omega)))
            while t - self.samples[0][0] > HISTORY_SECONDS:
                self.samples.popleft()


    def update_plot(self):
        with self.lock:
            samples = list(self.samples)
        if not samples:
            return self.lines

        data = np.asarray(samples)
        latest_time = data[-1, 0]
        left = max(0.0, latest_time - HISTORY_SECONDS)
        right = max(HISTORY_SECONDS, latest_time)
        for index, (axis, line) in enumerate(zip(self.axes, self.lines)):
            line.set_data(data[:, 0], data[:, index + 1])
            axis.set_xlim(left, right)
            axis.relim()
            axis.autoscale_view(scalex=False, scaley=True)
        return self.lines

    def spin_ros(self):
        try:
            rclpy.spin(self)
        except ExternalShutdownException:
            pass


def main(args=None):
    rclpy.init(args=args)
    node = None
    ros_thread = None
    try:
        plt.ion()
        node = CarStatePlotter()
        ros_thread = threading.Thread(target=node.spin_ros, daemon=True)
        ros_thread.start()
        plt.show(block=False)
        while rclpy.ok() and plt.fignum_exists(node.figure.number):
            node.update_plot()
            node.figure.canvas.draw_idle()
            plt.pause(1.0 / PLOT_HZ)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            plt.close(node.figure)
        if rclpy.ok():
            rclpy.shutdown()
        if ros_thread is not None:
            ros_thread.join()
        if node is not None:
            node.destroy_node()


if __name__ == "__main__":
    main()
