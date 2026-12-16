#!/usr/bin/env python3
"""Four-state Kalman filter receiving OptiTrack directly through NatNetClient.

OptiTrack: rigid-body x position directly from Motive; velocity estimated here.
Telemetry: [time_us, pitch_deg, pitch_rate_rad_s, pitch_accel, ax_body, pwm].
Output: [x, v, theta, omega, covariance_4x4_row_major, ros_time_s].

State: [x, v, theta, omega]. x starts at zero. Pitch and rate come from the IMU.
Only telemetry pitch_deg and pitch_rate are used; the other fields are ignored.
With this constant-velocity/rate model and direct measurements, the filter is
linear. Body-axis acceleration is not treated as world-axis acceleration.
"""

import math
import threading
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from std_msgs.msg import Float64MultiArray

from NatNetClient import NatNetClient


# ============================================================
# SETTINGS
# ============================================================

CLIENT_IP = "192.168.0.73"
SERVER_IP = "192.168.0.4"
ROBOT_ID = 810
USE_MULTICAST = True

TELEMETRY_TOPIC = "/car/telemetry"
STATE_TOPIC = "/car/estimated_state"
PUBLISH_HZ = 50.0

POSITION_STD = 0.005                  # m
PITCH_STD = math.radians(1.0)          # rad
PITCH_RATE_STD = 0.08                 # rad/s
LINEAR_ACCEL_PSD = 10.0               # Process noise, m^2/s^3
ANGULAR_ACCEL_PSD = 25.0              # Process noise, rad^2/s^3


class CarStateEstimator(Node):
    def __init__(self):
        super().__init__("car_state_estimator")
        self.state = np.zeros(4)
        self.P = np.diag([POSITION_STD**2, 1.0, PITCH_STD**2, PITCH_RATE_STD**2])
        self.last_time = time.monotonic()
        self.x_origin = None
        self.have_imu = False
        self.optitrack_lock = threading.Lock()
        self.optitrack_position = None

        qos = QoSProfile(depth=20, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.car_sub = self.create_subscription(Float64MultiArray, TELEMETRY_TOPIC, self.telemetry_callback, qos)
        self.publisher = self.create_publisher(Float64MultiArray, STATE_TOPIC, 10)
        #self.create_timer(1.0 / PUBLISH_HZ, self.publish_callback)

        self.streaming_client = NatNetClient()
        self.streaming_client.set_client_address(CLIENT_IP)
        self.streaming_client.set_server_address(SERVER_IP)
        self.streaming_client.set_use_multicast(USE_MULTICAST)
        self.streaming_client.rigid_body_listener = self.optitrack_callback
        if not self.streaming_client.run():
            self.destroy_node()
            raise RuntimeError("NatNetClient failed to start; check IP addresses and Motive streaming")

    def predict(self):
        now = time.monotonic()
        dt = now - self.last_time
        self.last_time = now

        F = np.eye(4)
        F[0, 1] = F[2, 3] = dt
        noise_block = np.array([[dt**3 / 3.0, dt**2 / 2.0], [dt**2 / 2.0, dt]])
        Q = np.zeros((4, 4))
        Q[:2, :2] = LINEAR_ACCEL_PSD * noise_block
        Q[2:, 2:] = ANGULAR_ACCEL_PSD * noise_block

        self.state = F @ self.state
        self.P = F @ self.P @ F.T + Q

    def update(self, measured, predicted, H, R):
        PH = self.P @ H.T
        S = H @ PH + R
        K = np.linalg.solve(S, PH.T).T
        self.state += K @ (measured - predicted)
        A = np.eye(4) - K @ H
        self.P = A @ self.P @ A.T + K @ R @ K.T
        self.P = 0.5 * (self.P + self.P.T)


    def optitrack_callback(self, rigid_id, position, rotation_quaternion):
        if rigid_id != ROBOT_ID:
            return
        x = float(position[0])
        if not math.isfinite(x):
            return

        # NatNet runs in its own thread; the ROS timer performs the filter update.
        with self.optitrack_lock:
            self.optitrack_position = x


    def telemetry_callback(self, msg):
        if len(msg.data) < 6:
            return
        time_us, pitch_deg, pitch_rate, pitch_accel, ax, pwm = msg.data[:6]
        theta = math.radians(pitch_deg)
        omega = float(pitch_rate)
        if not (math.isfinite(theta) and math.isfinite(omega)):
            return

        with self.optitrack_lock:
            position = self.optitrack_position
            self.optitrack_position = None

        self.predict()

        if position is not None:
            if self.x_origin is None:
                self.x_origin = position
                self.state[0] = 0.0
                self.get_logger().info(f"x origin set at {position:.3f} m, publishing {STATE_TOPIC}")

            else:
                H = np.array([[1.0, 0.0, 0.0, 0.0]])
                self.update(np.array([position - self.x_origin]), self.state[:1], H,
                            np.array([[POSITION_STD**2]]))

        if not self.have_imu:
            self.state[2] = theta
            self.state[3] = omega
            self.have_imu = True
        else:
            H = np.zeros((2, 4))
            H[0, 2] = H[1, 3] = 1.0
            self.update(np.array([theta, omega]), self.state[2:4], H,
                        np.diag([PITCH_STD**2, PITCH_RATE_STD**2]))

        if self.x_origin is None:
            return

        out = Float64MultiArray()
        out.data = self.state.tolist() + [                # 0-3: x, v, theta, omega
            self.get_clock().now().nanoseconds * 1e-9,    # 4: ROS time
            time_us,                                      # 5: MCU sample time
            pitch_accel,                                  # 6: raw, RLS target for omega_dot
            ax,                                           # 7: raw body ax
            pwm,                                          # 8: applied PWM
        ]
        self.publisher.publish(out)



    def destroy_node(self):
        try:
            if hasattr(self.streaming_client, "shutdown"):
                self.streaming_client.shutdown()
        finally:
            super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = CarStateEstimator()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
