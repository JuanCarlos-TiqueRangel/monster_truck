#!/usr/bin/env python3

import csv
import math
import time
import threading
from pathlib import Path
from datetime import datetime

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from std_msgs.msg import Float64MultiArray


# ============================================================
# SETTINGS
# ============================================================

RATE_HZ = 50.0                  # the ESP32 stops 100 ms after the last command
PITCH_REF = 0.0                 # drive mode (-10..+10 deg): the ESC gets the PWM below (firmware limit 1300..1700)

# SEQUENCE = [                    # (PWM us, seconds), run once each time you press Enter
#     (1500, 0.5),                # still

#     # 1. forward from rest at 4 levels -> coast -> brake (reverse) at 4 levels -> stop
#     (1550, 1.2), (1500, 0.8), (1450, 2.0), (1500, 0.8),
#     (1600, 1.0), (1500, 0.8), (1400, 2.0), (1500, 0.8),
#     (1625, 0.8), (1500, 0.8), (1350, 2.0), (1500, 0.8),
#     (1650, 0.6), (1500, 0.8), (1300, 2.0), (1500, 1.0),

#     # 2. throttle staircase while moving (speed dependence at part throttle)
#     (1580, 0.6), (1640, 0.5), (1580, 0.5), (1520, 0.5),

#     # 3. brake to a stop
#     (1400, 0.6), (1500, 1.0),
# ]


SEQUENCE = [                    # launches from standstill, longer holds, braking from speed, drive back
    (1500, 0.5),
    (1570, 1.5), (1500, 1.0),                   # threshold from rest (may not move)
    (1600, 1.5), (1350, 1.4), (1500, 1.0),      # launch, hold, brake to a stop
    (1350, 2.0), (1500, 1.5),                   # drive back
    (1625, 1.5), (1300, 1.5), (1500, 1.0),
    (1300, 2.0), (1500, 1.5),
    (1650, 1.5), (1300, 1.8), (1500, 1.0),
    (1300, 2.5), (1500, 1.5),
]

ABORT_PITCH_DEG = -45.0         # nose lifting past this -> neutral for the rest of the run

LOG_DIR = Path(__file__).resolve().parent / "logs"
LOG_COLUMNS = ["t", "mcu_time_us", "x", "v", "pitch", "pitch_rate", "pwm", "ref_cmd_deg"]   # same as train_gp.py


# ============================================================
# GROUND PUBLISHER NODE
# ============================================================

class GroundPublisher(Node):

    def __init__(self):
        super().__init__("ground_publisher")

        self.pub = self.create_publisher(Float64MultiArray, "/mppi/plan", 10)      # [pitch_ref_deg, control_pwm_us]

        qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(Float64MultiArray, "/car/estimated_state", self.state_callback, qos)

        self.pitch_deg = 0.0
        self.t_start = None             # None = idle (neutral)
        self.aborted = False
        self.last_mcu_time = None

        # log in the same format as the MPPI node, so these runs can train the GP
        LOG_DIR.mkdir(exist_ok=True)
        self.log_file = open(LOG_DIR / f"ground_{datetime.now():%Y%m%d_%H%M%S}.csv", "w", newline="")
        self.log = csv.writer(self.log_file)
        self.log.writerow(LOG_COLUMNS)
        self.rows = 0
        self.t0 = time.time()

        self.create_timer(1.0 / RATE_HZ, self.timer_callback)
        threading.Thread(target=self.keyboard_loop, daemon=True).start()

        print("Streaming [0, 1500]. Press S in the serial node, then Enter here to run the sequence.")

    # ========================================================
    # CALLBACKS
    # ========================================================

    def state_callback(self, msg):
        # /car/estimated_state = [x, velocity, pitch, pitch_rate, ros_time, mcu_sample_time, pitch_accl, linear_accl, pwm]
        d = msg.data
        self.pitch_deg = math.degrees(d[2])

        if d[5] == self.last_mcu_time:          # same ESP32 sample twice
            return
        self.last_mcu_time = d[5]

        self.log.writerow([time.time() - self.t0, d[5], d[0], d[1], d[2], d[3], d[8], PITCH_REF])
        self.rows += 1
        if self.rows % 25 == 0:
            self.log_file.flush()

    def keyboard_loop(self):
        while True:
            try:
                input()
            except EOFError:
                return
            self.t_start, self.aborted = time.monotonic(), False
            print("sequence started")

    def current_pwm(self):
        if self.t_start is None or self.aborted:
            return 1500.0

        t = time.monotonic() - self.t_start
        for pwm, duration in SEQUENCE:
            if t < duration:
                return float(pwm)
            t -= duration

        self.t_start = None
        print("sequence done (Enter = run again)")
        return 1500.0

    def timer_callback(self):
        pwm = self.current_pwm()
        if self.t_start is not None and not self.aborted and self.pitch_deg < ABORT_PITCH_DEG:
            self.aborted = True
            print(f"nose lifted past {ABORT_PITCH_DEG:.0f} deg at PWM {pwm:.0f} us: neutral for the rest of this run")
            pwm = 1500.0

        msg = Float64MultiArray()
        msg.data = [PITCH_REF, pwm]
        self.pub.publish(msg)


# ============================================================
# MAIN
# ============================================================

def main(args=None):
    rclpy.init(args=args)
    node = GroundPublisher()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        msg = Float64MultiArray()
        msg.data = [0.0, 1500.0]
        for _ in range(3):
            node.pub.publish(msg)               # neutral; the ESP32 timeout stops it anyway
        node.log_file.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()