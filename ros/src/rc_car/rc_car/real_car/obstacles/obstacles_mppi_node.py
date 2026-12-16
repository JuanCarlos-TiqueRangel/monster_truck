#!/usr/bin/env python3

import sys
import csv
import math
import time
from pathlib import Path
from datetime import datetime
import numpy as np
import threading
import shutil

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from rclpy.executors import MultiThreadedExecutor
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from std_msgs.msg import Float64, Float64MultiArray



# ============================================================
# PATHS
# ============================================================

_ROOT = Path(__file__).resolve().parent

for _sub in ("mppi", "gp", "rls"):
    _path = str(_ROOT / _sub)

    if _path not in sys.path:
        sys.path.insert(0, _path)

from params_mppi import WheelieParams, MPPIConfig, ABConfig
from rls import nominal_rls_parameters, FirmwarePID, valid_reference, ROLLOUT
from mppi_numba import MPPINumba
from simple_svgp import SVGPRegressor
from train_gp import LOG_COLUMNS


# ============================================================
# SETTINGS
# ============================================================

GOAL_X = ABConfig.goal_x                 # B (m), A = 0
GOAL_TOL_X, GOAL_TOL_V = 0.15, 0.10      # episode ends at B: |x - B| < 0.10 m and |v| < 0.1 m/s
GP_FILE = _ROOT / "gp" / "svgp_latest.pt"                     # used if it exists (python3 train_gp.py ...)
LOG_DIR = _ROOT / "logs"                                       # one CSV per run = the GP training data


# ============================================================
# MPPI CONTROLLER NODE
# ============================================================

class MPPIControllerNode(Node):

    def __init__(self):
        super().__init__("mppi_controller")

        self.p = WheelieParams()
        self.cfg = MPPIConfig()

        gp = SVGPRegressor.load(GP_FILE) if GP_FILE.exists() else None
        self.get_logger().info(f"GP: {GP_FILE if gp is not None else 'none (RLS only)'}")

        self.controller = MPPINumba(self.p, self.cfg, nominal_rls_parameters(), gp=gp, integrator="rk4")
        ROLLOUT.latency_steps = 1               # the reference published now acts from the next ESP32 sample

        # Copy of the ESP32 PID: the rollouts start with the PID integral and the last PWMs the ESP32 has
        self.pid = FirmwarePID()
        self.pid_before = self.pid.state()
        self.pwm_hist = [1500.0] * 6            # P_k, P_k-1, ..., P_k-5 (latest first)
        self.pid_mismatch = 0
        self.ref_cmd = 0.0                      # last pitch reference sent (deg)
        self.pwm_cmd = 1500.0                   # last throttle sent (us)
        self.state = None
        self.last_mcu_time = None

        # Episode log, written row by row (a crash or a USB drop keeps the data)
        LOG_DIR.mkdir(exist_ok=True)
        stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
        self.log_file = open(LOG_DIR / f"episode_{stamp}.csv", "w", newline="")
        self.log = csv.writer(self.log_file)
        self.log.writerow(LOG_COLUMNS)
        self.rows = 0
        self.t0 = time.time()

        # What MPPI expected at every solve (one row per solve) + the GP this episode drove with
        self.plan_file = open(LOG_DIR / f"plan_{stamp}.csv", "w", newline="", buffering=1)
        self.plan_log = csv.writer(self.plan_file)
        self.plan_log.writerow(["mcu_time_us", "solve_ms", "ref_cmd_deg", "pwm_cmd"]
                               + [f"v{j}" for j in range(self.cfg.N + 1)] + [f"pitch{j}" for j in range(self.cfg.N + 1)])
        if gp is not None:
            shutil.copy(GP_FILE, LOG_DIR / f"gp_{stamp}.pt")

        self.lock, self.done = threading.Lock(), False

        qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(Float64MultiArray, "/car/estimated_state", self.state_callback, qos, callback_group=MutuallyExclusiveCallbackGroup())
        self.cmd_pub = self.create_publisher(Float64MultiArray, "/mppi/plan", 10)         # [pitch_ref, pwm] -> "C" line
        self.plan_pub = self.create_publisher(Float64MultiArray, "/mppi/plan_viz", 10)    # for mppi_plan_plotter.py
        self.create_timer(self.cfg.dt, self.control_callback, callback_group=MutuallyExclusiveCallbackGroup())

    # ========================================================
    # CALLBACKS
    # ========================================================

    def state_callback(self, msg):              # own thread: every ESP32 sample is logged, even during a solve
        with self.lock:
            self._state(msg)

    def _state(self, msg):
        # /car/estimated_state = [x, velocity, pitch, pitch_rate, ros_time, mcu_sample_time, pitch_accl, linear_accl, pwm]
        d = msg.data

        if d[5] == self.last_mcu_time:          # same ESP32 sample twice
            return
        self.last_mcu_time = d[5]

        x, v, pitch, pitch_rate, pwm = d[0], d[1], d[2], d[3], d[8]
        self.state = np.array([x, v, pitch, pitch_rate])

        # Step the PID copy with this sample and the reference the ESP32 has (the last one sent)
        self.pid_before = self.pid.state()
        pwm_copy = self.pid.step(math.degrees(pitch), math.floor(d[5] / 1000.0), pitch_rate, self.ref_cmd)

        # ESP32 at 1500 while the copy throttles: its PID is not running (no S yet, X or timeout)
        self.pid_mismatch = self.pid_mismatch + 1 if (pwm == 1500 and abs(pwm_copy - pwm) > 1) else 0
        if self.pid_mismatch >= 3:
            self.pid.reset()

        self.pwm_hist = [pwm] + self.pwm_hist[:5]

        self.log.writerow([time.time() - self.t0, d[5], x, v, pitch, pitch_rate, pwm, self.ref_cmd])
        self.rows += 1
        if self.rows % 25 == 0:
            self.log_file.flush()

    def control_callback(self):
        if self.state is None or self.done:
            return
        with self.lock:                          # one consistent snapshot of the latest sample
            state, pid_before, pwm_hist, mcu = self.state.copy(), self.pid_before, list(self.pwm_hist), self.last_mcu_time



        # At B: neutral and end the episode
        # if abs(state[0] - GOAL_X) < GOAL_TOL_X and abs(state[1]) < GOAL_TOL_V:
        if state[0] >= GOAL_X:
            self.send(0.0, 1500.0)
            print(f"reached B: x={state[0]:.2f} m")
            self.done = True
            return

        ROLLOUT.set_initial(pid_before, pwm_hist, self.ref_cmd)

        t = time.perf_counter()
        u, info = self.controller.solve(state, GOAL_X, np.array([self.ref_cmd, self.pwm_cmd]))
        solve_ms = 1e3 * (time.perf_counter() - t)

        # if self.controller.gp is None:                          # no-GP test: wait as long as a GP solve takes
        #     time.sleep(max(0.0, 0.052 - solve_ms / 1e3))

        step_ms = 1e3 * (time.perf_counter() - t)

        self.ref_cmd = valid_reference(u[0])                                 # 0 = drive mode, -62..-55 = wheelie
        self.pwm_cmd = float(np.clip(round(u[1]), ABConfig.pwm_min, ABConfig.pwm_max)) if self.ref_cmd >= -10.0 else 1500.0
        self.send(self.ref_cmd, self.pwm_cmd)

        # Chosen plan for mppi_plan_plotter.py: [t, dt, N, ref_pid(N), pitch_deg(N+1), speed(N+1), pwm(N)]
        pred = self.controller.last_prediction
        plan = Float64MultiArray()
        plan.data = ([time.time() - self.t0, self.cfg.dt, float(self.cfg.N)]
                     + pred["ref_pid_deg"].tolist() + pred["theta_deg"].tolist()
                     + pred["v"].tolist() + pred["pwm"].tolist())
        self.plan_pub.publish(plan)

        self.plan_log.writerow([mcu, solve_ms, self.ref_cmd, self.pwm_cmd] + pred["v"].tolist() + pred["theta_deg"].tolist())

        print(f"x={state[0]:5.2f}  v={state[1]:+5.2f}  pitch={math.degrees(state[2]):+6.1f}°  "
              f"ref={self.ref_cmd:+5.1f}°  pwm_cmd={self.pwm_cmd:.0f}  esc={pwm_hist[0]:.0f}  solve={solve_ms:4.1f} ms  step={step_ms:4.1f} ms")

    def send(self, ref_deg, pwm_us):
        msg = Float64MultiArray()
        msg.data = [float(ref_deg), float(pwm_us)]
        self.cmd_pub.publish(msg)


# ============================================================
# MAIN
# ============================================================

def main(args=None):
    rclpy.init(args=args)
    node = MPPIControllerNode()
    ex = MultiThreadedExecutor(num_threads=2)
    ex.add_node(node)
    try:
        while rclpy.ok() and not node.done:
            ex.spin_once(timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        ex.shutdown()
        node.send(0.0, 1500.0)                  # neutral, drive mode
        node.log_file.close()
        node.plan_file.close()        
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()