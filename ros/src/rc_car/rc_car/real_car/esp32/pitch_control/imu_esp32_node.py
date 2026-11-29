#!/usr/bin/env python3

import math
import serial
import threading
import rclpy

from rclpy.node import Node
from std_msgs.msg import Bool, Int32, Float64, Float64MultiArray

# Changes from the version you sent are marked NEW or CHANGED.
# The firmware now reads whole lines, so every command ends with "\n".


# ============================================================
# SETTINGS
# ============================================================

PORT = "/dev/ttyACM0"
BAUD = 115200
READ_PERIOD = 0.004
N_FIELDS = 7   # CHANGED: time_us, pitch_deg, pitch_rate, pitch_accel, ax, pwm, setpoint_deg


# ============================================================
# CAR SERIAL NODE
# ============================================================

class CarSerialNode(Node):
    def __init__(self):
        super().__init__("car_serial_node")

        self.ser = serial.Serial(PORT, BAUD, timeout=0, write_timeout=0.02)
        self.rx_buffer = bytearray()

        self.telemetry_pub = self.create_publisher(
            Float64MultiArray, "/car/telemetry", 10
        )

        # NEW: pitch setpoint from MPPI, in degrees (nose up negative)
        self.setpoint_sub = self.create_subscription(
            Float64MultiArray, "/mppi/plan", self.setpoint_callback, 10
        )

        # self.pid_sub = self.create_subscription(
        #     Bool, "/car/pid_enable", self.pid_callback, 10
        # )

        self.timer = self.create_timer(READ_PERIOD, self.serial_callback)

        threading.Thread(target=self.keyboard_loop, daemon=True).start()

        self.get_logger().info(f"Connected to {PORT}")


    def send(self, text):
        """NEW: one place that writes a full command line."""
        try:
            self.ser.write((text + "\n").encode("ascii"))
        except (serial.SerialException, OSError) as e:
            self.get_logger().error(f"Command '{text}' failed: {e}")


    def keyboard_loop(self):
        """S + Enter starts. X + Enter, or just Enter, stops. R,-45 + Enter sets the setpoint."""
        while True:
            try:
                command = input().strip().upper()
            except EOFError:  # no terminal, e.g. under ros2 launch
                return

            if command == "":
                command = "X"

            if command in ("S", "X"):
                self.send(command)                         # CHANGED: newline added
            elif command.startswith("R,"):                 # NEW: setpoint from the keyboard
                try:
                    value = float(command[2:])
                except ValueError:
                    continue
                if math.isfinite(value):
                    self.send(f"R,{value:.2f}")


    # ============================================================
    # COMMANDS
    # ============================================================

    def pid_callback(self, msg):
        self.send("S" if msg.data else "X")                # CHANGED: newline added


    def setpoint_callback(self, msg):                      # msg.data = [pitch_ref_deg, control_pwm_us]
        pitch_ref = msg.data[0]
        control_pwm = msg.data[1]
        self.send(f"C,{pitch_ref:.2f},{control_pwm:.0f}")


    # ============================================================
    # SERIAL READER
    # ============================================================

    def serial_callback(self):
        try:
            n = self.ser.in_waiting
            if n == 0:
                return

            self.rx_buffer.extend(self.ser.read(n))

            while b"\n" in self.rx_buffer:
                raw, _, remaining = self.rx_buffer.partition(b"\n")
                self.rx_buffer = bytearray(remaining)

                fields = raw.decode("utf-8", errors="replace").strip().split(",")

                if len(fields) != N_FIELDS:                # CHANGED: 7 fields
                    continue

                try:
                    values = [float(field.strip()) for field in fields]
                except ValueError:
                    continue

                if not all(math.isfinite(v) for v in values):
                    continue

                time_us = values[0]

                if not 0 <= time_us <= 4294967295:
                    continue

                msg = Float64MultiArray()
                msg.data = values                          # CHANGED: all 7 fields, setpoint last

                self.telemetry_pub.publish(msg)

            if len(self.rx_buffer) > 4096:
                self.rx_buffer.clear()
                self.get_logger().warning("Serial buffer overflow")

        except (serial.SerialException, OSError) as e:
            self.get_logger().error(f"Serial read failed: {e}")


# ============================================================
# MAIN
# ============================================================

def main(args=None):
    rclpy.init(args=args)
    node = CarSerialNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.ser.write(b"X\n")                         # CHANGED: newline, or the stop is ignored
        except (serial.SerialException, OSError):
            pass

        node.ser.close()
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()