
#!/usr/bin/env python3

import math
import serial
import threading
import rclpy

from rclpy.node import Node
from std_msgs.msg import Bool, Int32, Float64MultiArray


# ============================================================
# SETTINGS
# ============================================================

PORT = "/dev/ttyACM0"
BAUD = 115200
READ_PERIOD = 0.004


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

        # self.pid_sub = self.create_subscription(
        #     Bool, "/car/pid_enable", self.pid_callback, 10
        # )

        # self.mppi_sub = self.create_subscription(
        #     Int32, "/car/mppi_pwm", self.mppi_callback, 10
        # )

        self.timer = self.create_timer(READ_PERIOD, self.serial_callback)

        threading.Thread(target=self.keyboard_loop, daemon=True).start()

        self.get_logger().info(f"Connected to {PORT}")


    def keyboard_loop(self):
        """S + Enter starts. X + Enter, or just Enter, stops."""
        while True:
            try:
                command = input().strip().upper()
            except EOFError:  # no terminal, e.g. under ros2 launch
                return

            if command == "":
                command = "X"

            if command in ("S", "X"):
                try:
                    self.ser.write(command.encode("ascii"))
                except (serial.SerialException, OSError) as e:
                    self.get_logger().error(f"Command failed: {e}")


    # ============================================================
    # COMMANDS
    # ============================================================

    def pid_callback(self, msg):
        try:
            self.ser.write(b"S" if msg.data else b"X")
        except (serial.SerialException, OSError) as e:
            self.get_logger().error(f"PID command failed: {e}")


    def mppi_callback(self, msg):
        if not 1000 <= msg.data <= 2000:
            return

        try:
            self.ser.write(f"M,{msg.data}\n".encode("ascii"))
        except (serial.SerialException, OSError) as e:
            self.get_logger().error(f"MPPI command failed: {e}")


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

                if len(fields) != 6:
                    continue

                try:
                    values = [float(field.strip()) for field in fields]
                except ValueError:
                    continue

                if not all(math.isfinite(v) for v in values):
                    continue

                time_us, pitch_deg, pitch_rate, pitch_accel, ax, pwm = values

                if not 0 <= time_us <= 4294967295:
                    continue

                msg = Float64MultiArray()
                msg.data = [
                    time_us,
                    pitch_deg,
                    pitch_rate,
                    pitch_accel,
                    ax,
                    pwm
                ]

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
            node.ser.write(b"X")
        except (serial.SerialException, OSError):
            pass

        node.ser.close()
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
