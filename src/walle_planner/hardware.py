""" Real-hardware pieces for the executive: the serial link, the wall clock, and pose sources.

The executive only needs three things: link.write()/read(), clock.now()/sleep(), pose_source.pose().
The simulator provides the same three (sim.py), so the executive code is identical on the bench and in simulation.
"""
import math
import time

from walle_planner.protocol import Cmd, Status


class SerialLink :
    """ USB / UART link to the Nucleo. 115200 8N1, non-blocking reads. """

    def __init__(self, port: str, baudrate: int = 115200, serial_module = None) :
        if serial_module is None :
            import serial as serial_module   # pyserial; imported here so the simulator doesn't need it
        self._serial = serial_module.serial_for_url(port, baudrate = baudrate, timeout = 0, write_timeout = 0.1)
        self.bytes_sent = 0
        self.bytes_received = 0
        self.on_bytes = None   # optional logger: on_bytes("tx" | "rx", data)

    def write(self, data: bytes) -> None :
        self._serial.write(data)
        self.bytes_sent += len(data)
        if self.on_bytes is not None :
            self.on_bytes("tx", data)

    def read(self) -> bytes :
        waiting = self._serial.in_waiting
        data = self._serial.read(waiting) if waiting else b""
        self.bytes_received += len(data)
        if data and self.on_bytes is not None :
            self.on_bytes("rx", data)
        return data

    def close(self) -> None :
        self._serial.close()


class RealClock :
    def now(self) -> float :
        return time.monotonic()

    def sleep(self, seconds: float) -> None :
        time.sleep(seconds)


class DeadReckoningPose :
    """
    Fallback pose for dry run #1, until the optical flow + IMU pose exists (I-04, I-27): integrate each finished
    command from the time the firmware says it actually ran (elapsed_ms) and the calibration.
    Open loop: it can't see wheel slip, a wrong calibration or a bump, so errors grow with every move.
    """

    def __init__(self, start, calibration) :
        self._x, self._y, self._h = start
        self.cal = calibration

    def pose(self) :
        return (self._x, self._y, self._h)

    def on_final_reply(self, cmd: int, speed: int, reply) -> None :
        if reply.status not in (Status.DONE, Status.STOPPED_OBSTACLE, Status.ABORTED) :
            return
        seconds = reply.elapsed_ms / 1000.0
        if cmd in (Cmd.FORWARD, Cmd.BACKWARD) :
            ds = self.cal.forward_mps_per_pct * speed * seconds * (1 if cmd == Cmd.FORWARD else -1)
            self._x += ds * math.cos(self._h)
            self._y += ds * math.sin(self._h)
        elif cmd in (Cmd.ROTATE_CW, Cmd.ROTATE_CCW) :
            dh = math.radians(self.cal.turn_dps_per_pct * speed * seconds) * (1 if cmd == Cmd.ROTATE_CCW else -1)
            self._h = (self._h + dh + math.pi) % (2 * math.pi) - math.pi
