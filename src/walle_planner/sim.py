""" Simulated STM32 + rover, so the executive can be tested without hardware.

The firmware part follows Drive_Control_RTOS (Dec 28 version) with the two Dec 29 review fixes (CRC-8, and the
cached reply cleared when the Jetson link is lost): ACK on accept, one final reply per command, duplicate seq
replays the cached reply, REJECTED/BUSY while a move runs except STOP, STOP preempts (ABORTED/PREEMPTED),
500 ms watchdog (ABORTED/LINK_LOST, then commands are REJECTED/NOT_AUTONOMOUS until the link is back), 20 ms loop.

The rover part moves a true pose with calibration errors and heading drift, measures a separate estimated pose
the way the optical flow sensor (distance) + IMU (heading) would, and stops on ultrasonic sensors.
Not modelled: track slip in turns, sensor cone shape beyond 3 rays, acceleration.
"""
from dataclasses import dataclass
import math
import random

import numpy as np

from walle_planner.grid import Grid
from walle_planner.protocol import (
    RANGE_NONE, AbortReason, Cmd, RejectReason, Reply, Sensor, Status, command_parser, encode_reply
)

Pose = tuple[float, float, float]   # x_m, y_m, heading_rad (0 = east, counter-clockwise positive)

# Ultrasonic sensors in the robot frame: (x ahead, y left, axis angle). Front-corner ones angled 20 deg outward.
SENSORS = {
    Sensor.FRONT: (0.49, 0.0, 0.0),
    Sensor.FRONT_LEFT: (0.49, 0.35, math.radians(20)),
    Sensor.FRONT_RIGHT: (0.49, -0.35, math.radians(-20)),
    Sensor.REAR: (-0.49, 0.0, math.pi),
}
_FRONT_SENSORS = (Sensor.FRONT, Sensor.FRONT_LEFT, Sensor.FRONT_RIGHT)
_RAY_STEP_M = 0.02


@dataclass(frozen=True)
class SimParams :
    tick_s: float = 0.02
    forward_mps_per_pct: float = 0.0111   # true speed: 4 km/h at 100 %
    turn_dps_per_pct: float = 0.6         # true turn rate: 60 deg/s at 100 % (a guess until calibrated)
    speed_scale_error: float = 0.0        # true speed = nominal * (1 + error); the executive only knows nominal
    turn_scale_error: float = 0.0
    heading_drift_dps: float = 0.0        # random heading wander while driving straight (std, deg/s)
    flow_scale_error: float = 0.0         # optical flow distance reads (1 + error) x true
    flow_noise: float = 0.0               # extra relative noise on each tick's measured distance
    imu_drift_dps: float = 0.0            # IMU heading random walk (deg per sqrt(s))
    stop_range_m: float = 0.3             # firmware stops when a sensor sees something closer than this (I-25: 1.0 m false-stops on mapped obstacles)
    sensor_period_s: float = 0.06         # how often SensorPoll would read the ultrasonics
    sensor_half_angle_deg: float = 12.0
    watchdog_s: float = 0.5
    drop_reply_probability: float = 0.0   # chance a whole reply frame is lost on the wire
    seed: int = 0


class SimRover :
    """ The STM32 firmware driving a simulated rover. Talk to it with write() / read(); move time with advance(). """

    def __init__(self, truth: Grid, start: Pose, params: SimParams = SimParams()) :
        self.truth = truth                  # every real obstacle: mapped, hidden, and the walls
        self.params = params
        self.rng = random.Random(params.seed)
        self.time_s = 0.0
        self.true_pose = start
        self.estimated_pose = start
        self.true_distance_m = 0.0
        self._parser = command_parser()
        self._out = bytearray()
        self._last_rx_s = -math.inf
        self._autonomous = False
        self._session = False               # has an accepted command (dedupe cache valid)
        self._tracked_seq = 0
        self._last_reply = None
        self._active = None                 # (seq, cmd, speed, duration_ms, start_s)
        self._next_sensor_s = 0.0
        self.replies_dropped = 0
        self.log = []
        self.trace = [(0.0, start, start)]   # (time, true pose, estimated pose) every 0.2 s while moving
        self._trace_ticks = 0

    # --- wire ------------------------------------------------------------------------

    def write(self, data: bytes) -> None :
        for command in self._parser.feed(data) :
            self._receive(command)

    def read(self) -> bytes :
        out = bytes(self._out)
        self._out.clear()
        return out

    def advance(self, seconds: float) -> None :
        """ Run the firmware loop for this long (in 20 ms ticks). """
        end = self.time_s + seconds
        while self.time_s + 1e-12 < end :
            self._tick()

    # --- firmware ----------------------------------------------------------------------

    def _receive(self, command) -> None :
        self._last_rx_s = self.time_s
        if command.cmd == Cmd.HEARTBEAT :
            return
        if self._session and command.seq == self._tracked_seq :
            self._send(self._last_reply)
            return
        if command.cmd > Cmd.ROTATE_CCW :
            self._send(Reply(seq = command.seq, status = Status.REJECTED, reason = RejectReason.INVALID))
            return
        if not self._autonomous :
            self._send(Reply(seq = command.seq, status = Status.REJECTED, reason = RejectReason.NOT_AUTONOMOUS))
            return
        if self._active is not None and command.cmd != Cmd.STOP :
            self._send(Reply(seq = command.seq, status = Status.REJECTED, reason = RejectReason.BUSY))
            return
        if self._active is not None :
            seq = self._active[0]
            self._send(Reply(seq = seq, status = Status.ABORTED, reason = AbortReason.PREEMPTED, elapsed_ms = self._elapsed_ms()))
        self._active = (command.seq, command.cmd, min(command.speed, 100), command.duration_ms, self.time_s)
        self._session = True
        self._tracked_seq = command.seq
        self._last_reply = Reply(seq = command.seq, status = Status.ACK)
        self._send(self._last_reply)

    def _tick(self) -> None :
        p = self.params
        link_ok = self.time_s - self._last_rx_s <= p.watchdog_s
        if not link_ok :
            if self._active is not None :
                self._complete(Status.ABORTED, AbortReason.LINK_LOST)
            self._session = False
        self._autonomous = link_ok

        if self._active is not None :
            seq, cmd, speed, duration_ms, start_s = self._active
            if self._elapsed_ms() >= duration_ms :
                self._complete(Status.DONE, 0)
            else :
                self._move(cmd, speed, p.tick_s)
                if cmd in (Cmd.FORWARD, Cmd.BACKWARD) and self.time_s >= self._next_sensor_s :
                    self._next_sensor_s = self.time_s + p.sensor_period_s
                    hit = self._sensor_hit(_FRONT_SENSORS if cmd == Cmd.FORWARD else (Sensor.REAR,))
                    if hit is not None :
                        self._complete(Status.STOPPED_OBSTACLE, 0, sensor = hit[0], range_mm = hit[1])
        self.time_s += p.tick_s

    def _complete(self, status, reason, sensor = Sensor.NONE, range_mm = RANGE_NONE) -> None :
        seq = self._active[0]
        reply = Reply(seq = seq, status = status, reason = reason, elapsed_ms = min(self._elapsed_ms(), 0xFFFF),
                      sensor_id = sensor, range_mm = range_mm)
        self._send(reply)
        if self._session and self._tracked_seq == seq :
            self._last_reply = reply
        self.log.append((round(self.time_s, 3), "final", seq, int(status), int(reason)))
        self._active = None

    def _elapsed_ms(self) -> int :
        return int(round((self.time_s - self._active[4]) * 1000))

    def _send(self, reply: Reply) -> None :
        if self.rng.random() < self.params.drop_reply_probability :
            self.replies_dropped += 1
            return
        self._out += encode_reply(reply)

    # --- rover ---------------------------------------------------------------------------

    def _move(self, cmd, speed, dt) -> None :
        p = self.params
        x, y, h = self.true_pose
        ex, ey, eh = self.estimated_pose
        ds, dh = 0.0, 0.0
        if cmd in (Cmd.FORWARD, Cmd.BACKWARD) :
            ds = p.forward_mps_per_pct * speed * (1 + p.speed_scale_error) * dt * (1 if cmd == Cmd.FORWARD else -1)
            dh = math.radians(self.rng.gauss(0.0, p.heading_drift_dps)) * dt
        elif cmd in (Cmd.ROTATE_CW, Cmd.ROTATE_CCW) :
            dh = math.radians(p.turn_dps_per_pct * speed * (1 + p.turn_scale_error)) * dt * (1 if cmd == Cmd.ROTATE_CCW else -1)
        h_mid = h + dh / 2
        self.true_pose = (x + ds * math.cos(h_mid), y + ds * math.sin(h_mid), _wrap(h + dh))
        self.true_distance_m += abs(ds)
        self._trace_ticks += 1

        measured_ds = ds * (1 + p.flow_scale_error + self.rng.gauss(0.0, p.flow_noise))
        measured_dh = dh + math.radians(self.rng.gauss(0.0, p.imu_drift_dps)) * math.sqrt(dt)
        eh_mid = eh + measured_dh / 2
        self.estimated_pose = (ex + measured_ds * math.cos(eh_mid), ey + measured_ds * math.sin(eh_mid), _wrap(eh + measured_dh))
        if self._trace_ticks % 10 == 0 :
            self.trace.append((self.time_s, self.true_pose, self.estimated_pose))

    def _sensor_hit(self, sensors) -> tuple[int, int] | None :
        """ (sensor id, range in mm) of the nearest thing closer than stop_range_m, or None. Three rays per cone. """
        p = self.params
        x, y, h = self.true_pose
        steps = np.arange(1, int(p.stop_range_m / _RAY_STEP_M) + 1) * _RAY_STEP_M
        best = None
        for sid in sensors :
            sx, sy, sa = SENSORS[sid]
            ox = x + sx * math.cos(h) - sy * math.sin(h)
            oy = y + sx * math.sin(h) + sy * math.cos(h)
            for offset in (-p.sensor_half_angle_deg, 0.0, p.sensor_half_angle_deg) :
                a = h + sa + math.radians(offset)
                hits = np.nonzero(self.truth.clearance_at(ox + steps * math.cos(a), oy + steps * math.sin(a)) <= 0)[0]
                if hits.size :
                    r = int(round(steps[hits[0]] * 1000))
                    if best is None or r < best[1] :
                        best = (int(sid), r)
        return best


class SimClock :
    """ Virtual time: sleeping runs the simulated firmware instead of waiting. """

    def __init__(self, rover: SimRover) :
        self.rover = rover

    def now(self) -> float :
        return self.rover.time_s

    def sleep(self, seconds: float) -> None :
        self.rover.advance(seconds)


class SimLink :
    def __init__(self, rover: SimRover) :
        self.rover = rover

    def write(self, data: bytes) -> None :
        self.rover.write(data)

    def read(self) -> bytes :
        return self.rover.read()


class SimPose :
    """ What the optical flow + IMU would report: the estimated pose, not the truth. """

    def __init__(self, rover: SimRover) :
        self.rover = rover

    def pose(self) -> Pose :
        return self.rover.estimated_pose


def _wrap(angle: float) -> float :
    return (angle + math.pi) % (2 * math.pi) - math.pi
