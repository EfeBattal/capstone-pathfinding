""" Executive: carries out a MissionPlan on the rover, one command at a time, closing the loop on the measured pose.

For each item in the planned order:
  1. find a path from the robot's MEASURED position to the item's approach cells (live grid: runtime obstacles,
     collected items removed), smooth it, and drive it point by point: turn to face the point, drive straight,
     re-read the pose, correct if it is off by more than the tolerance
  2. final approach: face the item, drive straight to the pick distance
  3. pick: call on_pick() (the dry run waits for a keypress there)
  4. back off the same distance, remove the item's disk from the grid
Then drive home.

Obstacle stop from the STM32: if the detection point is a known obstacle, it was a false stop (log it); otherwise
add a blocked disk there. Either way, back up until the robot stands in a free cell, then replan the leg.
Links: every command gets a new seq (random start); while waiting it sends heartbeats every 200 ms; a missing ACK
or final reply is fixed by resending the SAME frame (the firmware replays its cached reply). It never resends an
older seq once a newer one has been sent.
"""
from dataclasses import dataclass, field
import math
import random

from walle_planner.approach import pick_distance
from walle_planner.config import Config
from walle_planner.grid import build_grid
from walle_planner.planner import MissionPlan
from walle_planner.protocol import Cmd, Command, MAX_DURATION_MS, Reply, Sensor, Status, encode_command, reply_parser
from walle_planner.search import GridGraph, SearchError, find_path
from walle_planner.waypoints import segment_is_clear, smooth
from walle_planner.world import World

_SENSORS = {   # (x ahead, y left, axis angle) in the robot frame; must match where the sensors are mounted
    Sensor.FRONT: (0.49, 0.0, 0.0),
    Sensor.FRONT_LEFT: (0.49, 0.35, math.radians(20)),
    Sensor.FRONT_RIGHT: (0.49, -0.35, math.radians(-20)),
    Sensor.REAR: (-0.49, 0.0, math.pi),
}


class ExecutiveError(RuntimeError) :
    """ The mission can't continue (link dead, robot boxed in, firmware refuses commands). """


class _ObstacleStop(Exception) :
    def __init__(self, reply: Reply) :
        super().__init__(f"stopped by sensor {reply.sensor_id} at {reply.range_mm} mm")
        self.reply = reply


class _Unreachable(Exception) :
    pass


@dataclass(frozen=True)
class DriveCalibration :
    """ What the executive believes: speed per command %. Measured on the real floor with the calibration run. """
    forward_mps_per_pct: float = 0.0111
    turn_dps_per_pct: float = 0.6


@dataclass(frozen=True)
class ExecutiveSettings :
    drive_speed_pct: int = 30
    turn_speed_pct: int = 30
    approach_speed_pct: int = 15
    heading_tolerance_deg: float = 3.0     # for turns on the spot with no long drive after them
    min_heading_tolerance_deg: float = 0.5 # turns can't be finer than ~0.4 deg (20 ms ticks at 30 %)
    lateral_tolerance_m: float = 0.04      # max sideways drift a heading error may cause over one segment
    max_segment_m: float = 2.0             # long legs are driven in segments, re-aiming between them
    position_tolerance_m: float = 0.04     # must stay below the 0.05 m item-disk margin and the 0.15 m obstacle margin
    max_corrections: int = 3
    ack_timeout_s: float = 0.3
    final_margin_s: float = 1.0
    max_resends: int = 5
    heartbeat_period_s: float = 0.2
    poll_s: float = 0.02
    unmapped_disk_m: float = 1.27          # largest unmapped obstacle (1.0 m) + cone uncertainty (0.27 m)
    known_obstacle_tolerance_m: float = 0.30
    max_backup_m: float = 3.0           # most the robot reverses out of a new obstacle's disk, along its own track
    track_moves: int = 64               # straight moves remembered for retracing
    max_detours_per_leg: int = 3
    seed: int | None = None                # for the random first seq; None = truly random


@dataclass
class MissionResult :
    picked: list = field(default_factory = list)      # item ids, in order
    skipped: list = field(default_factory = list)     # (item id, reason)
    detours: int = 0
    false_stops: int = 0
    commands: int = 0
    resends: int = 0
    events: list = field(default_factory = list)      # (time_s, kind, details) for the log
    returned_home: bool = False


class Executive :

    def __init__(self, cfg: Config, world: World, plan: MissionPlan, link, clock, pose_source, *,
                 calibration: DriveCalibration = DriveCalibration(), settings: ExecutiveSettings = ExecutiveSettings(),
                 on_pick = None) :
        self.cfg = cfg
        self.world = world
        self.plan = plan
        self.link = link
        self.clock = clock
        self.pose_source = pose_source
        self.cal = calibration
        self.s = settings
        self.on_pick = on_pick if on_pick is not None else (lambda item_id, pose : None)
        self.grid = build_grid(cfg, world)
        self._graph = GridGraph(self.grid)
        self._items = {item.id: item for item in world.items}
        self._approaches = dict(zip(plan.table.node_ids[1:], plan.table.cells[1:]))
        self._home_cell = plan.table.cells[0][0]
        self._unmapped = 0
        self._track = []                # (x, y, heading, cmd) at the start of each recent straight move
        self.result = MissionResult()
        self.channel = CommandChannel(link, clock, settings, on_final = self._on_final)

    # --- mission ---------------------------------------------------------------------------

    def run(self) -> MissionResult :
        self._event("start", pose = self._pose())
        try :
            self.channel.wake()
            for item_id in self.plan.tour.item_ids :
                try :
                    self._collect(item_id)
                except _Unreachable as err :
                    self.result.skipped.append((item_id, str(err)))
                    self._event("skip", item = item_id, reason = str(err))
            try :
                self._go_to_cells((self._home_cell,))
                self.result.returned_home = True
            except _Unreachable as err :
                self._event("home_unreachable", reason = str(err))
            self._event("end", pose = self._pose())
        finally :
            self.result.commands = self.channel.commands
            self.result.resends = self.channel.resends
        return self.result

    def command(self, cmd: int, speed: int, duration_ms: int) -> Reply :
        return self.channel.command(cmd, speed, duration_ms)

    def _on_final(self, cmd: int, speed: int, reply: Reply) -> None :
        hook = getattr(self.pose_source, "on_final_reply", None)
        if hook is not None :
            hook(cmd, speed, reply)   # dead-reckoning pose integrates what actually ran
        self._event("reply", seq = reply.seq, cmd = int(cmd), status = int(reply.status), reason = int(reply.reason),
                    elapsed_ms = reply.elapsed_ms, sensor = reply.sensor_id, range_mm = reply.range_mm)

    def _collect(self, item_id: str) -> None :
        item = self._items[item_id]
        for _ in range(self.s.max_detours_per_leg + 1) :
            self._go_to_cells(self._approaches[item_id])
            x, y, _ = self._pose()
            distance = math.hypot(item.x_m - x, item.y_m - y)
            move = distance - pick_distance(self.cfg)
            heading = math.atan2(item.y_m - y, item.x_m - x)
            try :
                self._turn_to(heading)
                if move > 0 :
                    self._straight(Cmd.FORWARD, move, self.s.approach_speed_pct)
            except _ObstacleStop as stop :
                self._obstacle(stop.reply)
                continue
            pose = self._pose()
            self._event("pick", item = item_id, pose = pose)
            self.on_pick(item_id, pose)
            if move > 0 :
                try :
                    self._straight(Cmd.BACKWARD, move, self.s.approach_speed_pct)
                except _ObstacleStop as stop :
                    self._obstacle(stop.reply)
            self.grid.remove_item_disk(item_id)
            self.result.picked.append(item_id)
            return
        raise _Unreachable(f"gave up after {self.s.max_detours_per_leg} detours on the final approach")

    def _go_to_cells(self, goals) -> int :
        """ Drive to any of these cells along a fresh path, with detours. Returns the goal reached. """
        for _ in range(self.s.max_detours_per_leg + 1) :
            start = self._current_cell()
            if not self._graph.is_current() :
                self._graph = GridGraph(self.grid)
            try :
                path = find_path(self._graph, start, goals)
            except SearchError as err :
                raise _Unreachable(str(err)) from err
            if path is None :
                raise _Unreachable("no path from the current position")
            points = smooth(self.grid, [self.grid.cell_to_world(*self.grid.cell_from_id(c)) for c in path.cells])
            try :
                for point in points[1:] :
                    self._drive_to(point)
                if len(points) == 1 :
                    self._drive_to(points[0])
                return path.goal
            except _ObstacleStop as stop :
                self._obstacle(stop.reply)
        raise _Unreachable(f"gave up after {self.s.max_detours_per_leg} detours")

    # --- obstacles ---------------------------------------------------------------------------

    def _obstacle(self, reply: Reply) -> None :
        x, y, h = self._pose()
        sx, sy, sa = _SENSORS.get(reply.sensor_id, _SENSORS[Sensor.FRONT])
        ox = x + sx * math.cos(h) - sy * math.sin(h)
        oy = y + sx * math.sin(h) + sy * math.cos(h)
        r = reply.range_mm / 1000.0
        px, py = ox + r * math.cos(h + sa), oy + r * math.sin(h + sa)
        known = self.grid.clearance_at(px, py) < self.s.known_obstacle_tolerance_m
        if known :
            self.result.false_stops += 1
            self._event("false_stop", sensor = reply.sensor_id, range_mm = reply.range_mm, point = (px, py))
        else :
            self._unmapped += 1
            self.grid.add_blocked_disk(px, py, self.s.unmapped_disk_m, f"unmapped-{self._unmapped}")
            self.result.detours += 1
            self._event("unmapped_obstacle", sensor = reply.sensor_id, range_mm = reply.range_mm, point = (px, py))
        if reply.sensor_id != Sensor.REAR :
            self._back_out()

    def _back_out(self) -> None :
        """
        Retrace the robot's own track until its centre is in a free cell (I-02: a new obstacle's disk covers the
        robot). Each recent straight move is undone in reverse order, so the robot only covers ground it has
        already driven and only turns where it turned before. Reversing straight back instead can pass through
        non-free cells it never drove (Monte Carlo seed 56, Dec 29: boxed in with a mapped obstacle behind).
        """
        step = self.grid.cell_m / 2
        travelled = 0.0
        while self._track and travelled < self.s.max_backup_m :
            sx, sy, sh, cmd = self._track[-1]
            x, y, h = self._pose()
            length = math.hypot(sx - x, sy - y)
            free_at = None
            d = 0.0
            while d <= length :
                f = d / length if length > 0 else 0.0
                if self.grid.is_free(*self.grid.world_to_cell(x + f * (sx - x), y + f * (sy - y))) :
                    free_at = d
                    break
                d += step
            if free_at == 0.0 :
                return
            metres = length if free_at is None else min(length, free_at + step)   # land inside the free cell
            metres = min(metres, self.s.max_backup_m - travelled)
            if cmd == Cmd.FORWARD :
                reverse, heading = Cmd.BACKWARD, (math.atan2(y - sy, x - sx) if length > step else sh)
            else :
                reverse, heading = Cmd.FORWARD, (math.atan2(sy - y, sx - x) if length > step else sh)
            self._event("back_out", metres = metres, to = (sx, sy))
            try :
                if metres > 0 :
                    tolerance = max(self.s.min_heading_tolerance_deg,
                                    min(self.s.heading_tolerance_deg,
                                        math.degrees(math.atan2(self.s.lateral_tolerance_m, metres))))
                    self._turn_to(heading, tolerance)
                    self._straight(reverse, metres, self.s.approach_speed_pct, track = False)
            except _ObstacleStop as stop :
                self._event("rear_stop", range_mm = stop.reply.range_mm)
                return
            travelled += metres
            if free_at is not None :
                return
            self._track.pop()
        x, y, h = self._pose()
        if self.grid.is_free(*self.grid.world_to_cell(x, y)) :
            return
        # Out of track (e.g. a new obstacle near home on the first leg): reverse straight over ground not yet
        # driven, the pre-Dec-29 behaviour. Only the robot centre's cells are checked, so this is the riskier path.
        distance = 0.0
        while distance <= self.s.max_backup_m :
            if self.grid.is_free(*self.grid.world_to_cell(x - distance * math.cos(h), y - distance * math.sin(h))) :
                break
            distance += step
        else :
            raise ExecutiveError(f"boxed in: no free cell within {self.s.max_backup_m} m back along the track "
                                 f"or straight behind ({x:.2f}, {y:.2f})")
        distance += step
        self._event("back_out_untracked", metres = distance)
        try :
            self._straight(Cmd.BACKWARD, distance, self.s.approach_speed_pct, track = False)
        except _ObstacleStop as stop :
            self._event("rear_stop", range_mm = stop.reply.range_mm)

    def _current_cell(self) -> int :
        """ The cell under the measured pose, or the nearest free one within 3 cells (drift can end a move just inside). """
        x, y, _ = self._pose()
        ix, iy = self.grid.world_to_cell(x, y)
        best = None
        for dy in range(-3, 4) :
            for dx in range(-3, 4) :
                if self.grid.is_free(ix + dx, iy + dy) :
                    d = dx * dx + dy * dy
                    if best is None or d < best[0] :
                        best = (d, self.grid.cell_id(ix + dx, iy + dy))
        if best is None :
            raise _Unreachable(f"no free cell near the measured pose ({x:.2f}, {y:.2f})")
        return best[1]

    # --- motion --------------------------------------------------------------------------------

    def _drive_to(self, point) -> None :
        """
        Drive to a point in segments of at most max_segment_m, re-aiming at the point before each one. The heading
        must be good enough that the sideways error over the segment stays under lateral_tolerance_m: a 3 deg error
        over a 10 m leg would put the robot 0.5 m off its planned line, outside the clearance the planner checked
        (found in the Monte Carlo runs, Dec 29).
        """
        x, y, _ = self._pose()
        budget = self.s.max_corrections + 1 + int(math.hypot(point[0] - x, point[1] - y) / self.s.max_segment_m)
        for _ in range(budget) :
            x, y, _ = self._pose()
            distance = math.hypot(point[0] - x, point[1] - y)
            if distance <= self.s.position_tolerance_m :
                return
            step = min(distance, self.s.max_segment_m)
            tolerance = max(self.s.min_heading_tolerance_deg,
                            min(self.s.heading_tolerance_deg, math.degrees(math.atan2(self.s.lateral_tolerance_m, step))))
            self._turn_to(math.atan2(point[1] - y, point[0] - x), tolerance)
            self._straight(Cmd.FORWARD, step, self.s.drive_speed_pct)
        self._event("tolerance_missed", target = point, pose = self._pose())

    def _turn_to(self, heading: float, tolerance_deg: float | None = None) -> None :
        tolerance = self.s.heading_tolerance_deg if tolerance_deg is None else tolerance_deg
        for _ in range(self.s.max_corrections + 1) :
            delta = _wrap(heading - self._pose()[2])
            if abs(math.degrees(delta)) <= tolerance :
                return
            seconds = abs(math.degrees(delta)) / (self.cal.turn_dps_per_pct * self.s.turn_speed_pct)
            self._timed(Cmd.ROTATE_CCW if delta > 0 else Cmd.ROTATE_CW, self.s.turn_speed_pct, seconds)

    def _straight(self, cmd: int, metres: float, speed: int, track: bool = True) -> None :
        if track :
            x, y, h = self._pose()
            self._track.append((x, y, h, cmd))
            del self._track[:-self.s.track_moves]
        self._timed(cmd, speed, metres / (self.cal.forward_mps_per_pct * speed))

    def _timed(self, cmd: int, speed: int, seconds: float) -> None :
        """ One motion, split into commands of at most 65.535 s (I-23). Raises _ObstacleStop. """
        total_ms = int(round(seconds * 1000))
        while total_ms > 0 :
            chunk = min(total_ms, MAX_DURATION_MS)
            reply = self.command(cmd, speed, chunk)
            if reply.status == Status.STOPPED_OBSTACLE :
                raise _ObstacleStop(reply)
            if reply.status != Status.DONE :
                raise ExecutiveError(f"command {Cmd(cmd).name} ended with {Status(reply.status).name} (reason {reply.reason})")
            total_ms -= chunk

    def _pose(self) :
        return self.pose_source.pose()

    def _event(self, kind: str, **details) -> None :
        self.result.events.append((round(self.clock.now(), 3), kind, details))


class CommandChannel :
    """
    One command at a time to the STM32: new seq for every command (random start), heartbeats every 200 ms while
    waiting, and a missing ACK or final reply fixed by resending the SAME frame (the firmware replays its cached
    reply). Never resends an older seq once a newer one has been sent.
    """

    def __init__(self, link, clock, settings: ExecutiveSettings = ExecutiveSettings(), on_final = None) :
        self.link = link
        self.clock = clock
        self.s = settings
        self.on_final = on_final
        self._parser = reply_parser()
        self._seq = random.Random(settings.seed).randrange(256)
        self._last_heartbeat = -math.inf
        self.commands = 0
        self.resends = 0

    def wake(self, seconds: float = 0.3) -> None :
        """ Heartbeats only, so the firmware's watchdog sees a live link and switches to AUTONOMOUS before command 1. """
        end = self.clock.now() + seconds
        while self.clock.now() < end :
            self._wait()
        self._replies()   # discard anything left over from before

    def command(self, cmd: int, speed: int, duration_ms: int) -> Reply :
        """ Send one command and wait for its final reply, resending the same frame if a reply goes missing. """
        self._seq = (self._seq + 1) % 256
        seq = self._seq
        frame = encode_command(Command(seq = seq, cmd = cmd, speed = speed, duration_ms = duration_ms))
        self.commands += 1
        self.link.write(frame)
        sent = self.clock.now()
        acked = False
        resends = 0
        while True :
            self._wait()
            for reply in self._replies() :
                if reply.seq != seq :
                    continue   # a late reply to an older command (e.g. the ABORTED of a preempted one)
                if reply.status == Status.ACK :
                    acked = True
                elif reply.is_final :
                    if self.on_final is not None :
                        self.on_final(cmd, speed, reply)
                    return reply
            waited = self.clock.now() - sent
            overdue = (not acked and waited > self.s.ack_timeout_s) or \
                      (acked and waited > duration_ms / 1000 + self.s.final_margin_s)
            if overdue :
                if resends >= self.s.max_resends :
                    raise ExecutiveError(f"no reply to seq {seq} after {resends} resends: link down?")
                resends += 1
                self.resends += 1
                self.link.write(frame)
                sent = self.clock.now()

    def _wait(self) -> None :
        if self.clock.now() - self._last_heartbeat >= self.s.heartbeat_period_s :
            self.link.write(encode_command(Command(seq = 0, cmd = Cmd.HEARTBEAT)))
            self._last_heartbeat = self.clock.now()
        self.clock.sleep(self.s.poll_s)

    def _replies(self) -> list :
        return self._parser.feed(self.link.read())


def _wrap(angle: float) -> float :
    return (angle + math.pi) % (2 * math.pi) - math.pi
