""" Jetson <-> STM32 protocol v0.3: packet layout, CRC-8, and a byte-stream parser.

Command, Jetson -> STM32, 7 bytes:
    0xAA | seq | cmd | speed % | duration_ms (uint16, little endian) | crc8 over bytes 1-5
Reply, STM32 -> Jetson, 10 bytes:
    0xBB | seq | status | reason | elapsed_ms (uint16 LE) | sensor_id | range_mm (uint16 LE) | crc8 over bytes 1-8
crc8 is CRC-8/SMBUS: polynomial 0x07, initial value 0x00, no reflection, no final XOR.
Must match the firmware in Drive_Control_RTOS/Core/Src/jetson_comm.c byte for byte.
"""
from dataclasses import dataclass
from enum import IntEnum

COMMAND_HEADER = 0xAA
REPLY_HEADER = 0xBB
COMMAND_SIZE = 7
REPLY_SIZE = 10
RANGE_NONE = 0xFFFF
MAX_DURATION_MS = 0xFFFF
MAX_SPEED = 100


class ProtocolError(ValueError) :
    """ Raised when a packet can't be built from the given values, or a frame isn't a valid packet. """


class Cmd(IntEnum) :
    STOP = 0
    FORWARD = 1
    BACKWARD = 2
    ROTATE_CW = 3
    ROTATE_CCW = 4
    HEARTBEAT = 5


class Status(IntEnum) :
    ACK = 0
    DONE = 1
    STOPPED_OBSTACLE = 2
    REJECTED = 3
    ABORTED = 4


class RejectReason(IntEnum) :
    NONE = 0
    INVALID = 1
    NOT_AUTONOMOUS = 2
    BUSY = 3


class AbortReason(IntEnum) :
    NONE = 0
    LINK_LOST = 1
    MANUAL = 2
    PREEMPTED = 3


class Sensor(IntEnum) :
    FRONT = 0
    FRONT_LEFT = 1
    FRONT_RIGHT = 2
    REAR = 3
    NONE = 0xFF


FINAL_STATUSES = (Status.DONE, Status.STOPPED_OBSTACLE, Status.REJECTED, Status.ABORTED)


@dataclass(frozen=True)
class Command :
    seq: int
    cmd: int
    speed: int = 0
    duration_ms: int = 0


@dataclass(frozen=True)
class Reply :
    seq: int
    status: int
    reason: int = 0
    elapsed_ms: int = 0
    sensor_id: int = Sensor.NONE
    range_mm: int = RANGE_NONE

    @property
    def is_final(self) -> bool :
        """ True for the one reply that ends a command (everything but ACK). """
        return (self.status in FINAL_STATUSES)


def crc8(data: bytes) -> int :
    """ CRC-8/SMBUS. crc8(b"123456789") == 0xF4. """
    crc = 0
    for byte in data :
        crc ^= byte
        for _ in range(8) :
            crc = ((crc << 1) ^ 0x07) & 0xFF if crc & 0x80 else (crc << 1) & 0xFF
    return crc


def encode_command(command: Command) -> bytes :
    """ The 7-byte frame. Raises ProtocolError if a field is out of range. """
    _check_byte(command.seq, "seq")
    _check_byte(command.cmd, "cmd")
    _check_range(command.speed, "speed", 0, MAX_SPEED)
    _check_range(command.duration_ms, "duration_ms", 0, MAX_DURATION_MS)
    body = bytes([command.seq, command.cmd, command.speed]) + command.duration_ms.to_bytes(2, "little")
    return bytes([COMMAND_HEADER]) + body + bytes([crc8(body)])


def decode_command(frame: bytes) -> Command :
    """ A 7-byte frame back into a Command. Raises ProtocolError on a wrong length, header or CRC. """
    _check_frame(frame, COMMAND_SIZE, COMMAND_HEADER, "command")
    return Command(
        seq = frame[1],
        cmd = frame[2],
        speed = frame[3],
        duration_ms = int.from_bytes(frame[4:6], "little")
    )


def encode_reply(reply: Reply) -> bytes :
    """ The 10-byte frame (the simulator uses this; the real one comes from the STM32). """
    _check_byte(reply.seq, "seq")
    _check_byte(reply.status, "status")
    _check_byte(reply.reason, "reason")
    _check_range(reply.elapsed_ms, "elapsed_ms", 0, 0xFFFF)
    _check_byte(reply.sensor_id, "sensor_id")
    _check_range(reply.range_mm, "range_mm", 0, 0xFFFF)
    body = (bytes([reply.seq, reply.status, reply.reason]) + reply.elapsed_ms.to_bytes(2, "little")
            + bytes([reply.sensor_id]) + reply.range_mm.to_bytes(2, "little"))
    return bytes([REPLY_HEADER]) + body + bytes([crc8(body)])


def decode_reply(frame: bytes) -> Reply :
    """ A 10-byte frame back into a Reply. Raises ProtocolError on a wrong length, header or CRC. """
    _check_frame(frame, REPLY_SIZE, REPLY_HEADER, "reply")
    return Reply(
        seq = frame[1],
        status = frame[2],
        reason = frame[3],
        elapsed_ms = int.from_bytes(frame[4:6], "little"),
        sensor_id = frame[6],
        range_mm = int.from_bytes(frame[7:9], "little")
    )


class FrameParser :
    """
    Pulls fixed-length frames out of a byte stream (UART reads arrive in arbitrary chunks).
    Looks for the header byte, waits for a full frame, checks the CRC. On a bad CRC it drops only the header byte
    and searches again from the next byte, so a real frame that started inside the bad one isn't lost.
    """

    def __init__(self, header: int, size: int, decode) :
        self._header = header
        self._size = size
        self._decode = decode
        self._buffer = bytearray()
        self.crc_errors = 0
        self.skipped_bytes = 0

    def feed(self, data: bytes) -> list :
        """ Add bytes; return every complete, valid frame now available, decoded, in order. """
        self._buffer += data
        frames = []
        while True :
            start = self._buffer.find(self._header)
            if start < 0 :
                self.skipped_bytes += len(self._buffer)
                self._buffer.clear()
                return frames
            if start > 0 :
                self.skipped_bytes += start
                del self._buffer[:start]
            if len(self._buffer) < self._size :
                return frames
            frame = bytes(self._buffer[:self._size])
            if crc8(frame[1:-1]) == frame[-1] :
                frames.append(self._decode(frame))
                del self._buffer[:self._size]
            else :
                self.crc_errors += 1
                self.skipped_bytes += 1
                del self._buffer[:1]


def reply_parser() -> FrameParser :
    return FrameParser(REPLY_HEADER, REPLY_SIZE, decode_reply)


def command_parser() -> FrameParser :
    return FrameParser(COMMAND_HEADER, COMMAND_SIZE, decode_command)


def _check_byte(value, name: str) -> None :
    _check_range(value, name, 0, 0xFF)


def _check_range(value, name: str, low: int, high: int) -> None :
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high :
        raise ProtocolError(f"{name} must be an integer {low}-{high}, got {value!r}")


def _check_frame(frame: bytes, size: int, header: int, what: str) -> None :
    if len(frame) != size :
        raise ProtocolError(f"{what} frame must be {size} bytes, got {len(frame)}")
    if frame[0] != header :
        raise ProtocolError(f"{what} frame must start with 0x{header:02X}, got 0x{frame[0]:02X}")
    if crc8(frame[1:-1]) != frame[-1] :
        raise ProtocolError(f"{what} frame CRC is 0x{frame[-1]:02X}, expected 0x{crc8(frame[1:-1]):02X}")
