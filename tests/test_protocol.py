"""Tests for walle_planner.protocol: v0.3 packets, CRC-8 and the stream parser.

The four frames below are the shared test vectors sent to the firmware side (Dec 2026).
Both sides must produce exactly these bytes.
"""

import random

import pytest

from walle_planner.protocol import (
    COMMAND_SIZE,
    REPLY_SIZE,
    Cmd,
    Command,
    ProtocolError,
    Reply,
    Sensor,
    Status,
    command_parser,
    crc8,
    decode_command,
    decode_reply,
    encode_command,
    encode_reply,
    reply_parser,
)

DRIVE = (Command(seq=10, cmd=Cmd.FORWARD, speed=50, duration_ms=1000), bytes.fromhex("aa0a0132e8031e"))
HEARTBEAT = (Command(seq=0, cmd=Cmd.HEARTBEAT), bytes.fromhex("aa00050000004e"))
DONE = (Reply(seq=10, status=Status.DONE, elapsed_ms=1012), bytes.fromhex("bb0a0100f403ffffffd2"))
OBSTACLE = (
    Reply(seq=11, status=Status.STOPPED_OBSTACLE, elapsed_ms=640, sensor_id=Sensor.FRONT, range_mm=850),
    bytes.fromhex("bb0b0200800200520380"),
)


def test_crc_standard_check_value():
    assert crc8(b"123456789") == 0xF4


@pytest.mark.parametrize("command, frame", [DRIVE, HEARTBEAT])
def test_command_vectors(command, frame):
    assert encode_command(command) == frame
    assert decode_command(frame) == command


@pytest.mark.parametrize("reply, frame", [DONE, OBSTACLE])
def test_reply_vectors(reply, frame):
    assert encode_reply(reply) == frame
    assert decode_reply(frame) == reply


def test_sizes():
    assert len(encode_command(DRIVE[0])) == COMMAND_SIZE == 7
    assert len(encode_reply(DONE[0])) == REPLY_SIZE == 10


def test_duration_is_little_endian():
    frame = encode_command(Command(seq=1, cmd=Cmd.FORWARD, speed=10, duration_ms=0x1234))
    assert frame[4:6] == bytes([0x34, 0x12])


@pytest.mark.parametrize(
    "fields",
    [dict(seq=256), dict(seq=-1), dict(cmd=300), dict(speed=101), dict(speed=-1),
     dict(duration_ms=65536), dict(duration_ms=-5), dict(seq=1.0), dict(speed=True)],
)
def test_out_of_range_command_rejected(fields):
    base = dict(seq=1, cmd=Cmd.FORWARD, speed=10, duration_ms=100)
    base.update(fields)
    with pytest.raises(ProtocolError):
        encode_command(Command(**base))


def test_limits_are_accepted():
    frame = encode_command(Command(seq=255, cmd=Cmd.ROTATE_CCW, speed=100, duration_ms=65535))
    assert decode_command(frame) == Command(seq=255, cmd=Cmd.ROTATE_CCW, speed=100, duration_ms=65535)


@pytest.mark.parametrize(
    "frame, message",
    [
        (DONE[1][:-1], "10 bytes"),
        (b"\xaa" + DONE[1][1:], "start with 0xBB"),
        (DONE[1][:-1] + bytes([DONE[1][-1] ^ 1]), "CRC"),
    ],
)
def test_bad_reply_frames_rejected(frame, message):
    with pytest.raises(ProtocolError, match=message):
        decode_reply(frame)


def test_crc_catches_the_flip_xor_missed():
    # Firmware review, Dec 29: flipping bit 0 of seq and of cmd turns DRIVE seq 10 into STOP seq 11.
    # An XOR checksum accepts it; CRC-8 must not.
    frame = bytearray(DRIVE[1])
    frame[1] ^= 0x01
    frame[2] ^= 0x01
    with pytest.raises(ProtocolError, match="CRC"):
        decode_command(bytes(frame))


def test_is_final():
    assert not Reply(seq=1, status=Status.ACK).is_final
    for status in (Status.DONE, Status.STOPPED_OBSTACLE, Status.REJECTED, Status.ABORTED):
        assert Reply(seq=1, status=status).is_final


# --- stream parser ----------------------------------------------------------------


def test_parser_handles_frames_split_into_single_bytes():
    parser = reply_parser()
    stream = DONE[1] + OBSTACLE[1]
    out = []
    for b in stream:
        out += parser.feed(bytes([b]))
    assert out == [DONE[0], OBSTACLE[0]]


def test_parser_skips_garbage_and_resyncs():
    parser = reply_parser()
    out = parser.feed(b"\x00\x13\x37" + DONE[1] + b"\xff\xfe" + OBSTACLE[1])
    assert out == [DONE[0], OBSTACLE[0]]
    assert parser.crc_errors == 0
    assert parser.skipped_bytes == 5


def test_parser_finds_a_frame_that_starts_inside_a_corrupted_one():
    # A stray 0xBB followed by bytes that don't make a valid frame, then a real frame starting 3 bytes later.
    parser = reply_parser()
    out = parser.feed(b"\xbb\x01\x02" + DONE[1])
    assert out == [DONE[0]]
    assert parser.crc_errors >= 1


def test_parser_drops_a_corrupted_frame_but_keeps_the_next():
    bad = bytearray(DONE[1])
    bad[5] ^= 0x40
    parser = reply_parser()
    assert parser.feed(bytes(bad) + OBSTACLE[1]) == [OBSTACLE[0]]
    assert parser.crc_errors >= 1


def test_parser_waits_for_the_rest_of_a_frame():
    parser = reply_parser()
    assert parser.feed(DONE[1][:6]) == []
    assert parser.feed(DONE[1][6:]) == [DONE[0]]


def test_command_parser_round_trip_on_random_commands():
    rng = random.Random(0)
    commands = [
        Command(seq=rng.randrange(256), cmd=rng.randrange(6), speed=rng.randrange(101), duration_ms=rng.randrange(65536))
        for _ in range(300)
    ]
    stream = b"".join(encode_command(c) for c in commands)
    parser = command_parser()
    out = []
    k = 0
    while k < len(stream):
        n = rng.randint(1, 13)
        out += parser.feed(stream[k:k + n])
        k += n
    assert out == commands
