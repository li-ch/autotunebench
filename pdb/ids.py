"""uuid7 (RFC 9562) — time-ordered ids for the variants table (spec §6)."""

from __future__ import annotations

import os
import time
import uuid


def uuid7() -> str:
    ms = time.time_ns() // 1_000_000
    b = bytearray(os.urandom(16))
    for i in range(6):  # big-endian 48-bit unix-ms into bytes 0..5
        b[5 - i] = (ms >> (8 * i)) & 0xFF
    b[6] = (b[6] & 0x0F) | 0x70  # version 7
    b[8] = (b[8] & 0x3F) | 0x80  # variant 10xx
    return str(uuid.UUID(bytes=bytes(b)))
