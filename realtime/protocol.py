"""Small binary framing and validation helpers for the realtime WebSocket."""

from __future__ import annotations

import json
import struct
from typing import Any

HEADER_PREFIX_BYTES = 4
MAX_WEBSOCKET_MESSAGE_BYTES = 2 * 1024 * 1024
UPLOAD_CHUNK_BYTES = 256 * 1024
JPEG_QUALITY = 85


def pack_binary(metadata: dict[str, Any], payload: bytes) -> bytes:
    header = json.dumps(metadata, separators=(",", ":"), sort_keys=True).encode("utf-8")
    message = struct.pack(">I", len(header)) + header + payload
    if len(message) > MAX_WEBSOCKET_MESSAGE_BYTES:
        raise ValueError("binary WebSocket message exceeds Modal's 2 MiB limit")
    return message


def unpack_binary(message: bytes) -> tuple[dict[str, Any], bytes]:
    if len(message) < HEADER_PREFIX_BYTES:
        raise ValueError("binary message is missing its metadata length")
    header_length = struct.unpack(">I", message[:HEADER_PREFIX_BYTES])[0]
    header_start = HEADER_PREFIX_BYTES
    payload_start = header_start + header_length
    if payload_start > len(message):
        raise ValueError("binary message has a truncated metadata header")
    try:
        metadata = json.loads(message[header_start:payload_start].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("binary message metadata is not valid UTF-8 JSON") from exc
    if not isinstance(metadata, dict):
        raise ValueError("binary metadata must be a JSON object")
    return metadata, message[payload_start:]
