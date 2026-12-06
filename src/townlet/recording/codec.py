"""Supported recording encodings for native MessagePack episode bytes."""

from enum import Enum
from typing import cast

import lz4.frame  # type: ignore[import-untyped]


class RecordingCodec(Enum):
    LZ4 = "lz4"
    NONE = "none"

    @property
    def suffix(self) -> str:
        return ".msgpack.lz4" if self is RecordingCodec.LZ4 else ".msgpack"

    def encode(self, serialized: bytes) -> bytes:
        if self is RecordingCodec.LZ4:
            return cast(bytes, lz4.frame.compress(serialized, compression_level=0))
        return serialized

    def decode(self, stored: bytes) -> bytes:
        if self is RecordingCodec.LZ4:
            serialized, consumed = lz4.frame.decompress(stored, return_bytes_read=True)
            if consumed != len(stored):
                raise ValueError("Recording contains bytes after its LZ4 frame")
            return cast(bytes, serialized)
        return stored
