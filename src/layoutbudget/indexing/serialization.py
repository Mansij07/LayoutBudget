"""Versioned page records with compact compressed JSON provenance and a checksum."""

import json
import struct
import zlib
from dataclasses import dataclass

import numpy as np

from layoutbudget.compression.quantization import decode

FRAME = struct.Struct("<4sIII")
RAW_BYTES = 1030 * 128 * 2


@dataclass
class PackedPage:
    records: list[bytes]
    bits: list[int]
    metadata: dict

    def vectors(self) -> np.ndarray:
        return np.stack([decode(r, b) for r, b in zip(self.records, self.bits, strict=True)])

    def dumps(self) -> bytes:
        if len(self.records) != len(self.bits) or not self.records:
            raise ValueError("empty or inconsistent page")
        info = json.dumps(
            {"bits": self.bits, "metadata": self.metadata}, separators=(",", ":"), allow_nan=False
        ).encode()
        meta = zlib.compress(info)
        payload = b"".join(self.records)
        body = meta + payload
        return FRAME.pack(b"LBP1", len(meta), len(payload), zlib.crc32(body)) + body

    @classmethod
    def loads(cls, data: bytes):
        if len(data) < FRAME.size:
            raise ValueError("truncated page")
        magic, n, size, crc = FRAME.unpack_from(data)
        body = data[FRAME.size :]
        if magic != b"LBP1" or n + size != len(body) or zlib.crc32(body) != crc:
            raise ValueError("invalid page framing or checksum")
        info = json.loads(zlib.decompress(body[:n]))
        bits, meta = info["bits"], info["metadata"]
        if (
            not isinstance(bits, list)
            or not 1 <= len(bits) <= 1024
            or any(type(b) is not int or b not in (4, 8, 16) for b in bits)
            or len(meta["vectors"]) != len(bits)
        ):
            raise ValueError("invalid provenance count")
        offset = n
        records = []
        for b in bits:
            end = offset + (256 if b == 16 else 4 + 16 * b)
            record = body[offset:end]
            decode(record, b)
            records.append(record)
            offset = end
        if offset != len(body):
            raise ValueError("unused page bytes")
        return cls(records, bits, meta)

    def storage(self) -> dict:
        payload = sum(16 * b for b in self.bits)
        headers = 4 * sum(b != 16 for b in self.bits)
        total = len(self.dumps())
        return {
            "payload_bytes": payload,
            "header_bytes": headers,
            "metadata_bytes": total - payload - headers,
            "total_bytes": total,
            "kib": total / 1024,
            "ratio": RAW_BYTES / total,
            "int4_bytes": 68 * self.bits.count(4),
            "int8_bytes": 132 * self.bits.count(8),
            "fp16_bytes": 256 * self.bits.count(16),
        }
