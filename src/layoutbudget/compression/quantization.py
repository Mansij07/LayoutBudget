"""Encode/decode 128-D vector records. All multi-byte fields are little-endian."""

import numpy as np


def encode(vector, bits: int) -> bytes:
    v = np.asarray(vector, dtype=np.float32)
    if v.shape != (128,) or not np.isfinite(v).all() or np.abs(v).max() > 65504:
        raise ValueError("expected a finite FP16-representable 128-vector")
    if bits == 16:
        return v.astype("<f2").tobytes()
    if bits not in (4, 8):
        raise ValueError("precision must be 4, 8 or 16")
    low = v.min()
    levels = (1 << bits) - 1
    step = (v.max() - low) / levels
    codes = (
        np.zeros(128, np.uint8)
        if step == 0
        else np.rint((v - low) / step).clip(0, levels).astype(np.uint8)
    )
    if bits == 4:
        codes = codes[::2] | (codes[1::2] << 4)
    return np.array([low, step], dtype="<f2").tobytes() + codes.tobytes()


def decode(record: bytes, bits: int) -> np.ndarray:
    if bits not in (4, 8, 16) or len(record) != (256 if bits == 16 else 4 + 16 * bits):
        raise ValueError("invalid vector record length or precision")
    if bits == 16:
        v = np.frombuffer(record, "<f2").astype(np.float32)
    else:
        low, step = np.frombuffer(record, "<f2", count=2).astype(np.float32)
        if step < 0:
            raise ValueError("negative scale")
        codes = np.frombuffer(record, np.uint8, offset=4)
        if bits == 4:
            codes = np.stack((codes & 15, codes >> 4), axis=1).ravel()
        v = low + step * codes
    if not np.isfinite(v).all():
        raise ValueError("non-finite vector record")
    return v
