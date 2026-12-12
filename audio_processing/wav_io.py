"""WAV input/output helpers for mono 16-bit PCM recordings."""

from __future__ import annotations

import struct
import wave
from pathlib import Path


def read_mono_pcm16(path: str | Path) -> tuple[int, list[float]]:
    """Read a mono, 16-bit PCM WAV file and return sample rate and [-1, 1] samples."""
    with wave.open(str(path), "rb") as wav:
        if wav.getnchannels() != 1 or wav.getsampwidth() != 2 or wav.getcomptype() != "NONE":
            raise ValueError("Only uncompressed mono 16-bit PCM WAV files are supported")
        rate = wav.getframerate()
        raw = wav.readframes(wav.getnframes())
    values = struct.unpack(f"<{len(raw) // 2}h", raw)
    return rate, [value / 32768.0 for value in values]


def write_mono_pcm16(path: str | Path, sample_rate: int, samples: list[float]) -> None:
    """Write floating-point samples to a clipped mono 16-bit PCM WAV file."""
    pcm = bytearray()
    for sample in samples:
        limited = max(-1.0, min(1.0, sample))
        value = int(round(limited * 32767.0))
        pcm.extend(struct.pack("<h", value))

    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm)
