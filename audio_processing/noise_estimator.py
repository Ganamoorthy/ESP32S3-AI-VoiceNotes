"""Noise-profile estimation from confirmed non-speech audio only."""

from __future__ import annotations

from dataclasses import dataclass

from .gain_control import rms_dbfs
from .vad import SpeechSegment, _frames


@dataclass(frozen=True)
class NoiseProfile:
    samples: list[float]
    noise_floor_dbfs: float
    confirmed: bool
    source: str


def _in_speech(start: int, end: int, sample_rate: int, segments: list[SpeechSegment]) -> bool:
    start_seconds, end_seconds = start / sample_rate, end / sample_rate
    return any(start_seconds < segment.end_seconds and end_seconds > segment.start_seconds for segment in segments)


def estimate_noise(
    samples: list[float],
    sample_rate: int,
    silence_ranges: list[tuple[float, float]] | None = None,
    speech_segments: list[SpeechSegment] | None = None,
    frame_ms: float = 30.0,
) -> NoiseProfile:
    """Collect noise only from explicit silence or VAD-confirmed non-speech.

    There is deliberately no quietest-frame fallback: quiet speech must never
    be used as a noise profile without being reported as an invalid estimate.
    """
    frames = _frames(samples, sample_rate, frame_ms)
    selected: list[list[float]] = []
    if silence_ranges:
        for start, frame in frames:
            start_seconds = start / sample_rate
            end_seconds = (start + len(frame)) / sample_rate
            if any(start_seconds >= begin and end_seconds <= end for begin, end in silence_ranges):
                selected.append(frame)
        source = "explicit silence ranges"
    elif speech_segments is not None:
        selected = [frame for start, frame in frames if not _in_speech(start, start + len(frame), sample_rate, speech_segments)]
        source = "VAD-confirmed non-speech"
    else:
        source = "none"
    noise_samples = [sample for frame in selected for sample in frame]
    return NoiseProfile(noise_samples, rms_dbfs(noise_samples), bool(noise_samples), source)
