"""Adaptive energy-based voice activity detection."""

from __future__ import annotations

from dataclasses import dataclass
import statistics

from .gain_control import rms_dbfs


@dataclass(frozen=True)
class SpeechSegment:
    start_seconds: float
    end_seconds: float


def _frames(samples: list[float], sample_rate: int, frame_ms: float) -> list[tuple[int, list[float]]]:
    frame_length = max(1, int(sample_rate * frame_ms / 1000.0))
    return [(start, samples[start:start + frame_length]) for start in range(0, len(samples), frame_length) if samples[start:start + frame_length]]


def frame_levels(samples: list[float], sample_rate: int, frame_ms: float = 30.0) -> list[tuple[float, float]]:
    """Return (start_seconds, RMS dBFS) for each analysis frame."""
    return [(start / sample_rate, rms_dbfs(frame)) for start, frame in _frames(samples, sample_rate, frame_ms)]


def adaptive_threshold_dbfs(samples: list[float], sample_rate: int, frame_ms: float = 30.0, noise_margin_db: float = 6.0) -> float:
    levels = [level for _, level in frame_levels(samples, sample_rate, frame_ms)]
    if not levels:
        return -60.0
    quiet_count = max(1, int(len(levels) * 0.3))
    return max(statistics.median(sorted(levels)[:quiet_count]) + noise_margin_db, -60.0)


def speech_segments(
    samples: list[float],
    sample_rate: int,
    threshold_dbfs: float | None = None,
    frame_ms: float = 30.0,
    noise_margin_db: float = 6.0,
    min_speech_ms: float = 180.0,
    hangover_ms: float = 150.0,
) -> list[SpeechSegment]:
    """Detect speech using an adaptive noise floor, minimum duration, and hangover.

    A fixed threshold can miss quiet speech or trigger on random noise. The
    adaptive threshold uses the quietest 30 percent of frames as the baseline.
    """
    frames = _frames(samples, sample_rate, frame_ms)
    if not frames:
        return []
    levels = [rms_dbfs(frame) for _, frame in frames]
    threshold = threshold_dbfs if threshold_dbfs is not None else adaptive_threshold_dbfs(samples, sample_rate, frame_ms, noise_margin_db)
    threshold = max(threshold, -60.0)
    active = [level > threshold for level in levels]
    max_gap_frames = max(0, int(hangover_ms / frame_ms))
    # Fill only short gaps that have speech on both sides. Positions come from
    # the original detections, so filled frames cannot extend the speech again.
    speech_indices = [index for index, is_active in enumerate(active) if is_active]
    for previous, current in zip(speech_indices, speech_indices[1:]):
        if current - previous - 1 <= max_gap_frames:
            active[previous:current] = [True] * (current - previous)
    segments: list[SpeechSegment] = []
    first = None
    frame_length = max(1, int(sample_rate * frame_ms / 1000.0))
    for index, is_active in enumerate(active + [False]):
        if is_active and first is None:
            first = index
        elif not is_active and first is not None:
            start = frames[first][0] / sample_rate
            end_sample = min(len(samples), frames[index - 1][0] + frame_length)
            end = end_sample / sample_rate
            if (end - start) * 1000.0 >= min_speech_ms:
                segments.append(SpeechSegment(start, end))
            first = None
    return segments
