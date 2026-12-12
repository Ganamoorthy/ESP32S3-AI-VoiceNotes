"""Deterministic gain, smooth downward expansion (inter-word noise gate), and speech compressor/AGC."""

from __future__ import annotations

import math


def apply_gain(samples: list[float], gain_db: float) -> list[float]:
    """Apply fixed gain; the limiter stage should follow this stage."""
    if not samples or abs(gain_db) < 1e-9:
        return samples[:]
    multiplier = 10.0 ** (gain_db / 20.0)
    return [sample * multiplier for sample in samples]


def peak_dbfs(samples: list[float]) -> float:
    peak = max((abs(sample) for sample in samples), default=0.0)
    return -math.inf if peak == 0.0 else 20.0 * math.log10(peak)


def rms_dbfs(samples: list[float]) -> float:
    if not samples:
        return -math.inf
    rms = math.sqrt(sum(sample * sample for sample in samples) / len(samples))
    return -math.inf if rms == 0.0 else 20.0 * math.log10(rms)


def adaptive_gain(
    samples: list[float],
    target_dbfs: float = -18.0,
    max_gain_db: float = 22.0,
    reference_samples: list[float] | None = None,
) -> list[float]:
    """Raise level from speech RMS, never from the whole recording silence."""
    current = rms_dbfs(reference_samples if reference_samples is not None else samples)
    if not math.isfinite(current):
        return samples[:]
    gain_db = min(max_gain_db, max(-12.0, target_dbfs - current))
    return apply_gain(samples, gain_db)


def auto_gain_db(samples: list[float], target_dbfs: float = -3.0, max_gain_db: float = 20.0) -> float:
    """Gain that brings the loud parts to the target, ignoring rare clicks."""
    if not samples:
        return 0.0
    ordered = sorted(abs(sample) for sample in samples)
    level = ordered[int(0.998 * (len(ordered) - 1))]
    if level == 0.0:
        return 0.0
    return min(max_gain_db, target_dbfs - 20.0 * math.log10(level))


def smooth_downward_expander(
    samples: list[float],
    sample_rate: int,
    threshold_dbfs: float,
    ratio: float = 2.2,
    max_reduction_db: float = 12.0,
    hold_ms: float = 120.0,
    release_ms: float = 180.0,
) -> list[float]:
    """Gently push residual inter-word noise down without chopping consonant tails."""
    if not samples or not math.isfinite(threshold_dbfs):
        return samples[:]

    try:
        import numpy as np
    except ImportError:
        return samples[:]

    x = np.asarray(samples, dtype=np.float32)
    n = len(x)
    hop = max(16, int(sample_rate * 0.008))  # 8 ms envelope grid
    win = hop * 2

    num_frames = (n + hop - 1) // hop
    frame_db = np.empty(num_frames, dtype=np.float32)
    for i in range(num_frames):
        s = i * hop
        e = min(n, s + win)
        rms = float(np.sqrt(np.mean(x[s:e] * x[s:e]) + 1e-16))
        frame_db[i] = 20.0 * math.log10(rms)

    hold_frames = max(1, int(round(hold_ms / (1000.0 * hop / sample_rate))))
    attack_coeff = math.exp(-hop / max(1.0, sample_rate * 0.004))   # Fast 4 ms opening
    release_coeff = math.exp(-hop / max(1.0, sample_rate * (release_ms / 1000.0)))

    gain_db = np.zeros(num_frames, dtype=np.float32)
    current_gain_db = 0.0
    hold_counter = 0
    slope = 1.0 - (1.0 / max(1.0, ratio))

    for i in range(num_frames):
        lvl = float(frame_db[i])
        if lvl >= threshold_dbfs:
            target_db = 0.0
            hold_counter = hold_frames
        else:
            if hold_counter > 0:
                hold_counter -= 1
                target_db = 0.0
            else:
                deficit = threshold_dbfs - lvl
                target_db = -min(max_reduction_db, deficit * slope)

        if target_db > current_gain_db:
            current_gain_db = attack_coeff * current_gain_db + (1.0 - attack_coeff) * target_db
        else:
            current_gain_db = release_coeff * current_gain_db + (1.0 - release_coeff) * target_db
        gain_db[i] = current_gain_db

    # Linearly interpolate frame gain envelope to sample rate for zero zipper noise
    frame_centers = np.minimum(n - 1, np.arange(num_frames, dtype=np.float32) * hop + hop * 0.5)
    sample_indices = np.arange(n, dtype=np.float32)
    sample_gain_linear = np.power(10.0, np.interp(sample_indices, frame_centers, gain_db) / 20.0)
    return (x * sample_gain_linear).astype(np.float32).tolist()


def speech_compressor_agc(
    samples: list[float],
    sample_rate: int,
    speech_samples: list[float] | None = None,
    noise_samples: list[float] | None = None,
    target_rms_dbfs: float = -17.5,
    max_gain_db: float = 20.0,
) -> list[float]:
    """Soft-knee vocal leveler + SNR-safe makeup gain for clear, balanced voice notes."""
    if not samples:
        return []

    ref_speech = speech_samples if (speech_samples and len(speech_samples) >= int(sample_rate * 0.15)) else None
    if ref_speech is None:
        # No confirmed speech detected: avoid blasting pure background noise
        return samples[:]

    speech_rms = rms_dbfs(ref_speech)
    if not math.isfinite(speech_rms):
        return samples[:]

    desired_makeup_db = target_rms_dbfs - speech_rms
    if noise_samples and len(noise_samples) >= int(sample_rate * 0.1):
        noise_rms = rms_dbfs(noise_samples)
        if math.isfinite(noise_rms):
            # Cap makeup gain so background silence stays below -44 dBFS
            max_safe_noise_gain = -44.0 - noise_rms
            desired_makeup_db = min(desired_makeup_db, max(3.0, max_safe_noise_gain))

    makeup_db = max(-10.0, min(max_gain_db, desired_makeup_db))

    try:
        import numpy as np
    except ImportError:
        return apply_gain(samples, makeup_db)

    x = np.asarray(samples, dtype=np.float32) * float(10.0 ** (makeup_db / 20.0))
    n = len(x)

    # Gentle 2.5:1 soft-knee dynamic range compression above -15 dBFS
    hop = max(16, int(sample_rate * 0.008))
    num_frames = (n + hop - 1) // hop
    thresh_db = -15.0
    ratio = 2.5
    knee_db = 6.0
    slope = 1.0 - 1.0 / ratio

    attack_c = math.exp(-hop / max(1.0, sample_rate * 0.012))
    release_c = math.exp(-hop / max(1.0, sample_rate * 0.140))

    comp_db = np.zeros(num_frames, dtype=np.float32)
    env_db = 0.0

    for i in range(num_frames):
        s = i * hop
        e = min(n, s + hop * 2)
        lvl = 20.0 * math.log10(float(np.sqrt(np.mean(x[s:e] * x[s:e]) + 1e-16)))
        over = lvl - thresh_db
        if over <= -knee_db * 0.5:
            gr = 0.0
        elif over >= knee_db * 0.5:
            gr = -over * slope
        else:
            w = over + knee_db * 0.5
            gr = -slope * (w * w) / (2.0 * knee_db)

        if gr < env_db:
            env_db = attack_c * env_db + (1.0 - attack_c) * gr
        else:
            env_db = release_c * env_db + (1.0 - release_c) * gr
        comp_db[i] = env_db

    frame_centers = np.minimum(n - 1, np.arange(num_frames, dtype=np.float32) * hop + hop * 0.5)
    sample_gain = np.power(10.0, np.interp(np.arange(n, dtype=np.float32), frame_centers, comp_db) / 20.0)
    return (x * sample_gain).astype(np.float32).tolist()
