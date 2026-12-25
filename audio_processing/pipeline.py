"""End-to-end studio voice-note restoration and enhancement pipeline."""

from __future__ import annotations

from dataclasses import dataclass
import math
import subprocess
import warnings

from .biquad_filters import high_pass, low_pass, voice_clarity_eq
from .dc_offset import remove_dc_offset
from .gain_control import (
    adaptive_gain,
    apply_gain,
    auto_gain_db,
    rms_dbfs,
    smooth_downward_expander,
    speech_compressor_agc,
)
from .neural_denoise import find_deep_filter, neural_denoise
from .noise_estimator import NoiseProfile, estimate_noise
from .peak_limiter import limit_peaks
from .restoration import declick_samples, remove_dma_buzz, remove_tonal_interference
from .spectral_noise_reduction import spectral_gate, studio_denoise, wiener_filter
from .vad import SpeechSegment, speech_segments


@dataclass(frozen=True)
class ProcessingConfig:
    high_pass_hz: float = 85.0
    low_pass_hz: float = 6800.0
    gain_db: float | None = None  # None = automatic speech-referenced leveling
    limiter_ceiling_dbfs: float = -1.0
    noise_reduction: str = "auto"  # auto (ai if installed, else studio) | ai | studio | wiener | spectral-gate | none
    adaptive_gain_enabled: bool = True
    silence_threshold_dbfs: float | None = None  # None = adaptive noise-floor VAD threshold
    min_speech_ms: float = 180.0
    hangover_ms: float = 150.0
    declick_enabled: bool = True
    buzz_removal_enabled: bool = True
    hum_removal_enabled: bool = True
    max_reduction_db: float | None = None  # None = 24 dB for ai, 15 dB for studio
    voice_eq_enabled: bool = True
    expander_enabled: bool = True


def _split_speech_and_silence(
    samples: list[float],
    sample_rate: int,
    segments: list[SpeechSegment],
) -> tuple[list[float], list[float]]:
    if not segments:
        return [], samples[:]
    n = len(samples)
    in_speech = [False] * n
    for seg in segments:
        s = max(0, int(seg.start_seconds * sample_rate))
        e = min(n, int(seg.end_seconds * sample_rate))
        for idx in range(s, e):
            in_speech[idx] = True
    speech = [samples[i] for i in range(n) if in_speech[i]]
    silence = [samples[i] for i in range(n) if not in_speech[i]]
    return speech, silence


def process_samples(samples: list[float], sample_rate: int, config: ProcessingConfig | None = None) -> list[float]:
    if config is None:
        config = ProcessingConfig()
    if not samples:
        return []

    valid_modes = {"auto", "ai", "none", "spectral-gate", "wiener", "studio"}
    if config.noise_reduction not in valid_modes:
        raise ValueError(f"noise_reduction must be one of {sorted(valid_modes)}")

    mode = config.noise_reduction
    fall_back_to_studio = mode == "auto"
    if mode == "auto":
        mode = "ai" if find_deep_filter() and 48000 % sample_rate == 0 else "studio"

    # 1. Remove static DC offset
    processed = remove_dc_offset(samples)

    # 2. Repair isolated I2S bit-glitches and sharp transient clicks before filtering/STFT
    if config.declick_enabled:
        processed = declick_samples(processed, sample_rate)

    # 3. Steep 4th-order Butterworth band-limiting (strips sub-85 Hz rumble & >6.8 kHz MEMS hiss)
    processed = high_pass(processed, sample_rate, config.high_pass_hz, order=4)
    processed = low_pass(processed, sample_rate, min(config.low_pass_hz, sample_rate * 0.48), order=4)

    # 3b. Subtract the buzz locked to the ESP32 DMA buffer rate (no-op when absent)
    if config.buzz_removal_enabled:
        processed, _ = remove_dma_buzz(processed, sample_rate)

    # 4. Detect active speech and estimate background noise profile
    segments = speech_segments(
        processed,
        sample_rate,
        threshold_dbfs=config.silence_threshold_dbfs,
        min_speech_ms=config.min_speech_ms,
        hangover_ms=config.hangover_ms,
    )
    noise: NoiseProfile = estimate_noise(processed, sample_rate, speech_segments=segments)

    # 5. Surgical notch removal for stationary 50/60 Hz hum, 1 kHz USB SOF whine, & regulator EMI
    if config.hum_removal_enabled:
        noise_ref = noise.samples if noise.confirmed else None
        processed, _ = remove_tonal_interference(processed, sample_rate, noise_samples=noise_ref)
        if noise.confirmed:
            noise = estimate_noise(processed, sample_rate, speech_segments=segments)

    # 6. Broadband spectral denoising
    if mode == "ai":
        limit_db = 24.0 if config.max_reduction_db is None else abs(config.max_reduction_db)
        try:
            processed = neural_denoise(processed, sample_rate, max_reduction_db=limit_db)
        except (RuntimeError, OSError, subprocess.SubprocessError) as error:
            if not fall_back_to_studio:
                raise
            warnings.warn(f"{error} Using the studio denoiser instead.")
            mode = "studio"
    if mode == "studio":
        limit_db = 15.0 if config.max_reduction_db is None else abs(config.max_reduction_db)
        processed = studio_denoise(processed, sample_rate, noise=noise, floor_db=-limit_db)
    elif mode in {"spectral-gate", "wiener"}:
        if not noise.confirmed:
            raise RuntimeError(
                "Noise reduction was not applied: no confirmed non-speech frames were found. "
                "Use --noise-reduction studio (which tracks noise continuously) or record a brief silence pause."
            )
        if mode == "spectral-gate":
            processed = spectral_gate(processed, noise)
        else:
            processed = wiener_filter(processed, noise)

    # Re-evaluate speech & residual noise after spectral cleanup
    post_segments = speech_segments(
        processed,
        sample_rate,
        threshold_dbfs=config.silence_threshold_dbfs,
        min_speech_ms=config.min_speech_ms,
        hangover_ms=config.hangover_ms,
    ) or segments
    speech_part, silence_part = _split_speech_and_silence(processed, sample_rate, post_segments)

    # 7. Smooth downward expander quiets pauses between words without clipping consonants
    if config.expander_enabled and mode != "none" and silence_part:
        residual_floor = rms_dbfs(silence_part)
        speech_lvl = rms_dbfs(speech_part) if speech_part else -math.inf
        if math.isfinite(residual_floor):
            if math.isfinite(speech_lvl) and speech_lvl > residual_floor + 6.0:
                gate_thresh = min(speech_lvl - 6.0, residual_floor + 5.5)
            else:
                gate_thresh = residual_floor + 4.5
            processed = smooth_downward_expander(processed, sample_rate, threshold_dbfs=gate_thresh)

    # 8. Vocal presence & mud-cut EQ tailored for INMP441
    if config.voice_eq_enabled:
        processed = voice_clarity_eq(processed, sample_rate)

    # 9. Leveling / Dynamic Range Control
    speech_part, silence_part = _split_speech_and_silence(processed, sample_rate, post_segments)
    if config.gain_db is not None:
        processed = apply_gain(processed, config.gain_db)
    elif config.adaptive_gain_enabled:
        if mode in {"ai", "studio"}:
            processed = speech_compressor_agc(
                processed,
                sample_rate,
                speech_samples=speech_part,
                noise_samples=silence_part,
            )
        else:
            processed = adaptive_gain(processed, reference_samples=speech_part) if speech_part else processed
    else:
        processed = apply_gain(processed, auto_gain_db(processed))

    # 10. Distortion-free lookahead peak limiter
    return limit_peaks(processed, config.limiter_ceiling_dbfs, sample_rate=sample_rate)
