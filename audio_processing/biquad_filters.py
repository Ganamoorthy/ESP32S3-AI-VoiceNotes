"""Stable biquad IIR filters: Butterworth cascades, surgical notches, and voice clarity EQ."""

from __future__ import annotations

import math


class Biquad:
    def __init__(self, b0: float, b1: float, b2: float, a1: float, a2: float) -> None:
        self.b0, self.b1, self.b2 = b0, b1, b2
        self.a1, self.a2 = a1, a2
        self.z1 = self.z2 = 0.0

    def process(self, samples: list[float]) -> list[float]:
        b0, b1, b2 = self.b0, self.b1, self.b2
        a1, a2 = self.a1, self.a2
        z1, z2 = self.z1, self.z2
        output = [0.0] * len(samples)
        for idx, x0 in enumerate(samples):
            y0 = b0 * x0 + z1
            z1 = b1 * x0 - a1 * y0 + z2
            z2 = b2 * x0 - a2 * y0
            output[idx] = y0
        self.z1, self.z2 = z1, z2
        return output


def _validate_freq(sample_rate: int, freq_hz: float) -> None:
    if not 0.0 < freq_hz < sample_rate / 2.0:
        raise ValueError("Frequency must be strictly between 0 and Nyquist frequency")


def _design_butterworth_section(sample_rate: int, cutoff_hz: float, high_pass_mode: bool, q: float = 1.0 / math.sqrt(2.0)) -> Biquad:
    _validate_freq(sample_rate, cutoff_hz)
    omega = 2.0 * math.pi * cutoff_hz / sample_rate
    alpha = math.sin(omega) / (2.0 * q)
    cos_omega = math.cos(omega)
    a0 = 1.0 + alpha
    if high_pass_mode:
        b0 = (1.0 + cos_omega) / 2.0
        b1 = -(1.0 + cos_omega)
        b2 = b0
    else:
        b0 = (1.0 - cos_omega) / 2.0
        b1 = 1.0 - cos_omega
        b2 = b0
    return Biquad(b0 / a0, b1 / a0, b2 / a0, -2.0 * cos_omega / a0, (1.0 - alpha) / a0)


def design_notch(sample_rate: int, center_hz: float, q: float = 25.0) -> Biquad:
    _validate_freq(sample_rate, center_hz)
    omega = 2.0 * math.pi * center_hz / sample_rate
    alpha = math.sin(omega) / (2.0 * max(0.5, q))
    cos_omega = math.cos(omega)
    a0 = 1.0 + alpha
    return Biquad(
        1.0 / a0,
        (-2.0 * cos_omega) / a0,
        1.0 / a0,
        (-2.0 * cos_omega) / a0,
        (1.0 - alpha) / a0,
    )


def design_peaking_eq(sample_rate: int, center_hz: float, gain_db: float, q: float = 1.0) -> Biquad:
    _validate_freq(sample_rate, center_hz)
    amp = 10.0 ** (gain_db / 40.0)
    omega = 2.0 * math.pi * center_hz / sample_rate
    alpha = math.sin(omega) / (2.0 * max(0.1, q))
    cos_omega = math.cos(omega)
    a0 = 1.0 + alpha / amp
    return Biquad(
        (1.0 + alpha * amp) / a0,
        (-2.0 * cos_omega) / a0,
        (1.0 - alpha * amp) / a0,
        (-2.0 * cos_omega) / a0,
        (1.0 - alpha / amp) / a0,
    )


def _prime_and_run(section: Biquad, samples: list[float]) -> list[float]:
    if not samples:
        return []
    # Prime steady-state filter delay registers with initial sample value to prevent startup click
    dc_gain = (section.b0 + section.b1 + section.b2) / max(1e-9, 1.0 + section.a1 + section.a2)
    x_init = samples[0]
    y_init = dc_gain * x_init
    section.z2 = section.b2 * x_init - section.a2 * y_init
    section.z1 = section.b1 * x_init - section.a1 * y_init + section.z2
    return section.process(samples)


def high_pass(samples: list[float], sample_rate: int, cutoff_hz: float = 80.0, order: int = 2) -> list[float]:
    """Apply 2nd-order (default) or 4th-order Butterworth high-pass filter."""
    if order >= 4:
        qs = (0.54119610, 1.30656296)
    else:
        qs = (1.0 / math.sqrt(2.0),)
    out = samples
    for q in qs:
        out = _prime_and_run(_design_butterworth_section(sample_rate, cutoff_hz, True, q), out)
    return out


def low_pass(samples: list[float], sample_rate: int, cutoff_hz: float = 7000.0, order: int = 2) -> list[float]:
    """Apply 2nd-order (default) or 4th-order Butterworth low-pass filter."""
    if order >= 4:
        qs = (0.54119610, 1.30656296)
    else:
        qs = (1.0 / math.sqrt(2.0),)
    out = samples
    for q in qs:
        out = _prime_and_run(_design_butterworth_section(sample_rate, cutoff_hz, False, q), out)
    return out


def notch_filter(samples: list[float], sample_rate: int, center_hz: float, q: float = 25.0) -> list[float]:
    if not 0.0 < center_hz < sample_rate / 2.0:
        return samples[:]
    return _prime_and_run(design_notch(sample_rate, center_hz, q), samples)


def voice_clarity_eq(samples: list[float], sample_rate: int) -> list[float]:
    """Tailored vocal clarity EQ for INMP441 MEMS microphone recordings.

    - Cuts 220 Hz boxy proximity muddiness (-2.0 dB)
    - Boosts 2800 Hz consonant articulation and intelligibility (+2.5 dB)
    - Gently tames 5300 Hz MEMS diaphragm resonance/sibilant harshness (-1.5 dB)
    """
    if not samples:
        return []
    nyquist = sample_rate / 2.0
    stages: list[tuple[float, float, float]] = [
        (220.0, -2.0, 1.2),
        (2800.0, 2.5, 1.0),
        (5300.0, -1.5, 1.4),
    ]
    out = samples
    for freq_hz, gain_db, q in stages:
        if freq_hz < nyquist * 0.92:
            out = _prime_and_run(design_peaking_eq(sample_rate, freq_hz, gain_db, q), out)
    return out
