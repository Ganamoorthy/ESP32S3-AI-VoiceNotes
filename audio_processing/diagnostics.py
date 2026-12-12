"""Recording diagnostics, before/after SNR comparison, and waveform/spectrum plots."""

from __future__ import annotations

from dataclasses import dataclass
import math

from .gain_control import peak_dbfs, rms_dbfs
from .vad import SpeechSegment, adaptive_threshold_dbfs, speech_segments


@dataclass(frozen=True)
class AudioReport:
    duration_seconds: float
    overall_rms_dbfs: float
    peak_dbfs: float
    clipped_samples: int
    per_second_rms_dbfs: list[float]
    speech_segments: list[SpeechSegment]
    speech_rms_dbfs: float
    background_rms_dbfs: float
    speech_to_background_db: float
    vad_threshold_dbfs: float
    warning: str | None


def analyze(
    samples: list[float],
    sample_rate: int,
    speech_threshold_dbfs: float | None = None,
    expected_speech: tuple[float, float] | None = None,
) -> AudioReport:
    per_second = [
        rms_dbfs(samples[start:start + sample_rate])
        for start in range(0, len(samples), sample_rate)
    ]
    vad_threshold = (
        speech_threshold_dbfs
        if speech_threshold_dbfs is not None
        else adaptive_threshold_dbfs(samples, sample_rate)
    )
    segments = speech_segments(samples, sample_rate, speech_threshold_dbfs)
    if expected_speech and expected_speech[1] <= len(samples) / sample_rate:
        speech_start, speech_end = expected_speech
        s_idx = int(speech_start * sample_rate)
        e_idx = int(speech_end * sample_rate)
        speech_samples = samples[s_idx:e_idx]
        silence_samples = samples[:s_idx] + samples[e_idx:]
    else:
        n = len(samples)
        in_speech = [False] * n
        for seg in segments:
            s = max(0, int(seg.start_seconds * sample_rate))
            e = min(n, int(seg.end_seconds * sample_rate))
            for idx in range(s, e):
                in_speech[idx] = True
        speech_samples = [samples[i] for i in range(n) if in_speech[i]]
        silence_samples = [samples[i] for i in range(n) if not in_speech[i]]

    speech_rms = rms_dbfs(speech_samples)
    background_rms = rms_dbfs(silence_samples)
    level_difference = speech_rms - background_rms
    warning = None
    if speech_samples and silence_samples and level_difference <= 0.0:
        warning = "Detected speech is no louder than the detected background; check microphone placement and VAD threshold."
    elif len(segments) == 0:
        warning = "No speech segment met the adaptive threshold and minimum-duration rule; inspect the microphone signal before noise reduction."
    return AudioReport(
        len(samples) / sample_rate,
        rms_dbfs(samples),
        peak_dbfs(samples),
        sum(abs(sample) >= 1.0 for sample in samples),
        per_second,
        segments,
        speech_rms,
        background_rms,
        level_difference,
        vad_threshold,
        warning,
    )


def print_report(report: AudioReport) -> None:
    print(f"Duration: {report.duration_seconds:.2f} seconds")
    print(f"Overall RMS: {report.overall_rms_dbfs:.2f} dBFS")
    print(f"Peak: {report.peak_dbfs:.2f} dBFS")
    print(f"Clipped samples: {report.clipped_samples}")
    print(f"Speech RMS: {report.speech_rms_dbfs:.2f} dBFS")
    print(f"Background RMS: {report.background_rms_dbfs:.2f} dBFS")
    print(f"Speech/background difference (SNR): {report.speech_to_background_db:.2f} dB")
    print(f"VAD threshold: {report.vad_threshold_dbfs:.2f} dBFS")
    print("RMS by second:")
    for index, level in enumerate(report.per_second_rms_dbfs, 1):
        print(f"  {index:02d}: {level:.2f} dBFS")
    print("Speech segments:")
    for segment in report.speech_segments:
        print(f"  {segment.start_seconds:.2f}s - {segment.end_seconds:.2f}s")
    if report.warning:
        print(f"WARNING: {report.warning}")


def print_comparison_report(before: AudioReport, after: AudioReport) -> None:
    """Print a concise before-vs-after voice quality & SNR summary."""
    print("\nVoice Quality Summary (Before -> After):")
    print(f"  Speech RMS:       {before.speech_rms_dbfs:6.2f} dBFS -> {after.speech_rms_dbfs:6.2f} dBFS")
    print(f"  Background Noise: {before.background_rms_dbfs:6.2f} dBFS -> {after.background_rms_dbfs:6.2f} dBFS")
    print(f"  Peak Level:       {before.peak_dbfs:6.2f} dBFS -> {after.peak_dbfs:6.2f} dBFS")
    if math.isfinite(before.speech_to_background_db) and math.isfinite(after.speech_to_background_db):
        snr_gain = after.speech_to_background_db - before.speech_to_background_db
        print(
            f"  Speech-to-Noise:  {before.speech_to_background_db:6.2f} dB   -> "
            f"{after.speech_to_background_db:6.2f} dB ({snr_gain:+.2f} dB SNR improvement)"
        )


def plot_diagnostics(samples: list[float], sample_rate: int, output_path: str | None = None) -> None:
    """Display or save waveform and frequency spectrum; requires NumPy and Matplotlib."""
    try:
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError as error:
        raise RuntimeError("Plots require NumPy and Matplotlib. Install requirements-audio.txt.") from error
    times = np.arange(len(samples)) / sample_rate
    values = np.asarray(samples)
    spectrum = np.fft.rfft(values * np.hanning(len(values)))
    frequencies = np.fft.rfftfreq(len(values), 1.0 / sample_rate)
    figure, axes = plt.subplots(2, 1, figsize=(12, 7))
    axes[0].plot(times, values, linewidth=0.5)
    axes[0].set(title="Waveform", xlabel="Time (seconds)", ylabel="Amplitude")
    axes[1].plot(frequencies, 20 * np.log10(np.maximum(np.abs(spectrum), 1e-10)), linewidth=0.7)
    axes[1].set(title="Frequency spectrum", xlabel="Frequency (Hz)", ylabel="Magnitude (dB)")
    axes[1].set_xlim(0, sample_rate / 2)
    figure.tight_layout()
    if output_path:
        figure.savefig(output_path, dpi=150)
        print(f"Plot saved: {output_path}")
    else:
        plt.show()
