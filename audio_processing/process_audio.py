"""Run the studio laptop audio-processing pipeline on an ESP32 WAV recording."""

from __future__ import annotations

import argparse
from pathlib import Path

from .diagnostics import analyze, print_comparison_report, print_report
from .pipeline import ProcessingConfig, process_samples
from .restoration import detect_tonal_interference_hz
from .wav_io import read_mono_pcm16, write_mono_pcm16


def main() -> None:
    parser = argparse.ArgumentParser(description="Enhance an ESP32 WAV voice recording to studio clarity")
    parser.add_argument("input", nargs="?", type=Path, default=Path("recording.wav"))
    parser.add_argument("--original-output", type=Path, default=Path("original.wav"))
    parser.add_argument("--processed-output", type=Path, default=Path("processed.wav"))
    parser.add_argument("--gain-db", type=float, default=None, help="Fixed gain in dB; smart speech leveling if omitted")
    parser.add_argument("--high-pass-hz", type=float, default=85.0)
    parser.add_argument("--low-pass-hz", type=float, default=6800.0)
    parser.add_argument("--ceiling-dbfs", type=float, default=-1.0)
    parser.add_argument(
        "--noise-reduction",
        choices=("auto", "ai", "studio", "wiener", "spectral-gate", "none"),
        default="auto",
        help="Denoising algorithm (default: auto = DeepFilterNet AI if installed in tools/, otherwise studio)",
    )
    parser.add_argument(
        "--no-adaptive-gain",
        action="store_true",
        help="Disable speech-referenced compressor/AGC and use simple peak auto-gain instead",
    )
    parser.add_argument("--adaptive-gain", action="store_true", help="Keep speech-referenced adaptive leveling enabled (default)")
    parser.add_argument("--no-declick", action="store_true", help="Disable I2S glitch/click repair")
    parser.add_argument("--no-buzz-removal", action="store_true", help="Disable removal of the ESP32 DMA buffer buzz (93.9 Hz)")
    parser.add_argument(
        "--max-reduction-db",
        type=float,
        default=None,
        help="Maximum noise reduction in dB for ai and studio; lower sounds more natural (default: 24 for ai, 15 for studio)",
    )
    parser.add_argument("--no-hum-removal", action="store_true", help="Disable automatic 50/60 Hz & USB tonal EMI notch removal")
    parser.add_argument("--no-voice-eq", action="store_true", help="Disable vocal clarity EQ")
    parser.add_argument("--no-expander", action="store_true", help="Disable smooth inter-word downward noise gate")
    parser.add_argument(
        "--silence-threshold-dbfs",
        type=float,
        default=None,
        help="Fixed VAD silence threshold in dBFS (default: automatic adaptive noise-floor threshold)",
    )
    parser.add_argument("--min-speech-ms", type=float, default=180.0)
    parser.add_argument("--hangover-ms", type=float, default=150.0)
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()

    if not args.input.is_file():
        parser.error(f"Input WAV file was not found: {args.input}. Run record_audio.py first.")

    sample_rate, samples = read_mono_pcm16(args.input)
    print("Input diagnostics:")
    before_report = analyze(samples, sample_rate)
    print_report(before_report)

    detected_tones = detect_tonal_interference_hz(samples, sample_rate)
    if detected_tones:
        tones_str = ", ".join(f"{hz:.1f} Hz" for hz in detected_tones)
        print(f"Detected narrowband hum/EMI tones: {tones_str}")

    if args.analyze_only:
        return

    write_mono_pcm16(args.original_output, sample_rate, samples)

    adaptive_enabled = not args.no_adaptive_gain
    config = ProcessingConfig(
        high_pass_hz=args.high_pass_hz,
        low_pass_hz=args.low_pass_hz,
        gain_db=args.gain_db,
        limiter_ceiling_dbfs=args.ceiling_dbfs,
        noise_reduction=args.noise_reduction,
        adaptive_gain_enabled=adaptive_enabled,
        silence_threshold_dbfs=args.silence_threshold_dbfs,
        min_speech_ms=args.min_speech_ms,
        hangover_ms=args.hangover_ms,
        declick_enabled=not args.no_declick,
        buzz_removal_enabled=not args.no_buzz_removal,
        max_reduction_db=args.max_reduction_db,
        hum_removal_enabled=not args.no_hum_removal,
        voice_eq_enabled=not args.no_voice_eq,
        expander_enabled=not args.no_expander,
    )

    processed = process_samples(samples, sample_rate, config)
    write_mono_pcm16(args.processed_output, sample_rate, processed)

    after_report = analyze(processed, sample_rate)
    print_comparison_report(before_report, after_report)
    print(f"\nOriginal copy: {args.original_output}")
    print(f"Enhanced output: {args.processed_output}")


if __name__ == "__main__":
    main()
