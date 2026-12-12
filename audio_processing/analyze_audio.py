"""Command-line diagnostic tool for captured WAV files."""

from __future__ import annotations

import argparse
from pathlib import Path

from .diagnostics import analyze, plot_diagnostics, print_report
from .wav_io import read_mono_pcm16


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze an ESP32 voice recording")
    parser.add_argument("input", type=Path)
    parser.add_argument("--speech-threshold-dbfs", type=float, default=None)
    parser.add_argument("--speech-start", type=float, default=None)
    parser.add_argument("--speech-end", type=float, default=None)
    parser.add_argument("--plot", type=Path, help="Save waveform/spectrum plot instead of opening it")
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f"Input WAV file was not found: {args.input}")
    rate, samples = read_mono_pcm16(args.input)
    window = None
    if args.speech_start is not None and args.speech_end is not None:
        window = (args.speech_start, args.speech_end)
    report = analyze(samples, rate, args.speech_threshold_dbfs, window)
    print_report(report)
    if args.plot is not None:
        plot_diagnostics(samples, rate, str(args.plot))


if __name__ == "__main__":
    main()
