"""Check the microphone: repeats 10-second recordings and reports the background noise and voice level."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

GOOD_NOISE_DBFS = -65.0
BAD_NOISE_DBFS = -55.0
GOOD_VOICE_MARGIN_DB = 25.0


def measure(samples) -> tuple[float, float, float]:
    """Return (background noise, loudest sound, noise change during the take) in dB."""
    x = np.asarray(samples, dtype=np.float64)
    if len(x) < 480:
        lvl = float(10.0 * np.log10(np.mean(x ** 2) + 1e-12)) if len(x) else -120.0
        return lvl, lvl, 0.0
    frames = x[:len(x) // 480 * 480].reshape(-1, 480)
    level = 10.0 * np.log10(np.mean(frames ** 2, axis=1) + 1e-12)
    thirds = [float(np.percentile(part, 15)) for part in np.array_split(level, 3) if len(part)]
    return float(np.percentile(level, 15)), float(np.percentile(level, 98)), max(thirds) - min(thirds)


def verdict(noise: float, loudest: float, change: float) -> str:
    if noise > BAD_NOISE_DBFS:
        text = "BAD: too much noise. Voice commands cannot work like this."
    elif noise > GOOD_NOISE_DBFS:
        text = "FAIR: some noise. Commands may be missed."
    elif loudest - noise < GOOD_VOICE_MARGIN_DB:
        text = "QUIET BACKGROUND, but the voice is weak. If you were speaking, move closer."
    else:
        text = "GOOD: quiet background and a clear voice."
    if change > 8.0:
        text += " The noise level jumped during the take: suspect a loose wire."
    return text


def report(samples) -> None:
    noise, loudest, change = measure(samples)
    print(f"  Background noise: {noise:6.1f} dBFS   (want below {GOOD_NOISE_DBFS:.0f})")
    print(f"  Loudest sound:    {loudest:6.1f} dBFS   ({loudest - noise:.0f} dB above noise, want {GOOD_VOICE_MARGIN_DB:.0f}+)")
    print(f"  {verdict(noise, loudest, change)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default="COM4")
    parser.add_argument("--file", type=Path, help="Check a saved WAV file instead of recording")
    args = parser.parse_args()
    if args.file:
        from audio_processing.wav_io import read_mono_pcm16

        report(read_mono_pcm16(args.file)[1])
        return

    import serial
    from record_audio import (
        BAUD_RATE,
        available_ports_summary,
        capture_take,
        open_esp32_serial,
        wait_until_esp32_ready,
    )

    try:
        with open_esp32_serial(args.port, BAUD_RATE) as ser:
            wait_until_esp32_ready(ser)
            while True:
                input("\nChange one thing, then press Enter and speak a few words (Ctrl+C to stop)... ")
                report(np.frombuffer(bytes(capture_take(ser)), dtype="<i2") / 32768.0)
    except KeyboardInterrupt:
        print("\nStopped.")
    except serial.SerialException as error:
        print(f"\nSerial error: {error}\nDetected serial ports: {available_ports_summary()}")
    except (TimeoutError, RuntimeError) as error:
        print(f"\nError: {error}")


if __name__ == "__main__":
    main()
