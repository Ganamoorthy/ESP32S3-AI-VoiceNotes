"""Optional AI speech denoiser: runs the offline DeepFilterNet command-line program."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from .wav_io import read_mono_pcm16, write_mono_pcm16

MODEL_RATE = 48000  # DeepFilterNet works at 48 kHz only
TOOLS_DIR = Path(__file__).resolve().parent.parent / "tools"
DOWNLOAD_PAGE = "https://github.com/Rikorose/DeepFilterNet/releases/tag/v0.5.6"


def find_deep_filter() -> Path | None:
    """Locate the program: DEEP_FILTER_EXE, then tools/, then PATH."""
    configured = os.environ.get("DEEP_FILTER_EXE")
    if configured:
        return Path(configured) if Path(configured).is_file() else None
    for name in ("deep-filter.exe", "deep-filter"):
        if (TOOLS_DIR / name).is_file():
            return TOOLS_DIR / name
    on_path = shutil.which("deep-filter")
    return Path(on_path) if on_path else None


def _resample(values, new_length: int):
    """Band-limited FFT resampling between 16 kHz and 48 kHz."""
    import numpy as np

    spectrum = np.fft.rfft(values)
    resized = np.zeros(new_length // 2 + 1, dtype=complex)
    count = min(len(spectrum), len(resized))
    resized[:count] = spectrum[:count]
    return np.fft.irfft(resized, new_length) * (new_length / len(values))


def neural_denoise(samples: list[float], sample_rate: int, max_reduction_db: float = 24.0) -> list[float]:
    """Denoise speech with DeepFilterNet, keeping length, timing, and level."""
    import numpy as np

    program = find_deep_filter()
    if program is None:
        raise RuntimeError(
            f"The AI denoiser was not found. Download deep-filter from {DOWNLOAD_PAGE}, "
            f"save it as {TOOLS_DIR / 'deep-filter.exe'}, or use --noise-reduction studio."
        )
    if MODEL_RATE % sample_rate != 0:
        raise ValueError(f"The AI denoiser needs a sample rate that divides {MODEL_RATE} Hz")
    if not samples:
        return []
    x = np.asarray(samples, dtype=np.float64)
    peak = float(np.max(np.abs(x)))
    if peak == 0.0:
        return samples[:]

    factor = MODEL_RATE // sample_rate
    pad = sample_rate // 4  # keeps FFT resampling wrap-around out of the clip
    padded = np.pad(x, pad)
    # Quiet recordings are raised first so the 16-bit WAV hand-off adds no audible noise.
    scale = 0.5 / peak
    upsampled = _resample(padded * scale, len(padded) * factor)

    with tempfile.TemporaryDirectory() as directory:
        source = Path(directory) / "voice.wav"
        output_dir = Path(directory) / "out"
        write_mono_pcm16(source, MODEL_RATE, upsampled.tolist())
        result = subprocess.run(
            [str(program), "--compensate-delay", "--atten-lim-db", str(abs(max_reduction_db)),
             "--output-dir", str(output_dir), str(source)],
            capture_output=True, text=True, errors="replace", timeout=300,
        )
        cleaned_path = output_dir / source.name
        if result.returncode != 0 or not cleaned_path.is_file():
            raise RuntimeError(f"The AI denoiser failed: {(result.stderr or result.stdout).strip()[-500:]}")
        _, cleaned = read_mono_pcm16(cleaned_path)

    # The program may drop the last partial frame; restore the exact length.
    full = np.zeros(len(upsampled))
    count = min(len(full), len(cleaned))
    full[:count] = cleaned[:count]
    return (_resample(full, len(padded))[pad:pad + len(x)] / scale).tolist()
