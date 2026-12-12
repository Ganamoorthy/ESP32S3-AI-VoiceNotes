"""Pre-STFT audio restoration: I2S click/glitch repair and adaptive mains/USB tonal EMI notch removal."""

from __future__ import annotations

from .biquad_filters import notch_filter


def declick_samples(
    samples: list[float],
    sample_rate: int,
    threshold_sigma: float = 6.5,
    max_burst_samples: int = 5,
) -> list[float]:
    """Detect and interpolate isolated digital I2S bit-glitches and sharp impulse clicks.

    Impulsive clicks otherwise scatter broadband energy across every STFT bin.
    """
    if len(samples) < 32:
        return samples[:]

    try:
        import numpy as np
    except ImportError:
        return samples[:]

    x = np.asarray(samples, dtype=np.float64).copy()
    diff = np.abs(np.diff(x, prepend=x[0]))

    block_size = max(64, int(sample_rate * 0.020))  # 20 ms local windows
    n = len(x)
    flagged = np.zeros(n, dtype=bool)

    for start in range(0, n, block_size):
        end = min(n, start + block_size)
        d_block = diff[start:end]
        med = float(np.median(d_block))
        mad = float(np.median(np.abs(d_block - med))) * 1.4826
        scale = max(mad, 1e-5)
        # Only flag extreme isolated first-difference outliers
        outliers = d_block > (med + threshold_sigma * scale)
        if np.any(outliers) and np.mean(outliers) < 0.05:
            flagged[start:end] = outliers

    if not np.any(flagged):
        return samples[:]

    # Interpolate only narrow bursts (<= max_burst_samples) so plosives/consonants are untouched
    idx = 0
    while idx < n:
        if not flagged[idx]:
            idx += 1
            continue
        run_end = idx
        while run_end < n and flagged[run_end]:
            run_end += 1
        burst_len = run_end - idx
        if burst_len <= max_burst_samples:
            left_idx = max(0, idx - 1)
            right_idx = min(n - 1, run_end)
            left_val = x[left_idx]
            right_val = x[right_idx]
            span = max(1, right_idx - left_idx)
            for k in range(idx, run_end):
                alpha = (k - left_idx) / span
                x[k] = (1.0 - alpha) * left_val + alpha * right_val
        idx = run_end

    return x.tolist()


def detect_tonal_interference_hz(
    samples: list[float],
    sample_rate: int,
    noise_samples: list[float] | None = None,
    max_notches: int = 8,
) -> list[float]:
    """Identify narrowband stationary hum and electronic EMI whine frequencies (Hz).

    Checks mains hum (50/60 Hz + harmonics), USB 1 kHz Start-Of-Frame whine,
    UART burst harmonics (62.5 Hz multiples), and switching regulator tones,
    verifying temporal stationarity so human voice pitch is never notched.
    """
    try:
        import numpy as np
    except ImportError:
        return []

    analysis_source = noise_samples if (noise_samples and len(noise_samples) >= 2048) else samples
    if len(analysis_source) < 2048:
        return []

    values = np.asarray(analysis_source, dtype=np.float64)
    nfft = min(4096, 1 << (len(values).bit_length() - 1))
    if nfft < 1024:
        return []
    hop = nfft // 2
    window = np.hanning(nfft)

    frames = []
    for start in range(0, len(values) - nfft + 1, hop):
        spec = np.abs(np.fft.rfft(values[start:start + nfft] * window)) ** 2
        frames.append(spec)
    if not frames:
        return []

    psd_frames = np.asarray(frames)
    # Use 30th-percentile / median power across frames so transient speech harmonics drop out
    stationary_psd = np.percentile(psd_frames, 35, axis=0) if noise_samples is None else np.median(psd_frames, axis=0)
    psd_db = 10.0 * np.log10(np.maximum(stationary_psd, 1e-16))
    freqs = np.fft.rfftfreq(nfft, 1.0 / sample_rate)
    bin_hz = sample_rate / nfft

    known_emi_Grid = set()
    for base in (50.0, 60.0, 62.5, 1000.0):
        mult = 1
        while base * mult < sample_rate * 0.46 and mult <= 10:
            known_emi_Grid.add(base * mult)
            mult += 1

    candidates: list[tuple[float, float]] = []
    half_neighborhood = max(6, int(round(140.0 / bin_hz)))
    guard_bins = max(2, int(round(14.0 / bin_hz)))

    min_bin = max(2, int(round(45.0 / bin_hz)))
    max_bin = min(len(psd_db) - 3, int(round((sample_rate * 0.46) / bin_hz)))

    for k in range(min_bin, max_bin):
        # Local maximum check
        if not (psd_db[k] > psd_db[k - 1] and psd_db[k] >= psd_db[k + 1]):
            continue

        lo = max(1, k - half_neighborhood)
        hi = min(len(psd_db), k + half_neighborhood + 1)
        neighbors = np.concatenate([
            psd_db[lo:max(lo, k - guard_bins)],
            psd_db[min(hi, k + guard_bins + 1):hi],
        ])
        if len(neighbors) < 6:
            continue

        local_floor_db = float(np.median(neighbors))
        prominence_db = float(psd_db[k] - local_floor_db)

        freq_hz = float(freqs[k])
        near_known_emi = any(abs(freq_hz - target) <= max(4.0, bin_hz * 1.5) for target in known_emi_Grid)
        required_prominence = 7.5 if near_known_emi else 11.5

        if prominence_db >= required_prominence:
            # Parabolic interpolation for sub-bin frequency accuracy
            alpha, beta, gamma = psd_db[k - 1], psd_db[k], psd_db[k + 1]
            denom = alpha - 2.0 * beta + gamma
            delta = 0.5 * (alpha - gamma) / denom if abs(denom) > 1e-9 else 0.0
            exact_hz = (k + max(-0.5, min(0.5, delta))) * bin_hz
            candidates.append((prominence_db, exact_hz))

    candidates.sort(reverse=True)
    selected_hz: list[float] = []
    for _, hz in candidates:
        if all(abs(hz - existing) > 18.0 for existing in selected_hz):
            selected_hz.append(hz)
            if len(selected_hz) >= max_notches:
                break

    return sorted(selected_hz)


def remove_tonal_interference(
    samples: list[float],
    sample_rate: int,
    noise_samples: list[float] | None = None,
    max_notches: int = 8,
) -> tuple[list[float], list[float]]:
    """Detect and notch out narrowband hum and USB/UART tonal whine."""
    detected_hz = detect_tonal_interference_hz(samples, sample_rate, noise_samples, max_notches=max_notches)
    cleaned = samples
    for freq_hz in detected_hz:
        # Higher Q at higher frequencies keeps notch bandwidth surgical (~15-35 Hz)
        q = min(45.0, max(18.0, freq_hz / 22.0))
        cleaned = notch_filter(cleaned, sample_rate, freq_hz, q=q)
    return cleaned, detected_hz
