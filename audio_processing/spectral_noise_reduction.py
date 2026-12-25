"""NumPy-based spectral denoising: Studio OM-LSA/Ephraim-Malah denoiser, Wiener filter, and soft spectral gate."""

from __future__ import annotations

from .noise_estimator import NoiseProfile


def _require_numpy():
    try:
        import numpy as np
    except ImportError as error:
        raise RuntimeError(
            "Spectral noise reduction requires NumPy. Install requirements-audio.txt."
        ) from error
    return np


def _stft(samples: list[float], frame_length: int = 512, hop: int = 128):
    """COLA-compliant Hann STFT with symmetric edge reflection to prevent boundary artifacts."""
    np = _require_numpy()
    values = np.asarray(samples, dtype=np.float32)
    orig_len = len(values)
    if orig_len == 0:
        return np.zeros((0, frame_length // 2 + 1), dtype=np.complex64), np.hanning(frame_length).astype(np.float32), 0

    pad_mode = "reflect" if orig_len > frame_length else "edge"
    padded = np.pad(values, (frame_length, frame_length), mode=pad_mode)
    remainder = (len(padded) - frame_length) % hop
    if remainder != 0:
        padded = np.pad(padded, (0, hop - remainder), mode="edge")

    window = np.hanning(frame_length).astype(np.float32)
    num_frames = 1 + (len(padded) - frame_length) // hop
    strides = (padded.strides[0] * hop, padded.strides[0])
    framed = np.lib.stride_tricks.as_strided(
        padded,
        shape=(num_frames, frame_length),
        strides=strides,
    )
    spectra = np.fft.rfft(framed * window[None, :], axis=1)
    return spectra, window, orig_len


def _istft(spectra, window, hop: int, orig_len: int) -> list[float]:
    np = _require_numpy()
    if orig_len == 0 or spectra.shape[0] == 0:
        return []
    frame_length = (spectra.shape[1] - 1) * 2
    num_frames = spectra.shape[0]
    total_len = (num_frames - 1) * hop + frame_length

    time_frames = np.fft.irfft(spectra, n=frame_length, axis=1).astype(np.float32)
    time_frames *= window[None, :]

    output = np.zeros(total_len, dtype=np.float32)
    weights = np.zeros(total_len, dtype=np.float32)
    win_sq = window * window

    for idx in range(num_frames):
        start = idx * hop
        output[start:start + frame_length] += time_frames[idx]
        weights[start:start + frame_length] += win_sq

    output /= np.maximum(weights, 1e-8)
    extracted = output[frame_length:frame_length + orig_len]
    return extracted.tolist()


def _smooth_2d(matrix, time_kernel: int = 3, freq_kernel: int = 3):
    """Separable uniform/triangular 2D smoothing across time frames and frequency bins."""
    np = _require_numpy()
    out = matrix.copy()
    if freq_kernel >= 3 and out.shape[1] >= 3:
        out[:, 1:-1] = 0.22 * out[:, :-2] + 0.56 * out[:, 1:-1] + 0.22 * out[:, 2:]
    if time_kernel >= 3 and out.shape[0] >= 3:
        out[1:-1, :] = 0.25 * out[:-2, :] + 0.50 * out[1:-1, :] + 0.25 * out[2:, :]
    return out


def _robust_noise_psd_from_profile(noise: NoiseProfile, frame_length: int, hop: int, num_bins: int):
    np = _require_numpy()
    if not noise.samples or len(noise.samples) < 64:
        return None
    noise_spec, _, _ = _stft(noise.samples, frame_length, hop)
    if noise_spec.shape[0] == 0:
        return None
    power = np.abs(noise_spec) ** 2
    # Blend 85th percentile and mean so >85% of random Rayleigh noise peaks are covered
    p85 = np.percentile(power, 85, axis=0)
    mean_p = np.mean(power, axis=0)
    psd = 0.55 * p85 + 0.45 * mean_p
    if len(psd) != num_bins:
        return None
    return psd.astype(np.float32)


def _mcra_continuous_noise_psd(signal_power, init_psd=None, win_frames: int = 90):
    """Minimum Controlled Recursive Averaging (MCRA) continuous per-bin noise tracker.

    Tracks slowly varying noise floors and handles clips with minimal leading silence
    without mistaking speech formants for background noise.
    """
    np = _require_numpy()
    num_frames, num_bins = signal_power.shape
    smoothed = np.empty_like(signal_power)

    if init_psd is not None:
        smoothed[0] = init_psd
    else:
        early = min(num_frames, max(4, win_frames // 3))
        smoothed[0] = np.percentile(signal_power[:early], 25, axis=0)

    for t in range(1, num_frames):
        smoothed[t] = 0.80 * smoothed[t - 1] + 0.20 * signal_power[t]

    # Sliding window minimum across time for minimum-statistics baseline
    local_min = np.empty_like(smoothed)
    half_w = max(8, win_frames // 2)
    for t in range(num_frames):
        lo = max(0, t - half_w)
        hi = min(num_frames, t + half_w + 1)
        local_min[t] = np.min(smoothed[lo:hi], axis=0)

    # Bias compensation factor (~1.65 for smoothed Hann STFT Rayleigh noise)
    min_est = 1.65 * local_min
    sr_ratio = smoothed / np.maximum(min_est, 1e-14)
    # Local speech presence probability p(t, k) in [0, 1]
    spp = 1.0 / (1.0 + np.exp(np.clip(-1.5 * (sr_ratio - 2.8), -40.0, 40.0)))
    spp = _smooth_2d(spp, time_kernel=3, freq_kernel=3)

    noise_psd = np.empty_like(signal_power)
    noise_psd[0] = init_psd if init_psd is not None else min_est[0]

    for t in range(1, num_frames):
        alpha_d = 0.88 + 0.12 * spp[t]
        noise_psd[t] = alpha_d * noise_psd[t - 1] + (1.0 - alpha_d) * signal_power[t]

    if init_psd is not None:
        # Never drop far below the confirmed VAD silence noise profile
        noise_psd = np.maximum(noise_psd, 0.80 * init_psd[None, :])

    return noise_psd, spp


def spectral_gate(
    samples: list[float],
    noise: NoiseProfile,
    frame_length: int = 512,
    hop: int = 128,
    reduction_db: float = 18.0,
) -> list[float]:
    """Smooth soft-knee spectral gate with upper-quantile noise floor and 2D musical-noise smoothing."""
    if not samples:
        return []
    np = _require_numpy()
    signal_spectrum, window, length = _stft(samples, frame_length, hop)
    num_bins = signal_spectrum.shape[1]

    init_psd = _robust_noise_psd_from_profile(noise, frame_length, hop, num_bins)
    signal_power = np.abs(signal_spectrum) ** 2
    if init_psd is None:
        noise_psd, _ = _mcra_continuous_noise_psd(signal_power)
    else:
        noise_psd = init_psd[None, :]

    noise_mag = np.sqrt(np.maximum(noise_psd, 1e-16)) * 1.35  # 2.6 dB oversubtraction margin
    magnitude = np.abs(signal_spectrum)

    snr_db = 20.0 * np.log10(np.maximum(magnitude, 1e-10) / np.maximum(noise_mag, 1e-10))
    # Smooth sigmoid transition over [-3 dB, +6 dB] around threshold eliminates watery artifacts
    soft_mask = 1.0 / (1.0 + np.exp(np.clip(-0.75 * (snr_db - 1.5), -40.0, 40.0)))
    floor_gain = 10.0 ** (-abs(reduction_db) / 20.0)
    gain = floor_gain + (1.0 - floor_gain) * soft_mask
    gain = _smooth_2d(gain, time_kernel=3, freq_kernel=3)

    return _istft(signal_spectrum * gain, window, hop, length)


def wiener_filter(
    samples: list[float],
    noise: NoiseProfile,
    frame_length: int = 512,
    hop: int = 128,
    floor: float = 0.04,
) -> list[float]:
    """Decision-Directed (Ephraim-Malah) Wiener filter for musical-noise-free denoising."""
    if not samples:
        return []
    np = _require_numpy()
    signal_spectrum, window, length = _stft(samples, frame_length, hop)
    signal_power = np.abs(signal_spectrum) ** 2
    num_frames, num_bins = signal_power.shape

    init_psd = _robust_noise_psd_from_profile(noise, frame_length, hop, num_bins)
    if init_psd is None:
        noise_psd, _ = _mcra_continuous_noise_psd(signal_power)
    else:
        noise_psd = np.broadcast_to((init_psd * 1.55)[None, :], signal_power.shape)

    gain = np.empty_like(signal_power)
    dd_alpha = 0.95
    prev_post_snr = np.ones(num_bins, dtype=np.float32)
    prev_gain = np.ones(num_bins, dtype=np.float32)

    for t in range(num_frames):
        post_snr = signal_power[t] / np.maximum(noise_psd[t], 1e-14)
        if t == 0:
            prior_snr = np.maximum(post_snr - 1.0, 0.0)
        else:
            prior_snr = dd_alpha * (prev_gain ** 2) * prev_post_snr + (1.0 - dd_alpha) * np.maximum(post_snr - 1.0, 0.0)

        if num_bins >= 3:
            prior_snr[1:-1] = 0.2 * prior_snr[:-2] + 0.6 * prior_snr[1:-1] + 0.2 * prior_snr[2:]

        g = np.maximum(floor, prior_snr / (1.0 + prior_snr))
        gain[t] = g
        prev_post_snr = post_snr
        prev_gain = g

    gain = _smooth_2d(gain, time_kernel=3, freq_kernel=3)
    return _istft(signal_spectrum * gain, window, hop, length)


def studio_denoise(
    samples: list[float],
    sample_rate: int,
    noise: NoiseProfile | None = None,
    frame_length: int = 512,
    hop: int = 128,
    floor_db: float = -15.0,
) -> list[float]:
    """Flagship OM-LSA / Decision-Directed perceptual voice denoiser with MCRA noise tracking.

    Combines confirmed silence noise profiles with continuous minimum-statistics
    tracking, frequency-dependent perceptual oversubtraction (stronger in low
    rumble, gentler above 3800 Hz where quiet consonants sit close to the hiss), Speech
    Presence Probability (SPP) log-gain weighting, and musical-noise island suppression.
    """
    if not samples:
        return []
    np = _require_numpy()

    signal_spectrum, window, length = _stft(samples, frame_length, hop)
    signal_power = np.abs(signal_spectrum) ** 2
    num_frames, num_bins = signal_power.shape

    init_psd = _robust_noise_psd_from_profile(noise, frame_length, hop, num_bins) if (noise and noise.confirmed) else None
    win_frames = max(30, int(round(0.85 * sample_rate / hop)))
    noise_psd, mcra_spp = _mcra_continuous_noise_psd(signal_power, init_psd=init_psd, win_frames=win_frames)

    # Perceptual frequency-dependent oversubtraction curve alpha(f)
    freqs = np.fft.rfftfreq(frame_length, 1.0 / sample_rate).astype(np.float32)
    oversub = np.full(num_bins, 1.75, dtype=np.float32)
    oversub[freqs < 150.0] = 2.60
    high_mask = freqs > 3800.0
    if np.any(high_mask):
        ramp = np.clip((freqs[high_mask] - 3800.0) / max(1.0, (sample_rate * 0.5 - 3800.0)), 0.0, 1.0)
        oversub[high_mask] = 1.75 - 0.45 * ramp  # Ease off so quiet "s"/"f" consonants survive

    eff_noise = noise_psd * oversub[None, :]

    # Global voice-band (180 - 3600 Hz) frame SNR for macro speech activity probability
    voice_bins = (freqs >= 180.0) & (freqs <= min(3600.0, sample_rate * 0.45))
    if not np.any(voice_bins):
        voice_bins = np.ones(num_bins, dtype=bool)
    frame_voice_snr = np.sum(signal_power[:, voice_bins], axis=1) / np.maximum(np.sum(noise_psd[:, voice_bins], axis=1), 1e-14)
    frame_voice_snr_db = 10.0 * np.log10(np.maximum(frame_voice_snr, 1e-6))
    frame_spp = 1.0 / (1.0 + np.exp(np.clip(-0.65 * (frame_voice_snr_db - 3.5), -40.0, 40.0)))
    if num_frames >= 5:
        kernel = np.array([0.15, 0.25, 0.35, 0.15, 0.10], dtype=np.float32)
        frame_spp = np.convolve(frame_spp, kernel, mode="same")

    g_min = float(10.0 ** (floor_db / 20.0))
    gain = np.empty_like(signal_power)
    dd_alpha = 0.96
    prev_post_snr = np.ones(num_bins, dtype=np.float32)
    prev_gain = np.ones(num_bins, dtype=np.float32)

    for t in range(num_frames):
        post_snr = signal_power[t] / np.maximum(eff_noise[t], 1e-14)
        if t == 0:
            prior_snr = np.maximum(post_snr - 1.0, 0.0)
        else:
            prior_snr = dd_alpha * (prev_gain ** 2) * prev_post_snr + (1.0 - dd_alpha) * np.maximum(post_snr - 1.0, 0.0)

        if num_bins >= 3:
            prior_snr[1:-1] = 0.20 * prior_snr[:-2] + 0.60 * prior_snr[1:-1] + 0.20 * prior_snr[2:]

        # Parametric square-root Wiener / MMSE gain keeps speech formants rich and natural
        g_mmse = np.sqrt(prior_snr / (0.85 + prior_snr))

        # Combine bin-level and frame-level Speech Presence Probability (OM-LSA log-domain weighting)
        bin_spp = prior_snr / (0.6 + prior_snr)
        p_speech = np.clip(0.55 * bin_spp + 0.25 * mcra_spp[t] + 0.20 * frame_spp[t], 0.0, 1.0)

        g = (np.maximum(g_mmse, g_min) ** p_speech) * (g_min ** (1.0 - p_speech))
        gain[t] = g
        prev_post_snr = post_snr
        prev_gain = g

    # Suppress isolated 1-frame musical-noise islands during pauses
    if num_frames >= 3:
        med_time = np.median(
            np.stack([gain[:-2], gain[1:-1], gain[2:]], axis=0),
            axis=0,
        )
        pause_frames = frame_spp[1:-1] < 0.45
        if np.any(pause_frames):
            mid = gain[1:-1]
            spikes = (mid > 2.2 * med_time) & pause_frames[:, None]
            mid[spikes] = med_time[spikes]
            gain[1:-1] = mid

    gain = _smooth_2d(gain, time_kernel=3, freq_kernel=3)
    return _istft(signal_spectrum * gain, window, hop, length)
