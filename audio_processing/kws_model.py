"""Shared Keyword-Spotting (KWS) feature extractor and 1D DS-CNN inference model.

The exact Mel filterbank, high-band-aware '/f/' tail endpointing, breath-immune
articulatory ratios, hybrid Per-Band + Global CMVN normalization, DS-CNN layers,
and two-stage command + ON/OFF tail discriminator defined here are mirrored
bit-for-bit in `src/kws_engine.c` and exported to `src/kws_weights.h`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np

KWS_SAMPLE_RATE = 16000
KWS_FRAME_LEN = 400       # 25 ms window at 16 kHz
KWS_FRAME_HOP = 160       # 10 ms stride at 16 kHz
KWS_FFT_SIZE = 512        # 257 bins (31.25 Hz / bin)
KWS_NUM_BINS = KWS_FFT_SIZE // 2 + 1
KWS_NUM_MELS = 20
KWS_NUM_EXTRA = 4
KWS_FEAT_DIM = KWS_NUM_MELS + KWS_NUM_EXTRA  # 24 channels
KWS_TIME_STEPS = 40       # Speaking-rate-normalized temporal grid

# Valid spoken command duration window (0.50 s .. 2.95 s)
KWS_MIN_UTTERANCE_FRAMES = 50
KWS_MAX_UTTERANCE_FRAMES = 295

# 4-class output head
CLASS_UNKNOWN = 0
CLASS_PARTIAL = 1
CLASS_LIGHT_ON = 2
CLASS_LIGHT_OFF = 3
NUM_CLASSES = 4


def _hz_to_mel(hz: float) -> float:
    return 2595.0 * math.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: float) -> float:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def build_mel_filterbank(
    sample_rate: int = KWS_SAMPLE_RATE,
    fft_size: int = KWS_FFT_SIZE,
    num_mels: int = KWS_NUM_MELS,
    f_min: float = 100.0,
    f_max: float = 7200.0,
) -> np.ndarray:
    """Build [num_mels, num_bins] area-normalized triangular Mel filterbank weights."""
    num_bins = fft_size // 2 + 1
    mel_min = _hz_to_mel(f_min)
    mel_max = _hz_to_mel(f_max)
    mel_points = np.linspace(mel_min, mel_max, num_mels + 2)
    hz_points = np.array([_mel_to_hz(float(m)) for m in mel_points])
    bin_points = np.floor((fft_size + 1) * hz_points / sample_rate).astype(int)
    bin_points = np.clip(bin_points, 0, num_bins - 1)

    weights = np.zeros((num_mels, num_bins), dtype=np.float32)
    for m in range(1, num_mels + 1):
        left = int(bin_points[m - 1])
        center = max(left + 1, int(bin_points[m]))
        right = max(center + 1, int(bin_points[m + 1]))
        right = min(right, num_bins - 1)

        for k in range(left, center):
            weights[m - 1, k] = (k - left) / max(1, center - left)
        for k in range(center, right + 1):
            weights[m - 1, k] = max(0.0, (right - k) / max(1, right - center))

    row_sums = np.maximum(np.sum(weights, axis=1, keepdims=True), 1e-8)
    return (weights / row_sums).astype(np.float32)


MEL_FILTERBANK = build_mel_filterbank()
HANN_WINDOW = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(KWS_FRAME_LEN) / KWS_FRAME_LEN)).astype(np.float32)


def _compute_raw_frame_tracks(
    samples: np.ndarray,
    mel_fb: np.ndarray = MEL_FILTERBANK,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Compute per-frame (log_mel[N,20], extra[N,4], frame_db[N], hf_db[N]) identically to C."""
    x = np.asarray(samples, dtype=np.float32)
    if len(x) < KWS_FRAME_LEN + KWS_FRAME_HOP * 10:
        return None

    num_frames = 1 + (len(x) - KWS_FRAME_LEN) // KWS_FRAME_HOP
    if num_frames < 12:
        return None

    pre = np.empty_like(x)
    pre[0] = x[0] * 0.03
    pre[1:] = x[1:] - 0.97 * x[:-1]

    raw_strides = (x.strides[0] * KWS_FRAME_HOP, x.strides[0])
    raw_frames = np.lib.stride_tricks.as_strided(x, shape=(num_frames, KWS_FRAME_LEN), strides=raw_strides)
    frame_db = 20.0 * np.log10(np.sqrt(np.mean(raw_frames * raw_frames, axis=1) + 1e-12)).astype(np.float32)

    pre_strides = (pre.strides[0] * KWS_FRAME_HOP, pre.strides[0])
    pre_frames = np.lib.stride_tricks.as_strided(pre, shape=(num_frames, KWS_FRAME_LEN), strides=pre_strides)
    spec = np.fft.rfft(pre_frames * HANN_WINDOW[None, :], n=KWS_FFT_SIZE, axis=1)
    power = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)

    mel_energy = np.matmul(power, mel_fb.T)
    log_mel = np.log(np.maximum(mel_energy, 1e-11)).astype(np.float32)

    # Breath-immune articulatory bands (31.25 Hz / bin):
    #   68..221 (~2125..6875 Hz): captures BOTH quiet '/f/' labiodental friction AND '/s/' sibilance
    #   10..65  (~312..2000 Hz):  voiced F1/F2 formants while excluding <300 Hz close-mic lip wind puff!
    #   9..32   (~281..969 Hz):   low vowel + nasal '/n/' resonance band
    eps = 1e-11
    p_sibilant = np.log(np.maximum(np.mean(power[:, 68:221], axis=1), eps))
    p_voiced_broad = np.log(np.maximum(np.mean(power[:, 10:65], axis=1), eps))
    p_low_nasal = np.log(np.maximum(np.mean(power[:, 9:32], axis=1), eps))
    p_mid_high = np.log(np.maximum(np.mean(power[:, 32:219], axis=1), eps))
    p_f2_band = np.log(np.maximum(np.mean(power[:, 51:103], axis=1), eps))
    p_f1_band = np.log(np.maximum(np.mean(power[:, 10:30], axis=1), eps))
    p_total = np.log(np.maximum(np.mean(power[:, 6:221], axis=1), eps))

    # High-band fricative dB track (4.3429448 * ln(power) == 10 * log10(power))
    hf_db = (4.3429448 * p_sibilant).astype(np.float32)

    ch_sibilant = np.clip((p_sibilant - p_voiced_broad) / 6.0, -2.0, 2.0)
    ch_voicing = np.clip((p_low_nasal - p_mid_high) / 6.0, -2.0, 2.0)
    ch_tilt = np.clip((p_f2_band - p_f1_band) / 6.0, -2.0, 2.0)
    raw_extra = np.stack([ch_sibilant, ch_voicing, ch_tilt, p_total], axis=1).astype(np.float32)

    return log_mel, raw_extra, frame_db, hf_db


def find_utterance_frame_bounds(
    frame_db: np.ndarray,
    hf_db: np.ndarray,
    ref_noise_db: float | None = None,
) -> tuple[int, int] | None:
    """Locate (f0, f1_inclusive) preserving quiet trailing '/f/' fricatives in 'off'."""
    n = len(frame_db)
    if n < KWS_MIN_UTTERANCE_FRAMES:
        return None

    peak_db = float(np.max(frame_db))
    local_noise_db = float(np.percentile(frame_db, 15))
    noise_db = min(local_noise_db, ref_noise_db + 3.0) if ref_noise_db is not None else local_noise_db

    if (peak_db - noise_db) < 6.5 or peak_db < -58.0:
        return None

    # Allow down to -28.5 dB below loud 'light' vowel peak so soft syllables aren't clipped
    thresh_db = max(noise_db + 4.5, peak_db - 28.5)
    voiced_active = np.where(frame_db >= thresh_db)[0]
    if len(voiced_active) == 0:
        return None

    first_act = int(voiced_active[0])
    last_act = int(voiced_active[-1])

    # High-frequency fricative tail extension: catches unvoiced '/f/' at end of "off"
    # even when '/f/' is 25-34 dB quieter than the voiced vowels in full-band RMS!
    hf_noise_db = float(np.percentile(hf_db, 15))
    hf_peak_db = float(np.max(hf_db))
    hf_thresh_db = max(hf_noise_db + 4.5, hf_peak_db - 22.0)

    max_tail_scan = min(n, last_act + 38)  # Scan up to 380 ms past last loud vowel frame
    gap = 0
    for idx in range(last_act + 1, max_tail_scan):
        if frame_db[idx] >= thresh_db or hf_db[idx] >= hf_thresh_db:
            last_act = idx
            gap = 0
        else:
            gap += 1
            if gap > 4:  # Stop extending if >40 ms of genuine silence
                break

    f0 = max(0, first_act - 2)
    f1 = min(n - 1, last_act + 3)
    span = f1 - f0 + 1
    if span < KWS_MIN_UTTERANCE_FRAMES or span > KWS_MAX_UTTERANCE_FRAMES:
        return None
    return f0, f1


def trim_active_utterance(
    samples: np.ndarray,
    sample_rate: int = KWS_SAMPLE_RATE,
) -> np.ndarray | None:
    """Trim leading/trailing silence while keeping quiet '/f/' fricative tails intact."""
    tracks = _compute_raw_frame_tracks(samples)
    if tracks is None:
        return None
    _, _, frame_db, hf_db = tracks
    bounds = find_utterance_frame_bounds(frame_db, hf_db)
    if bounds is None:
        return None
    f0, f1 = bounds
    x = np.asarray(samples, dtype=np.float32)
    start_sample = f0 * KWS_FRAME_HOP
    end_sample = min(len(x), f1 * KWS_FRAME_HOP + KWS_FRAME_LEN)
    return x[start_sample:end_sample]


def _tracks_slice_to_40x24(log_mel_slice: np.ndarray, extra_slice: np.ndarray) -> np.ndarray:
    num_frames = len(log_mel_slice)
    mel = log_mel_slice.copy()
    extra = extra_slice.copy()

    # Dynamic range floor (11.5 nepers = 50 dB below utterance Mel peak)
    mel_peak = float(np.max(mel))
    mel = np.maximum(mel, mel_peak - 11.5)

    max_tot = float(np.max(extra[:, 3]))
    extra[:, 3] = np.clip((extra[:, 3] - max_tot) / 6.0, -2.0, 0.0)

    src_idx = np.linspace(0.0, num_frames - 1.0, KWS_TIME_STEPS, dtype=np.float32)
    idx0 = np.floor(src_idx).astype(int)
    idx1 = np.minimum(idx0 + 1, num_frames - 1)
    frac = (src_idx - idx0)[:, None]

    mel_40 = (1.0 - frac) * mel[idx0] + frac * mel[idx1]
    extra_40 = (1.0 - frac) * extra[idx0] + frac * extra[idx1]

    # Hybrid Per-Band (50%) + Global (50%) CMVN
    global_mean = float(np.mean(mel_40))
    band_mean = np.mean(mel_40, axis=0, keepdims=True)
    mel_centered = mel_40 - (0.5 * global_mean + 0.5 * band_mean)
    mel_std = max(float(np.std(mel_centered)), 0.5)
    mel_40 = np.clip(mel_centered / mel_std, -3.5, 3.5)

    return np.concatenate([mel_40, extra_40], axis=1).astype(np.float32)


def extract_kws_features(
    utterance_samples: np.ndarray,
    mel_fb: np.ndarray = MEL_FILTERBANK,
) -> np.ndarray | None:
    """Convert a trimmed 16 kHz utterance into a [40, 24] normalized feature matrix."""
    tracks = _compute_raw_frame_tracks(utterance_samples, mel_fb=mel_fb)
    if tracks is None:
        return None
    log_mel, raw_extra, _, _ = tracks
    return _tracks_slice_to_40x24(log_mel, raw_extra)


def phonetic_guardrail_scores(feat_40x24: np.ndarray) -> tuple[bool, float]:
    """Verify 'ESP light' prefix anchors and compute calibrated 'on' (+) vs 'off' (-) tail score.

    Channels:
      20 = ch_sibilant (2.1-6.9 kHz friction vs 312-2000 Hz voiced formants; immune to <300 Hz wind puff)
      21 = ch_voicing  (280-970 Hz vowel/nasal dominance vs 1-6.8 kHz)
      23 = ch_env      (relative log-energy envelope in [-2, 0])
    """
    sib = feat_40x24[:, 20]
    voicing = feat_40x24[:, 21]
    env = feat_40x24[:, 23]

    # 1. Prefix check: "E-S-P" (frames 1..27) has sibilant '/s/' above voiced "light" core (frames 12..35)
    prefix_sibilant_peak = float(np.max(sib[1:28]))
    voiced_core_level = float(np.max(voicing[12:36]))
    active_syllable_frames = int(np.sum(env > -1.55))

    prefix_valid = (
        active_syllable_frames >= 13
        and (prefix_sibilant_peak - float(np.min(sib[12:36]))) >= 0.12
        and voiced_core_level >= -0.50
    )

    # 2. Tail contrast ("on" vs "off"):
    #    In "off", after the back vowel '/O/' (frames 25..34), '/f/' produces a clear
    #    upward friction jump in `sib[31..40]` while `voicing[33..40]` drops!
    #    In "on", `voicing[32..39]` stays elevated through the nasal '/n/' coda and `sib` stays negative.
    tail_coda_sib = float(np.max(sib[31:40]))
    tail_vowel_sib = float(np.min(sib[25:35]))
    f_jump = max(0.0, tail_coda_sib - tail_vowel_sib)

    # Weight voicing on active tail frames (ignore last 1-2 frames of fadeout padding)
    tail_coda_voicing = float(np.mean(voicing[32:39]))

    # Positive => "on" (voiced nasal coda); Negative => "off" ('/f/' friction jump & coda)
    on_vs_off_tail = (tail_coda_voicing * 1.15) - (tail_coda_sib * 1.35) - (f_jump * 1.05)
    return prefix_valid, float(on_vs_off_tail)


@dataclass
class KwsWeights:
    conv1_w: np.ndarray  # [32, 5, 24]
    conv1_b: np.ndarray  # [32]
    dw2_w: np.ndarray    # [32, 5]
    dw2_b: np.ndarray    # [32]
    pw2_w: np.ndarray    # [32, 32]
    pw2_b: np.ndarray    # [32]
    dw3_w: np.ndarray    # [32, 3]
    dw3_b: np.ndarray    # [32]
    pw3_w: np.ndarray    # [24, 32]
    pw3_b: np.ndarray    # [24]
    fc1_w: np.ndarray    # [32, 120]
    fc1_b: np.ndarray    # [32]
    fc2_w: np.ndarray    # [4, 32]
    fc2_b: np.ndarray    # [4]


def _conv1d_same_forward(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    n, t, _ = x.shape
    cout, k, _ = w.shape
    pad = k // 2
    xp = np.pad(x, ((0, 0), (pad, pad), (0, 0)), mode="constant")
    out = np.broadcast_to(b[None, None, :], (n, t, cout)).copy()
    for ki in range(k):
        out += np.matmul(xp[:, ki:ki + t, :], w[:, ki, :].T)
    return out


def _dwconv1d_same_forward(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    n, t, c = x.shape
    _, k = w.shape
    pad = k // 2
    xp = np.pad(x, ((0, 0), (pad, pad), (0, 0)), mode="constant")
    out = np.broadcast_to(b[None, None, :], (n, t, c)).copy()
    for ki in range(k):
        out += xp[:, ki:ki + t, :] * w[None, None, :, ki]
    return out


def dscnn_forward_probs(features_batch: np.ndarray, weights: KwsWeights) -> np.ndarray:
    x = np.asarray(features_batch, dtype=np.float32)
    single = x.ndim == 2
    if single:
        x = x[None, :, :]

    h1 = np.maximum(0.0, _conv1d_same_forward(x, weights.conv1_w, weights.conv1_b))
    p1 = np.maximum(h1[:, 0::2, :], h1[:, 1::2, :])

    d2 = np.maximum(0.0, _dwconv1d_same_forward(p1, weights.dw2_w, weights.dw2_b))
    h2 = np.maximum(0.0, np.matmul(d2, weights.pw2_w.T) + weights.pw2_b[None, None, :])
    p2 = np.maximum(h2[:, 0::2, :], h2[:, 1::2, :])

    d3 = np.maximum(0.0, _dwconv1d_same_forward(p2, weights.dw3_w, weights.dw3_b))
    h3 = np.maximum(0.0, np.matmul(d3, weights.pw3_w.T) + weights.pw3_b[None, None, :])

    zones = 0.5 * (h3[:, 0::2, :] + h3[:, 1::2, :])
    flat = zones.reshape(zones.shape[0], -1)

    fc1 = np.maximum(0.0, np.matmul(flat, weights.fc1_w.T) + weights.fc1_b[None, :])
    logits = np.matmul(fc1, weights.fc2_w.T) + weights.fc2_b[None, :]
    logits -= np.max(logits, axis=1, keepdims=True)
    exp_l = np.exp(logits)
    probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)
    return probs[0] if single else probs


def decide_command_from_probs_and_features(
    probs: np.ndarray,
    feat_40x24: np.ndarray,
    confidence_threshold: float = 0.56,
) -> str:
    """Two-stage command decision + physical '/f/' vs '/n/' tail tie-breaking."""
    prefix_ok, tail_on_vs_off = phonetic_guardrail_scores(feat_40x24)
    if not prefix_ok:
        return "NONE"

    p_non_cmd = float(probs[CLASS_UNKNOWN] + probs[CLASS_PARTIAL])
    p_on = float(probs[CLASS_LIGHT_ON])
    p_off = float(probs[CLASS_LIGHT_OFF])
    p_cmd_total = p_on + p_off

    # Stage 1: Must clearly be "ESP light {on|off}" rather than random or partial speech!
    if p_cmd_total < confidence_threshold or p_cmd_total <= (p_non_cmd + 0.16):
        return "NONE"

    # Stage 2: Resolve ON vs OFF combining DS-CNN probabilities and tail '/f/' vs '/n/' score.
    # If a clear '/f/' high-frequency friction tail is present (tail_on_vs_off < -0.25),
    # prevent soft-spoken "ESP light off" from ever mis-triggering LIGHT_ON!
    tail_bias = float(np.clip(tail_on_vs_off * 0.22, -0.24, 0.20))
    score_on = p_on + tail_bias
    score_off = p_off - tail_bias

    if score_off > score_on + 0.06 and score_off >= 0.42:
        return "LIGHT_OFF"
    if score_on > score_off + 0.06 and score_on >= 0.42:
        return "LIGHT_ON"
    return "NONE"


def classify_utterance_samples(
    samples: list[float] | np.ndarray,
    weights: KwsWeights,
    confidence_threshold: float = 0.56,
) -> tuple[str, np.ndarray]:
    """End-to-end utterance classification matching ESP32-S3 C firmware decision logic."""
    arr = np.asarray(samples, dtype=np.float32)
    tracks = _compute_raw_frame_tracks(arr)
    if tracks is None:
        return "NONE", np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    log_mel, raw_extra, frame_db, hf_db = tracks
    bounds = find_utterance_frame_bounds(frame_db, hf_db)
    if bounds is None:
        return "NONE", np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    f0, f1 = bounds
    feat = _tracks_slice_to_40x24(log_mel[f0:f1 + 1], raw_extra[f0:f1 + 1])
    probs = dscnn_forward_probs(feat, weights)
    cmd = decide_command_from_probs_and_features(probs, feat, confidence_threshold=confidence_threshold)
    return cmd, probs


def _format_c_float_array(name: str, array: np.ndarray) -> str:
    flat = np.asarray(array, dtype=np.float32).ravel()
    lines = [f"static const float {name}[{len(flat)}] = {{"]
    chunk = 8
    for i in range(0, len(flat), chunk):
        vals = ", ".join(f"{float(v):.7e}f" for v in flat[i:i + chunk])
        lines.append(f"    {vals},")
    lines.append("};\n")
    return "\n".join(lines)


def export_c_weights_header(weights: KwsWeights, output_path: Path) -> None:
    """Export Mel filterbank sparse representation and trained DS-CNN weights to C header."""
    mel_fb = MEL_FILTERBANK
    mel_starts = []
    mel_counts = []
    mel_flat_weights: list[float] = []
    mel_offsets = []

    for m in range(KWS_NUM_MELS):
        nz = np.where(mel_fb[m] > 1e-7)[0]
        start = int(nz[0])
        end = int(nz[-1])
        mel_offsets.append(len(mel_flat_weights))
        mel_starts.append(start)
        mel_counts.append(end - start + 1)
        mel_flat_weights.extend(float(v) for v in mel_fb[m, start:end + 1])

    parts = [
        "#pragma once",
        "",
        "/* Auto-generated by audio_processing/train_kws.py - DO NOT EDIT BY HAND. */",
        "#include <stdint.h>",
        "",
        f"#define KWS_NUM_MELS        {KWS_NUM_MELS}U",
        f"#define KWS_NUM_EXTRA       {KWS_NUM_EXTRA}U",
        f"#define KWS_FEAT_DIM        {KWS_FEAT_DIM}U",
        f"#define KWS_TIME_STEPS      {KWS_TIME_STEPS}U",
        f"#define KWS_NUM_CLASSES     {NUM_CLASSES}U",
        "",
        f"static const uint16_t kws_mel_bin_start[{KWS_NUM_MELS}] = {{ {', '.join(str(x) for x in mel_starts)} }};",
        f"static const uint16_t kws_mel_bin_count[{KWS_NUM_MELS}] = {{ {', '.join(str(x) for x in mel_counts)} }};",
        f"static const uint16_t kws_mel_weight_offset[{KWS_NUM_MELS}] = {{ {', '.join(str(x) for x in mel_offsets)} }};",
        "",
        _format_c_float_array("kws_mel_weights", np.array(mel_flat_weights, dtype=np.float32)),
        _format_c_float_array("kws_hann_window", HANN_WINDOW),
        _format_c_float_array("kws_conv1_w", weights.conv1_w),
        _format_c_float_array("kws_conv1_b", weights.conv1_b),
        _format_c_float_array("kws_dw2_w", weights.dw2_w),
        _format_c_float_array("kws_dw2_b", weights.dw2_b),
        _format_c_float_array("kws_pw2_w", weights.pw2_w),
        _format_c_float_array("kws_pw2_b", weights.pw2_b),
        _format_c_float_array("kws_dw3_w", weights.dw3_w),
        _format_c_float_array("kws_dw3_b", weights.dw3_b),
        _format_c_float_array("kws_pw3_w", weights.pw3_w),
        _format_c_float_array("kws_pw3_b", weights.pw3_b),
        _format_c_float_array("kws_fc1_w", weights.fc1_w),
        _format_c_float_array("kws_fc1_b", weights.fc1_b),
        _format_c_float_array("kws_fc2_w", weights.fc2_w),
        _format_c_float_array("kws_fc2_b", weights.fc2_b),
    ]
    output_path.write_text("\n".join(parts), encoding="utf-8")
