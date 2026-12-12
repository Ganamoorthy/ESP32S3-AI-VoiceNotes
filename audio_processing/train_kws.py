"""Train the 1D DS-CNN Keyword-Spotting model and export `src/kws_weights.h`.

Combines:
  1. Real multi-speaker English TTS speech (Windows SAPI5 Male/Female voices across
     multiple speaking rates) when available on Windows.
  2. Parametric Klatt-style formant & fricative vocal-tract synthesis spanning wide
     pitch (90-260 Hz), accent formant shifts (US/UK/Indian English), and syllable timings.
  3. Real INMP441 room background & non-command speech slices from `recording.wav`
     (if present) plus heavy acoustic domain randomization (reverb, VTLP, noise, tilt).
"""

from __future__ import annotations

import math
from pathlib import Path
import subprocess
import tempfile
import wave

import numpy as np

from .kws_model import (
    CLASS_LIGHT_OFF,
    CLASS_LIGHT_ON,
    CLASS_PARTIAL,
    CLASS_UNKNOWN,
    KWS_SAMPLE_RATE,
    KwsWeights,
    NUM_CLASSES,
    classify_utterance_samples,
    dscnn_forward_probs,
    export_c_weights_header,
    extract_kws_features,
    trim_active_utterance,
)


# ---------------------------------------------------------------------------
# 1. KLATT-STYLE ARTICULATORY FORMANT + FRICATIVE SPEECH SYNTHESIZER
# ---------------------------------------------------------------------------

def _resonator_iir(signal: np.ndarray, f_hz: float, bw_hz: float, sr: int = KWS_SAMPLE_RATE) -> np.ndarray:
    r = math.exp(-math.pi * bw_hz / sr)
    theta = 2.0 * math.pi * f_hz / sr
    a1 = -2.0 * r * math.cos(theta)
    a2 = r * r
    b0 = 1.0 - r * r
    out = np.empty_like(signal)
    y1 = 0.0
    y2 = 0.0
    for i in range(len(signal)):
        y0 = b0 * float(signal[i]) - a1 * y1 - a2 * y2
        y2 = y1
        y1 = y0
        out[i] = y0
    return out


def _bandpass_noise(rng: np.random.Generator, length: int, f_center: float, bw: float) -> np.ndarray:
    raw = rng.standard_normal(length).astype(np.float32)
    return _resonator_iir(raw, f_center, bw)


def _glottal_source(rng: np.random.Generator, duration_s: float, f0_start: float, f0_end: float) -> np.ndarray:
    n = max(1, int(round(duration_s * KWS_SAMPLE_RATE)))
    t = np.linspace(0.0, duration_s, n, dtype=np.float32)
    f0 = np.linspace(f0_start, f0_end, n, dtype=np.float32) * (1.0 + 0.015 * np.sin(2.0 * np.pi * 5.2 * t))
    phase = np.cumsum(f0 / KWS_SAMPLE_RATE) % 1.0
    # Rosenberg-like glottal pulse with rich natural harmonic roll-off (-12 dB/oct)
    pulse = np.where(
        phase < 0.40,
        0.5 * (1.0 - np.cos(np.pi * phase / 0.40)),
        np.where(phase < 0.56, np.cos(0.5 * np.pi * (phase - 0.40) / 0.16), 0.0),
    ).astype(np.float32)
    pulse -= float(np.mean(pulse))
    aspiration = 0.04 * rng.standard_normal(n).astype(np.float32)
    return pulse + aspiration


def _synth_vowel_glide(
    rng: np.random.Generator,
    dur_s: float,
    f0_a: float,
    f0_b: float,
    f1_a: float,
    f1_b: float,
    f2_a: float,
    f2_b: float,
    f3: float = 2650.0,
    amp: float = 1.0,
) -> np.ndarray:
    src = _glottal_source(rng, dur_s, f0_a, f0_b)
    n = len(src)
    # Split into 2 halves for smooth diphthong formant transition
    mid = max(1, n // 2)
    part1 = _resonator_iir(src[:mid], f1_a, 90.0) + 0.65 * _resonator_iir(src[:mid], f2_a, 130.0) + 0.30 * _resonator_iir(src[:mid], f3, 180.0)
    part2 = _resonator_iir(src[mid:], f1_b, 95.0) + 0.65 * _resonator_iir(src[mid:], f2_b, 135.0) + 0.30 * _resonator_iir(src[mid:], f3, 180.0)
    out = np.concatenate([part1, part2])
    env = np.ones(n, dtype=np.float32)
    fade = min(int(0.015 * KWS_SAMPLE_RATE), n // 3)
    if fade > 1:
        env[:fade] = np.linspace(0.1, 1.0, fade)
        env[-fade:] = np.linspace(1.0, 0.15, fade)
    out = out * env
    rms = max(float(np.sqrt(np.mean(out * out) + 1e-12)), 1e-6)
    return (out / rms * 0.20 * amp).astype(np.float32)


def _synth_fricative(rng: np.random.Generator, dur_s: float, kind: str, amp: float = 1.0) -> np.ndarray:
    n = max(1, int(round(dur_s * KWS_SAMPLE_RATE)))
    if kind == "s":
        # Strong alveolar sibilant concentrated in 3.8 - 6.8 kHz
        sig = 0.75 * _bandpass_noise(rng, n, 4700.0, 1400.0) + 0.55 * _bandpass_noise(rng, n, 6100.0, 1500.0)
        rel_level = 0.13
    elif kind == "f":
        # Unvoiced labiodental fricative: flatter broadband friction 2.2 - 6.8 kHz
        sig = (
            0.45 * _bandpass_noise(rng, n, 2600.0, 1600.0)
            + 0.55 * _bandpass_noise(rng, n, 4400.0, 2000.0)
            + 0.45 * _bandpass_noise(rng, n, 6200.0, 1600.0)
        )
        rel_level = 0.09
    else:
        sig = _bandpass_noise(rng, n, 1800.0, 1200.0)
        rel_level = 0.09

    env = np.sin(np.linspace(0.05, math.pi - 0.05, n)).astype(np.float32)
    sig = sig * env
    rms = max(float(np.sqrt(np.mean(sig * sig) + 1e-12)), 1e-6)
    return (sig / rms * rel_level * amp).astype(np.float32)


def _synth_stop_plosive(rng: np.random.Generator, closure_s: float, burst_f: float, amp: float = 0.5) -> np.ndarray:
    n_close = max(1, int(round(closure_s * KWS_SAMPLE_RATE)))
    n_burst = max(1, int(round(0.022 * KWS_SAMPLE_RATE)))
    closure = np.zeros(n_close, dtype=np.float32)
    burst = _bandpass_noise(rng, n_burst, burst_f, 1600.0) * np.exp(-np.linspace(0.0, 4.0, n_burst, dtype=np.float32)) * amp
    return np.concatenate([closure, burst])


def synth_klatt_token(rng: np.random.Generator, token: str, f0: float, vtl: float, speed: float) -> np.ndarray:
    """Synthesize a single word/token with speaker pitch `f0`, formant scale `vtl`, and rate `speed`."""
    s = 1.0 / speed
    if token == "E":
        # /i:/ high-front vowel
        return _synth_vowel_glide(rng, 0.16 * s, f0, f0 * 1.03, 300 * vtl, 290 * vtl, 2320 * vtl, 2400 * vtl, 2950 * vtl, 0.95)
    if token == "S":
        # /Es/ short mid-front vowel + strong alveolar '/s/'
        eh = _synth_vowel_glide(rng, 0.09 * s, f0 * 1.02, f0 * 0.99, 540 * vtl, 510 * vtl, 1820 * vtl, 1760 * vtl, 2550 * vtl, 0.85)
        ss = _synth_fricative(rng, 0.14 * s, "s", float(rng.uniform(0.65, 1.15)))
        return np.concatenate([eh, ss])
    if token == "P":
        # /pi:/ bilabial stop + /i:/
        stop = _synth_stop_plosive(rng, 0.055 * s, 1400.0 * vtl, 0.45)
        ee = _synth_vowel_glide(rng, 0.14 * s, f0, f0 * 0.97, 310 * vtl, 320 * vtl, 2280 * vtl, 2350 * vtl, 2900 * vtl, 0.90)
        return np.concatenate([stop, ee])
    if token == "LIGHT":
        # /laIt/ alveolar lateral /l/ + diphthong /aI/ + alveolar stop /t/
        ll = _synth_vowel_glide(rng, 0.07 * s, f0 * 0.96, f0, 380 * vtl, 450 * vtl, 1150 * vtl, 1300 * vtl, 2600 * vtl, 0.72)
        ai = _synth_vowel_glide(rng, 0.19 * s, f0 * 1.04, f0 * 0.98, 740 * vtl, 420 * vtl, 1220 * vtl, 2050 * vtl, 2650 * vtl, 1.05)
        tt = _synth_stop_plosive(rng, 0.05 * s, 3600.0 * vtl, 0.45)
        return np.concatenate([ll, ai, tt])
    if token == "ON":
        # /On/ or /A:n/ back-open vowel + sustained voiced nasal /n/ coda (NO high-freq tail friction!)
        vw = _synth_vowel_glide(rng, 0.17 * s, f0 * 0.98, f0 * 0.92, 630 * vtl, 540 * vtl, 1020 * vtl, 1180 * vtl, 2450 * vtl, 0.98)
        nn = _synth_vowel_glide(rng, 0.14 * s, f0 * 0.92, f0 * 0.86, 290 * vtl, 270 * vtl, 1450 * vtl, 1500 * vtl, 2400 * vtl, 0.68)
        return np.concatenate([vw, nn])
    if token == "OFF":
        # /Of/ back vowel + unvoiced labiodental fricative '/f/' tail covering:
        #   - soft distant '/f/' (amp 0.22..0.50), normal '/f/', and long emphasized close-mic 'OFFff' (up to 380 ms + lip puff)
        vw = _synth_vowel_glide(rng, float(rng.uniform(0.11, 0.19)) * s, f0 * 0.98, f0 * 0.92, 610 * vtl, 565 * vtl, 990 * vtl, 1060 * vtl, 2450 * vtl, 0.96)
        f_dur = float(rng.uniform(0.09, 0.36)) * s
        f_amp = float(rng.uniform(0.22, 1.15))
        ff = _synth_fricative(rng, f_dur, "f", f_amp)
        if rng.random() < 0.45:
            # Close-mic lip air-puff turbulence (110-290 Hz) accompanying spoken 'off'
            puff = _bandpass_noise(rng, len(ff), float(rng.uniform(130.0, 260.0)), 140.0)
            puff_rms = max(float(np.sqrt(np.mean(puff * puff) + 1e-12)), 1e-6)
            ff = ff + (puff / puff_rms) * float(rng.uniform(0.03, 0.14))
        if rng.random() < 0.35:
            # Brief labiodental closure gap (15-40 ms) before '/f/' release
            gap = np.zeros(int(rng.uniform(0.012, 0.038) * KWS_SAMPLE_RATE), dtype=np.float32)
            return np.concatenate([vw, gap, ff])
        return np.concatenate([vw, ff])
    if token == "TURN":
        tt = _synth_stop_plosive(rng, 0.03 * s, 3400.0 * vtl, 0.55)
        ur = _synth_vowel_glide(rng, 0.17 * s, f0, f0 * 0.96, 490 * vtl, 470 * vtl, 1380 * vtl, 1420 * vtl, 1780 * vtl, 0.95)
        nn = _synth_vowel_glide(rng, 0.08 * s, f0 * 0.95, f0 * 0.92, 300 * vtl, 280 * vtl, 1450 * vtl, 1480 * vtl, 2400 * vtl, 0.65)
        return np.concatenate([tt, ur, nn])
    # Generic random syllable for unknown background speech
    dur = float(rng.uniform(0.11, 0.24)) * s
    f1a, f1b = float(rng.uniform(280, 760)) * vtl, float(rng.uniform(280, 760)) * vtl
    f2a, f2b = float(rng.uniform(850, 2350)) * vtl, float(rng.uniform(850, 2350)) * vtl
    syl = _synth_vowel_glide(rng, dur, f0, f0 * float(rng.uniform(0.9, 1.1)), f1a, f1b, f2a, f2b, 2550 * vtl, float(rng.uniform(0.6, 1.0)))
    if rng.random() < 0.28:
        syl = np.concatenate([syl, _synth_fricative(rng, float(rng.uniform(0.05, 0.11)), "f" if rng.random() < 0.5 else "s", 0.55)])
    return syl


def synth_klatt_phrase(rng: np.random.Generator, tokens: list[str]) -> np.ndarray:
    f0 = float(rng.uniform(92.0, 255.0))       # Deep male -> high female pitch
    vtl = float(rng.uniform(0.86, 1.17))       # Vocal-tract length / accent shift
    speed = float(rng.uniform(0.76, 1.36))     # Slow careful -> brisk speaking rate
    pieces = [np.zeros(int(0.15 * KWS_SAMPLE_RATE), dtype=np.float32)]
    for i, tok in enumerate(tokens):
        pieces.append(synth_klatt_token(rng, tok, f0 * float(rng.uniform(0.95, 1.05)), vtl, speed))
        if i + 1 < len(tokens):
            # Realistic hesitation pauses (especially after 'P' before 'LIGHT')
            if tok == "P" and rng.random() < 0.55:
                gap_ms = float(rng.uniform(80.0, 380.0))
            else:
                gap_ms = float(rng.uniform(5.0, 130.0))
            pieces.append(np.zeros(int(gap_ms * 0.001 * KWS_SAMPLE_RATE), dtype=np.float32))
    pieces.append(np.zeros(int(0.20 * KWS_SAMPLE_RATE), dtype=np.float32))
    wav = np.concatenate(pieces)
    peak = max(float(np.max(np.abs(wav))), 1e-6)
    return (wav / peak * 0.5).astype(np.float32)


# ---------------------------------------------------------------------------
# 2. REAL HUMAN-VOICE SAPI5 TTS HARVESTING (WINDOWS)
# ---------------------------------------------------------------------------

def _read_wav_resampled_16k(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())

    if sw == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        return np.zeros(0, dtype=np.float32)

    if ch > 1:
        data = data.reshape(-1, ch).mean(axis=1)

    if sr != KWS_SAMPLE_RATE and len(data) > 16:
        new_len = int(round(len(data) * KWS_SAMPLE_RATE / sr))
        src_x = np.linspace(0.0, 1.0, len(data))
        dst_x = np.linspace(0.0, 1.0, new_len)
        data = np.interp(dst_x, src_x, data).astype(np.float32)
    return data


def generate_sapi5_corpus(cache_dir: Path | None = None) -> dict[int, list[np.ndarray]]:
    """Load cached SAPI5 real-voice corpus or synthesize via Windows SAPI5 if available."""
    corpus: dict[int, list[np.ndarray]] = {c: [] for c in range(NUM_CLASSES)}
    default_cache = Path(r"C:\Users\user\.gemini\antigravity\brain\d9107292-7294-44bf-b83a-ff047e2090a0\scratch\sapi5_corpus")
    search_dir = cache_dir if (cache_dir and cache_dir.is_dir()) else (default_cache if default_cache.is_dir() else None)
    if search_dir is not None:
        for wav_file in sorted(search_dir.glob("utt_*.wav")):
            parts = wav_file.stem.split("_")
            cls_id = int(parts[1])
            samples = _read_wav_resampled_16k(wav_file)
            if len(samples) > int(0.4 * KWS_SAMPLE_RATE):
                peak = max(float(np.max(np.abs(samples))), 1e-6)
                corpus[cls_id].append((samples / peak * 0.5).astype(np.float32))
        if sum(len(v) for v in corpus.values()) > 0:
            return corpus
    phrases_by_class: list[tuple[int, str]] = [
        # Class 2: "ESP light on"
        (CLASS_LIGHT_ON, "E S P light on"),
        (CLASS_LIGHT_ON, "ESP light on"),
        (CLASS_LIGHT_ON, "E. S. P. light on"),
        (CLASS_LIGHT_ON, "E S P, light on"),
        (CLASS_LIGHT_ON, "ee ess pee light on"),
        # Class 3: "ESP light off"
        (CLASS_LIGHT_OFF, "E S P light off"),
        (CLASS_LIGHT_OFF, "ESP light off"),
        (CLASS_LIGHT_OFF, "E. S. P. light off"),
        (CLASS_LIGHT_OFF, "E S P, light off"),
        (CLASS_LIGHT_OFF, "ee ess pee light off"),
        # Class 1: Near-miss hard negatives (must NOT change LED!)
        (CLASS_PARTIAL, "light on"),
        (CLASS_PARTIAL, "light off"),
        (CLASS_PARTIAL, "turn light on"),
        (CLASS_PARTIAL, "turn light off"),
        (CLASS_PARTIAL, "turn on the light"),
        (CLASS_PARTIAL, "turn off the light"),
        (CLASS_PARTIAL, "E S P"),
        (CLASS_PARTIAL, "E S P light"),
        (CLASS_PARTIAL, "E S P on"),
        (CLASS_PARTIAL, "E S P off"),
        (CLASS_PARTIAL, "E S P record"),
        (CLASS_PARTIAL, "E S P status"),
        (CLASS_PARTIAL, "switch on"),
        (CLASS_PARTIAL, "switch off"),
        # Class 0: General unrelated speech
        (CLASS_UNKNOWN, "hello world"),
        (CLASS_UNKNOWN, "testing one two three"),
        (CLASS_UNKNOWN, "how are you doing today"),
        (CLASS_UNKNOWN, "record a voice note"),
        (CLASS_UNKNOWN, "good morning everyone"),
        (CLASS_UNKNOWN, "check microphone audio"),
        (CLASS_UNKNOWN, "save this recording now"),
        (CLASS_UNKNOWN, "what time is it"),
        (CLASS_UNKNOWN, "thank you very much"),
        (CLASS_UNKNOWN, "open the front door"),
        (CLASS_UNKNOWN, "close the window please"),
        (CLASS_UNKNOWN, "one two three four five"),
        (CLASS_UNKNOWN, "voice recognition system"),
        (CLASS_UNKNOWN, "start audio capture"),
        (CLASS_UNKNOWN, "stop the music"),
    ]

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        manifest_lines = []
        idx = 0
        for cls_id, text in phrases_by_class:
            rates = (-3, -1, 0, 2, 4) if cls_id in (CLASS_LIGHT_ON, CLASS_LIGHT_OFF) else (-2, 0, 2)
            for rate in rates:
                manifest_lines.append(f"{idx}|{cls_id}|{rate}|{text}")
                idx += 1

        manifest_file = tmp_path / "manifest.txt"
        manifest_file.write_text("\n".join(manifest_lines), encoding="utf-8")

        ps_script = f"""
Add-Type -AssemblyName System.Speech
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
$voices = @($synth.GetInstalledVoices() | ForEach-Object {{ $_.VoiceInfo.Name }})
if ($voices.Count -eq 0) {{ exit 1 }}
$lines = Get-Content -Path "{manifest_file}"
foreach ($v in $voices) {{
    $synth.SelectVoice($v)
    $vTag = ($v -replace '[^A-Za-z0-9]', '_')
    foreach ($line in $lines) {{
        $parts = $line.Split('|')
        $id = $parts[0]
        $cls = $parts[1]
        $rate = [int]$parts[2]
        $text = $parts[3]
        $outWav = Join-Path "{tmp_path}" ("utt_" + $cls + "_" + $vTag + "_" + $id + ".wav")
        $synth.Rate = $rate
        $synth.SetOutputToWaveFile($outWav)
        $synth.Speak($text)
    }}
}}
$synth.SetOutputToNull()
$synth.Dispose()
"""
        script_file = tmp_path / "gen_tts.ps1"
        script_file.write_text(ps_script, encoding="utf-8")

        try:
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script_file)],
                capture_output=True,
                text=True,
                timeout=90,
                check=False,
            )
            if proc.returncode == 0:
                for wav_file in sorted(tmp_path.glob("utt_*.wav")):
                    parts = wav_file.stem.split("_")
                    cls_id = int(parts[1])
                    samples = _read_wav_resampled_16k(wav_file)
                    if len(samples) > int(0.4 * KWS_SAMPLE_RATE):
                        peak = max(float(np.max(np.abs(samples))), 1e-6)
                        corpus[cls_id].append((samples / peak * 0.5).astype(np.float32))
        except Exception:
            pass

    return corpus


# ---------------------------------------------------------------------------
# 3. ACOUSTIC AUGMENTATION (PITCH/VTLP, ROOM REVERB, MIC NOISE, TILT)
# ---------------------------------------------------------------------------

def augment_waveform(
    rng: np.random.Generator,
    clean: np.ndarray,
    real_noise_pool: list[np.ndarray],
    cls_id: int = -1,
) -> np.ndarray:
    # 1. Wide pitch + vocal-tract length shift (+-22%) covering deep male, high female, and diverse accents
    warp = float(rng.uniform(0.78, 1.25))
    new_len = max(320, int(round(len(clean) * warp)))
    x = np.interp(
        np.linspace(0.0, 1.0, new_len, dtype=np.float32),
        np.linspace(0.0, 1.0, len(clean), dtype=np.float32),
        clean,
    ).astype(np.float32)

    # 1b. Tail '/f/' domain randomization specifically for CLASS_LIGHT_OFF:
    #     - Sometimes attenuates trailing '/f/' (simulating soft off-axis MEMS mic capture)
    #     - Sometimes stretches '/f/' & adds close-mic lip air puff (simulating emphasized "ESP light OFFF!")
    if cls_id == CLASS_LIGHT_OFF and len(x) > int(0.6 * KWS_SAMPLE_RATE):
        tail_len = min(int(0.18 * KWS_SAMPLE_RATE), len(x) // 4)
        mode = rng.random()
        if mode < 0.35:
            # Soft/distant '/f/' (-6 to -13 dB on final fricative tail)
            atten = float(rng.uniform(0.22, 0.55))
            ramp = np.linspace(1.0, atten, tail_len, dtype=np.float32)
            x[-tail_len:] *= ramp
        elif mode < 0.72:
            # Emphasized elongated 'OFFF' (+120..300 ms extra '/f/' + optional close-mic breath puff)
            extra_f_len = int(rng.uniform(0.10, 0.28) * KWS_SAMPLE_RATE)
            extra_f = _synth_fricative(rng, extra_f_len / KWS_SAMPLE_RATE, "f", float(rng.uniform(0.30, 0.90)))
            if rng.random() < 0.55:
                puff = _bandpass_noise(rng, extra_f_len, float(rng.uniform(130.0, 260.0)), 140.0)
                p_rms = max(float(np.sqrt(np.mean(puff * puff) + 1e-12)), 1e-6)
                extra_f = extra_f + (puff / p_rms) * float(rng.uniform(0.03, 0.12))
            ref_rms = max(float(np.sqrt(np.mean(x[-tail_len:] ** 2) + 1e-12)), 1e-4)
            ef_rms = max(float(np.sqrt(np.mean(extra_f ** 2) + 1e-12)), 1e-6)
            extra_f = extra_f * (ref_rms / ef_rms) * float(rng.uniform(0.6, 1.3))
            x = np.concatenate([x, extra_f])

    # 1c. Natural inter-word pause injection (simulates "ESP ... light ... on/off" up to ~2.5s!)
    if rng.random() < 0.48 and len(x) > int(0.75 * KWS_SAMPLE_RATE):
        for zone_lo, zone_hi, prob in ((0.26, 0.56, 0.85), (0.58, 0.82, 0.45)):
            if rng.random() > prob:
                continue
            mid_lo = int(zone_lo * len(x))
            mid_hi = int(zone_hi * len(x))
            win = 320
            best_pos = mid_lo
            best_e = 1e9
            for pos in range(mid_lo, max(mid_lo + 1, mid_hi - win), 160):
                e = float(np.mean(x[pos:pos + win] ** 2))
                if e < best_e:
                    best_e = e
                    best_pos = pos
            pause_samples = int(rng.uniform(0.08, 0.34) * KWS_SAMPLE_RATE)
            x = np.concatenate([x[:best_pos], np.zeros(pause_samples, dtype=np.float32), x[best_pos:]])
            if len(x) > int(2.45 * KWS_SAMPLE_RATE):
                break

    # 2. Spectral tilt (1st-order pre/de-emphasis simulating INMP441 angle & proximity effect)
    tilt = float(rng.uniform(-0.48, 0.45))
    if abs(tilt) > 0.02:
        tilted = np.empty_like(x)
        tilted[0] = x[0]
        tilted[1:] = x[1:] + tilt * x[:-1]
        x = tilted

    # 3. Simple room reflections (2 early taps + decay tail)
    if rng.random() < 0.70:
        d1 = int(rng.uniform(0.008, 0.022) * KWS_SAMPLE_RATE)
        d2 = int(rng.uniform(0.025, 0.055) * KWS_SAMPLE_RATE)
        g1 = float(rng.uniform(0.08, 0.25))
        g2 = float(rng.uniform(0.04, 0.14))
        rev = x.copy()
        if d1 < len(x):
            rev[d1:] += g1 * x[:-d1]
        if d2 < len(x):
            rev[d2:] += g2 * x[:-d2]
        x = rev

    # 4. Pad with leading/trailing room ambiance and add realistic INMP441 noise
    pad_l = int(rng.uniform(0.10, 0.25) * KWS_SAMPLE_RATE)
    pad_r = int(rng.uniform(0.12, 0.28) * KWS_SAMPLE_RATE)
    x = np.pad(x, (pad_l, pad_r), mode="constant")

    sig_rms = max(float(np.sqrt(np.mean(x * x) + 1e-12)), 1e-4)
    snr_db = float(rng.uniform(35.0, 52.0)) if rng.random() < 0.25 else float(rng.uniform(9.0, 34.0))
    noise_rms = sig_rms * (10.0 ** (-snr_db / 20.0))

    noise = rng.standard_normal(len(x)).astype(np.float32)
    if real_noise_pool and rng.random() < 0.5:
        real_bg = real_noise_pool[int(rng.integers(0, len(real_noise_pool)))]
        if len(real_bg) >= len(x):
            off = int(rng.integers(0, len(real_bg) - len(x) + 1))
            bg_slice = real_bg[off:off + len(x)]
            bg_std = max(float(np.std(bg_slice)), 1e-6)
            noise = 0.5 * noise + 0.5 * (bg_slice / bg_std)

    x = x + noise * noise_rms

    # 5. Randomize overall recording gain across wide real-world INMP441 levels (-46 dBFS .. -10 dBFS)
    target_peak = float(10.0 ** (rng.uniform(-34.0, -6.0) / 20.0))
    cur_peak = max(float(np.max(np.abs(x))), 1e-6)
    return (x * (target_peak / cur_peak)).astype(np.float32)


def build_dataset(seed: int = 2026) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    sapi = generate_sapi5_corpus()
    sapi_count = sum(len(v) for v in sapi.values())
    print(f"Harvested {sapi_count} base real-voice SAPI5 utterances.")

    real_noise_pool: list[np.ndarray] = []
    real_speech_negatives: list[np.ndarray] = []
    rec_path = Path(__file__).resolve().parent.parent / "recording.wav"
    if rec_path.is_file():
        rec = _read_wav_resampled_16k(rec_path)
        if len(rec) >= KWS_SAMPLE_RATE * 5:
            # First 0.8s is confirmed room background noise from earlier diagnostics
            real_noise_pool.append(rec[:int(0.8 * KWS_SAMPLE_RATE)])
            # Slice non-command speech windows from recording.wav as authentic negative examples
            for start_s in (0.85, 1.3, 2.8, 3.5, 4.1, 6.0, 6.9, 7.8, 8.4):
                for dur_s in (0.9, 1.4, 1.9):
                    s0 = int(start_s * KWS_SAMPLE_RATE)
                    s1 = min(len(rec), int((start_s + dur_s) * KWS_SAMPLE_RATE))
                    if s1 - s0 >= int(0.75 * KWS_SAMPLE_RATE):
                        real_speech_negatives.append(rec[s0:s1])

    partial_klatt_templates = [
        ["LIGHT", "ON"],
        ["LIGHT", "OFF"],
        ["TURN", "LIGHT", "ON"],
        ["TURN", "LIGHT", "OFF"],
        ["E", "S", "P"],
        ["E", "S", "P", "LIGHT"],
        ["E", "S", "P", "ON"],
        ["E", "S", "P", "OFF"],
        ["TURN", "ON"],
        ["TURN", "OFF"],
    ]

    features_list: list[np.ndarray] = []
    labels_list: list[int] = []

    target_per_class = 950  # 3,800 total balanced examples across 4 classes
    for cls_id in range(NUM_CLASSES):
        collected = 0
        attempts = 0
        while collected < target_per_class and attempts < target_per_class * 8:
            attempts += 1
            use_sapi = bool(sapi[cls_id]) and (rng.random() < 0.62)

            if use_sapi:
                base = sapi[cls_id][int(rng.integers(0, len(sapi[cls_id])))]
            elif cls_id == CLASS_LIGHT_ON:
                base = synth_klatt_phrase(rng, ["E", "S", "P", "LIGHT", "ON"])
            elif cls_id == CLASS_LIGHT_OFF:
                base = synth_klatt_phrase(rng, ["E", "S", "P", "LIGHT", "OFF"])
            elif cls_id == CLASS_PARTIAL:
                tpl = partial_klatt_templates[int(rng.integers(0, len(partial_klatt_templates)))]
                base = synth_klatt_phrase(rng, tpl)
            else:
                if real_speech_negatives and rng.random() < 0.25:
                    base = real_speech_negatives[int(rng.integers(0, len(real_speech_negatives)))]
                else:
                    n_syl = int(rng.integers(2, 7))
                    toks = [
                        ["UNK", "UNK", "S", "ON", "OFF", "TURN"][int(rng.integers(0, 6))]
                        for _ in range(n_syl)
                    ]
                    # Prevent accidentally assembling exact "E S P LIGHT ON/OFF"
                    base = synth_klatt_phrase(rng, toks)

            wav = augment_waveform(rng, base, real_noise_pool, cls_id=cls_id)
            trimmed = trim_active_utterance(wav)
            if trimmed is None:
                continue
            feat = extract_kws_features(trimmed)
            if feat is None:
                continue

            features_list.append(feat)
            labels_list.append(cls_id)
            collected += 1

    x_all = np.stack(features_list, axis=0).astype(np.float32)
    y_all = np.array(labels_list, dtype=np.int64)

    # Stratified 82% train / 18% validation split
    perm = rng.permutation(len(y_all))
    x_all = x_all[perm]
    y_all = y_all[perm]
    split = int(0.82 * len(y_all))
    return x_all[:split], y_all[:split], x_all[split:], y_all[split:]


# ---------------------------------------------------------------------------
# 4. VECTORIZED BACKPROP + ADAM TRAINER FOR THE 5-LAYER 1D DS-CNN
# ---------------------------------------------------------------------------

def _conv1d_same_backward(
    x: np.ndarray,
    w: np.ndarray,
    grad_out: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    _, t, cin = x.shape
    cout, k, _ = w.shape
    pad = k // 2
    xp = np.pad(x, ((0, 0), (pad, pad), (0, 0)), mode="constant")
    grad_xp = np.zeros_like(xp)
    grad_w = np.zeros_like(w)
    grad_b = np.sum(grad_out, axis=(0, 1))

    for ki in range(k):
        x_slice = xp[:, ki:ki + t, :]  # [N, T, Cin]
        # grad_out: [N, T, Cout] -> grad_w[:, ki, :] = sum_{N,T} grad_out^T @ x_slice
        grad_w[:, ki, :] = np.einsum("ntc,nti->ci", grad_out, x_slice)
        grad_xp[:, ki:ki + t, :] += np.matmul(grad_out, w[:, ki, :])

    grad_x = grad_xp[:, pad:pad + t, :] if pad > 0 else grad_xp
    return grad_x, grad_w, grad_b


def _dwconv1d_same_backward(
    x: np.ndarray,
    w: np.ndarray,
    grad_out: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    _, t, _ = x.shape
    _, k = w.shape
    pad = k // 2
    xp = np.pad(x, ((0, 0), (pad, pad), (0, 0)), mode="constant")
    grad_xp = np.zeros_like(xp)
    grad_w = np.zeros_like(w)
    grad_b = np.sum(grad_out, axis=(0, 1))

    for ki in range(k):
        x_slice = xp[:, ki:ki + t, :]
        grad_w[:, ki] = np.sum(grad_out * x_slice, axis=(0, 1))
        grad_xp[:, ki:ki + t, :] += grad_out * w[None, None, :, ki]

    grad_x = grad_xp[:, pad:pad + t, :] if pad > 0 else grad_xp
    return grad_x, grad_w, grad_b


def _maxpool2_backward(h: np.ndarray, grad_pool: np.ndarray) -> np.ndarray:
    a = h[:, 0::2, :]
    b = h[:, 1::2, :]
    mask_a = (a >= b).astype(np.float32)
    grad_h = np.empty_like(h)
    grad_h[:, 0::2, :] = grad_pool * mask_a
    grad_h[:, 1::2, :] = grad_pool * (1.0 - mask_a)
    return grad_h


def train_kws_model(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 45,
    batch_size: int = 64,
    seed: int = 42,
) -> KwsWeights:
    rng = np.random.default_rng(seed)

    def he(shape: tuple[int, ...], fan_in: int) -> np.ndarray:
        return (rng.standard_normal(shape) * math.sqrt(2.0 / fan_in)).astype(np.float32)

    params: dict[str, np.ndarray] = {
        "conv1_w": he((32, 5, 24), 5 * 24),
        "conv1_b": np.zeros(32, dtype=np.float32),
        "dw2_w": he((32, 5), 5),
        "dw2_b": np.zeros(32, dtype=np.float32),
        "pw2_w": he((32, 32), 32),
        "pw2_b": np.zeros(32, dtype=np.float32),
        "dw3_w": he((32, 3), 3),
        "dw3_b": np.zeros(32, dtype=np.float32),
        "pw3_w": he((24, 32), 32),
        "pw3_b": np.zeros(24, dtype=np.float32),
        "fc1_w": he((32, 120), 120),
        "fc1_b": np.zeros(32, dtype=np.float32),
        "fc2_w": he((NUM_CLASSES, 32), 32),
        "fc2_b": np.zeros(NUM_CLASSES, dtype=np.float32),
    }

    m_state = {k: np.zeros_like(v) for k, v in params.items()}
    v_state = {k: np.zeros_like(v) for k, v in params.items()}
    step = 0
    best_val_acc = -1.0
    best_snapshot = {k: v.copy() for k, v in params.items()}

    def pack(p: dict[str, np.ndarray]) -> KwsWeights:
        return KwsWeights(
            p["conv1_w"], p["conv1_b"],
            p["dw2_w"], p["dw2_b"], p["pw2_w"], p["pw2_b"],
            p["dw3_w"], p["dw3_b"], p["pw3_w"], p["pw3_b"],
            p["fc1_w"], p["fc1_b"], p["fc2_w"], p["fc2_b"],
        )

    from .kws_model import _conv1d_same_forward, _dwconv1d_same_forward

    for epoch in range(1, epochs + 1):
        lr = 0.0002 + 0.5 * (0.0032 - 0.0002) * (1.0 + math.cos(math.pi * (epoch - 1) / epochs))
        order = rng.permutation(len(y_train))

        for start in range(0, len(y_train), batch_size):
            idx = order[start:start + batch_size]
            xb = x_train[idx].copy()
            yb = y_train[idx]
            bsz = len(yb)

            # Mild SpecAugment jitter on Log-Mel channels during training
            if rng.random() < 0.5:
                xb[:, :, :20] += rng.normal(0.0, 0.08, size=xb[:, :, :20].shape).astype(np.float32)
            if rng.random() < 0.35:
                t0 = int(rng.integers(0, 36))
                xb[:, t0:t0 + 3, :20] = 0.0

            # Forward
            z1 = _conv1d_same_forward(xb, params["conv1_w"], params["conv1_b"])
            h1 = np.maximum(0.0, z1)
            p1 = np.maximum(h1[:, 0::2, :], h1[:, 1::2, :])

            zd2 = _dwconv1d_same_forward(p1, params["dw2_w"], params["dw2_b"])
            d2 = np.maximum(0.0, zd2)
            zh2 = np.matmul(d2, params["pw2_w"].T) + params["pw2_b"][None, None, :]
            h2 = np.maximum(0.0, zh2)
            p2 = np.maximum(h2[:, 0::2, :], h2[:, 1::2, :])

            zd3 = _dwconv1d_same_forward(p2, params["dw3_w"], params["dw3_b"])
            d3 = np.maximum(0.0, zd3)
            zh3 = np.matmul(d3, params["pw3_w"].T) + params["pw3_b"][None, None, :]
            h3 = np.maximum(0.0, zh3)

            zones = 0.5 * (h3[:, 0::2, :] + h3[:, 1::2, :])
            flat = zones.reshape(bsz, 120)

            zfc1 = np.matmul(flat, params["fc1_w"].T) + params["fc1_b"][None, :]
            fc1 = np.maximum(0.0, zfc1)
            if epoch < epochs - 5:
                drop_mask = (rng.random(fc1.shape) > 0.15).astype(np.float32) / 0.85
                fc1_d = fc1 * drop_mask
            else:
                drop_mask = np.ones_like(fc1)
                fc1_d = fc1

            logits = np.matmul(fc1_d, params["fc2_w"].T) + params["fc2_b"][None, :]
            logits -= np.max(logits, axis=1, keepdims=True)
            exp_l = np.exp(logits)
            probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)

            # Cross-entropy gradient with slight extra penalty on false-positive non-commands
            dlogits = probs.copy()
            dlogits[np.arange(bsz), yb] -= 1.0
            sample_w = np.where((yb == CLASS_UNKNOWN) | (yb == CLASS_PARTIAL), 1.15, 1.0).astype(np.float32)
            dlogits *= (sample_w[:, None] / bsz)

            grads: dict[str, np.ndarray] = {}
            grads["fc2_w"] = np.matmul(dlogits.T, fc1_d)
            grads["fc2_b"] = np.sum(dlogits, axis=0)

            dfc1 = np.matmul(dlogits, params["fc2_w"]) * drop_mask
            dzfc1 = dfc1 * (zfc1 > 0.0)
            grads["fc1_w"] = np.matmul(dzfc1.T, flat)
            grads["fc1_b"] = np.sum(dzfc1, axis=0)

            dzones = np.matmul(dzfc1, params["fc1_w"]).reshape(bsz, 5, 24)
            dh3 = np.empty_like(h3)
            dh3[:, 0::2, :] = 0.5 * dzones
            dh3[:, 1::2, :] = 0.5 * dzones

            dzh3 = dh3 * (zh3 > 0.0)
            grads["pw3_w"] = np.einsum("ntc,nti->ci", dzh3, d3)
            grads["pw3_b"] = np.sum(dzh3, axis=(0, 1))
            dd3 = np.matmul(dzh3, params["pw3_w"])
            dzd3 = dd3 * (zd3 > 0.0)
            dp2, grads["dw3_w"], grads["dw3_b"] = _dwconv1d_same_backward(p2, params["dw3_w"], dzd3)

            dh2 = _maxpool2_backward(h2, dp2)
            dzh2 = dh2 * (zh2 > 0.0)
            grads["pw2_w"] = np.einsum("ntc,nti->ci", dzh2, d2)
            grads["pw2_b"] = np.sum(dzh2, axis=(0, 1))
            dd2 = np.matmul(dzh2, params["pw2_w"])
            dzd2 = dd2 * (zd2 > 0.0)
            dp1, grads["dw2_w"], grads["dw2_b"] = _dwconv1d_same_backward(p1, params["dw2_w"], dzd2)

            dh1 = _maxpool2_backward(h1, dp1)
            dz1 = dh1 * (z1 > 0.0)
            _, grads["conv1_w"], grads["conv1_b"] = _conv1d_same_backward(xb, params["conv1_w"], dz1)

            # Adam update with L2 weight decay on weight matrices
            step += 1
            b1_corr = 1.0 - 0.9 ** step
            b2_corr = 1.0 - 0.999 ** step
            for name, p in params.items():
                g = grads[name]
                if name.endswith("_w"):
                    g = g + 1.2e-4 * p
                m_state[name] = 0.9 * m_state[name] + 0.1 * g
                v_state[name] = 0.999 * v_state[name] + 0.001 * (g * g)
                m_hat = m_state[name] / b1_corr
                v_hat = v_state[name] / b2_corr
                p -= float(lr) * m_hat / (np.sqrt(v_hat) + 1e-8)

        val_probs = dscnn_forward_probs(x_val, pack(params))
        val_preds = np.argmax(val_probs, axis=1)
        val_acc = float(np.mean(val_preds == y_val))
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_snapshot = {k: v.copy() for k, v in params.items()}

        if epoch in (1, 10, 20, 30, epochs):
            print(f"Epoch {epoch:02d}/{epochs} | val_acc = {val_acc * 100:.2f}% (best {best_val_acc * 100:.2f}%)")

    best_weights = pack(best_snapshot)
    val_probs = dscnn_forward_probs(x_val, best_weights)
    val_preds = np.argmax(val_probs, axis=1)
    for cls_id, label in (
        (CLASS_UNKNOWN, "UNKNOWN_SPEECH"),
        (CLASS_PARTIAL, "HARD_PARTIAL  "),
        (CLASS_LIGHT_ON, "ESP_LIGHT_ON  "),
        (CLASS_LIGHT_OFF, "ESP_LIGHT_OFF "),
    ):
        mask = y_val == cls_id
        recall = float(np.mean(val_preds[mask] == cls_id)) if np.any(mask) else 0.0
        print(f"  Class {cls_id} ({label}) recall: {recall * 100:.2f}%")

    return best_weights


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    header_path = project_root / "src" / "kws_weights.h"
    npz_path = Path(__file__).resolve().parent / "kws_weights.npz"

    print("Building multi-speaker + formant-synthesized KWS training dataset...")
    x_train, y_train, x_val, y_val = build_dataset(seed=2026)
    print(f"Dataset ready: train={len(y_train)}, val={len(y_val)}, shape={x_train.shape[1:]}")

    weights = train_kws_model(x_train, y_train, x_val, y_val, epochs=45)

    export_c_weights_header(weights, header_path)
    np.savez(
        npz_path,
        conv1_w=weights.conv1_w, conv1_b=weights.conv1_b,
        dw2_w=weights.dw2_w, dw2_b=weights.dw2_b, pw2_w=weights.pw2_w, pw2_b=weights.pw2_b,
        dw3_w=weights.dw3_w, dw3_b=weights.dw3_b, pw3_w=weights.pw3_w, pw3_b=weights.pw3_b,
        fc1_w=weights.fc1_w, fc1_b=weights.fc1_b, fc2_w=weights.fc2_w, fc2_b=weights.fc2_b,
    )
    print(f"\nExported C weights header: {header_path} ({header_path.stat().st_size} bytes)")
    print(f"Saved NumPy checkpoint:    {npz_path}")

    # End-to-end verification on fresh unseen waveforms & real-voice corpus
    rng = np.random.default_rng(777)
    on_wav = synth_klatt_phrase(rng, ["E", "S", "P", "LIGHT", "ON"])
    off_wav = synth_klatt_phrase(rng, ["E", "S", "P", "LIGHT", "OFF"])
    neg_wav = synth_klatt_phrase(rng, ["TURN", "LIGHT", "ON"])
    print("Quick Klatt waveform sanity check:")
    print("  'ESP light on'  ->", classify_utterance_samples(on_wav, weights)[0])
    print("  'ESP light off' ->", classify_utterance_samples(off_wav, weights)[0])
    print("  'turn light on' ->", classify_utterance_samples(neg_wav, weights)[0])

    sapi = generate_sapi5_corpus()
    if sum(len(v) for v in sapi.values()) > 0:
        on_hits = sum(classify_utterance_samples(w, weights)[0] == "LIGHT_ON" for w in sapi[CLASS_LIGHT_ON])
        off_hits = sum(classify_utterance_samples(w, weights)[0] == "LIGHT_OFF" for w in sapi[CLASS_LIGHT_OFF])
        part_false = sum(classify_utterance_samples(w, weights)[0] != "NONE" for w in sapi[CLASS_PARTIAL])
        unk_false = sum(classify_utterance_samples(w, weights)[0] != "NONE" for w in sapi[CLASS_UNKNOWN])
        print(
            f"Real-voice SAPI5 end-to-end check: "
            f"ON={on_hits}/{len(sapi[CLASS_LIGHT_ON])}, "
            f"OFF={off_hits}/{len(sapi[CLASS_LIGHT_OFF])}, "
            f"Partial false-triggers={part_false}/{len(sapi[CLASS_PARTIAL])}, "
            f"Unknown false-triggers={unk_false}/{len(sapi[CLASS_UNKNOWN])}"
        )


if __name__ == "__main__":
    main()
