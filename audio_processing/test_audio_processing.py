import math
import random
import tempfile
import unittest
from pathlib import Path

from .biquad_filters import high_pass, low_pass
from .dc_offset import remove_dc_offset
from .diagnostics import analyze
from .gain_control import peak_dbfs, rms_dbfs
from .noise_estimator import estimate_noise
from .peak_limiter import limit_peaks
from .pipeline import ProcessingConfig, process_samples
from .restoration import declick_samples, detect_tonal_interference_hz, remove_tonal_interference
from .vad import speech_segments
from .wav_io import read_mono_pcm16, write_mono_pcm16


class AudioProcessingTests(unittest.TestCase):
    def test_dc_offset_is_removed(self):
        self.assertAlmostEqual(sum(remove_dc_offset([0.2, 0.4, 0.6])), 0.0)

    def test_filters_preserve_length_and_finite_values(self):
        samples = [math.sin(index * 0.1) for index in range(1000)]
        output = low_pass(high_pass(samples, 16000), 16000)
        self.assertEqual(len(output), len(samples))
        self.assertTrue(all(math.isfinite(value) for value in output))

    def test_limiter_prevents_clipping(self):
        output = limit_peaks([-2.0, 0.0, 2.0], -1.0)
        self.assertLessEqual(max(abs(value) for value in output), 10 ** (-1 / 20))

    def test_wav_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.wav"
            write_mono_pcm16(path, 16000, [-0.5, 0.0, 0.5])
            rate, samples = read_mono_pcm16(path)
        self.assertEqual(rate, 16000)
        self.assertAlmostEqual(samples[0], -0.5, places=4)
        self.assertAlmostEqual(samples[2], 0.5, places=4)

    def test_noise_estimator_and_vad(self):
        samples = [0.001] * 16000
        samples[4800:11200] = [0.2] * 6400
        detected = speech_segments(samples, 16000, -20)
        profile = estimate_noise(samples, 16000, speech_segments=detected)
        self.assertTrue(profile.confirmed)
        self.assertTrue(speech_segments(samples, 16000, -20))

    def test_diagnostics_warns_when_speech_is_quieter_than_background(self):
        samples = [0.03] * 16000
        samples[4800:11200] = [0.01] * 6400
        self.assertIsNotNone(analyze(samples, 16000, -35, (0.3, 0.7)).warning)

    def test_vad_keeps_long_silence_between_speech(self):
        samples = [0.001] * 48000
        samples[4800:9600] = [0.2] * 4800
        samples[33600:38400] = [0.2] * 4800
        self.assertEqual(len(speech_segments(samples, 16000, -20)), 2)

    def test_declick_repairs_isolated_i2s_glitches(self):
        sr = 16000
        clean = [0.15 * math.sin(2.0 * math.pi * 300.0 * i / sr) for i in range(4000)]
        glitched = clean[:]
        glitched[1000] = 0.98
        glitched[2500] = -0.95
        repaired = declick_samples(glitched, sr)
        self.assertLess(abs(repaired[1000] - clean[1000]), 0.05)
        self.assertLess(abs(repaired[2500] - clean[2500]), 0.05)

    def test_tonal_hum_and_usb_whine_removal(self):
        rng = random.Random(42)
        sr = 16000
        n = sr * 2
        noisy = [
            0.004 * rng.gauss(0.0, 1.0)
            + 0.025 * math.sin(2.0 * math.pi * 1000.0 * i / sr)
            + 0.020 * math.sin(2.0 * math.pi * 120.0 * i / sr)
            for i in range(n)
        ]
        detected = detect_tonal_interference_hz(noisy, sr, noise_samples=noisy)
        self.assertTrue(any(abs(f - 1000.0) < 6.0 for f in detected))
        self.assertTrue(any(abs(f - 120.0) < 6.0 for f in detected))
        cleaned, _ = remove_tonal_interference(noisy, sr, noise_samples=noisy)
        # Skip initial 50 ms filter settling and verify strong RMS reduction
        self.assertLess(rms_dbfs(cleaned[800:]), rms_dbfs(noisy[800:]) - 8.0)

    def test_studio_pipeline_dramatically_improves_noisy_voice_snr(self):
        rng = random.Random(1234)
        sr = 16000
        duration = 4
        n = sr * duration
        samples = []
        speech_window = (1.0, 2.8)
        for i in range(n):
            t = i / sr
            # Background: DC offset + 60 Hz hum + 1 kHz USB SOF whine + broadband MEMS hiss
            bg = (
                -0.035
                + 0.015 * math.sin(2.0 * math.pi * 60.0 * t)
                + 0.010 * math.sin(2.0 * math.pi * 1000.0 * t)
                + 0.014 * rng.gauss(0.0, 1.0)
            )
            voice = 0.0
            if speech_window[0] <= t <= speech_window[1]:
                env = 0.65 + 0.35 * math.sin(2.0 * math.pi * 4.0 * t)
                f0 = 145.0 + 12.0 * math.sin(2.0 * math.pi * 2.5 * t)
                voice = env * (
                    0.070 * math.sin(2.0 * math.pi * f0 * t)
                    + 0.055 * math.sin(2.0 * math.pi * 2.0 * f0 * t)
                    + 0.040 * math.sin(2.0 * math.pi * 4.0 * f0 * t)
                    + 0.025 * math.sin(2.0 * math.pi * 1200.0 * t)
                    + 0.018 * math.sin(2.0 * math.pi * 2600.0 * t)
                )
            samples.append(bg + voice)

        # Inject two digital I2S bit-error spikes
        samples[5000] = 0.92
        samples[24000] = -0.88

        before = analyze(samples, sr, expected_speech=speech_window)
        enhanced = process_samples(samples, sr, ProcessingConfig())
        after = analyze(enhanced, sr, expected_speech=speech_window)

        snr_improvement = after.speech_to_background_db - before.speech_to_background_db
        self.assertGreater(snr_improvement, 18.0, f"Expected >18 dB SNR gain, got {snr_improvement:.2f} dB")
        self.assertLessEqual(peak_dbfs(enhanced), -0.98)
        self.assertGreater(after.speech_rms_dbfs, -24.0)

    def test_wiener_and_spectral_gate_modes_reduce_noise(self):
        rng = random.Random(99)
        sr = 16000
        samples = [0.012 * rng.gauss(0.0, 1.0) for _ in range(sr * 2)]
        for i in range(int(0.6 * sr), int(1.4 * sr)):
            t = i / sr
            samples[i] += 0.12 * math.sin(2.0 * math.pi * 440.0 * t)

        before = analyze(samples, sr, expected_speech=(0.6, 1.4))
        for mode in ("wiener", "spectral-gate"):
            out = process_samples(samples, sr, ProcessingConfig(noise_reduction=mode))
            after = analyze(out, sr, expected_speech=(0.6, 1.4))
            self.assertEqual(len(out), len(samples))
            self.assertGreater(after.speech_to_background_db, before.speech_to_background_db + 8.0)

    def test_kws_recognizes_commands_and_rejects_random_speech_and_noise(self):
        import numpy as np
        from .kws_model import KwsWeights, classify_utterance_samples
        from .train_kws import synth_klatt_phrase

        npz_path = Path(__file__).resolve().parent / "kws_weights.npz"
        self.assertTrue(npz_path.is_file(), "kws_weights.npz checkpoint must exist")
        ckpt = np.load(npz_path)
        weights = KwsWeights(
            ckpt["conv1_w"], ckpt["conv1_b"],
            ckpt["dw2_w"], ckpt["dw2_b"], ckpt["pw2_w"], ckpt["pw2_b"],
            ckpt["dw3_w"], ckpt["dw3_b"], ckpt["pw3_w"], ckpt["pw3_b"],
            ckpt["fc1_w"], ckpt["fc1_b"], ckpt["fc2_w"], ckpt["fc2_b"],
        )

        rng = np.random.default_rng(101)

        # 1. Must recognize "ESP light on" across speakers and volume levels
        on_wav = synth_klatt_phrase(rng, ["E", "S", "P", "LIGHT", "ON"])
        self.assertEqual(classify_utterance_samples(on_wav, weights)[0], "LIGHT_ON")
        self.assertEqual(classify_utterance_samples(on_wav * 0.08, weights)[0], "LIGHT_ON")

        # 2. Must recognize "ESP light off" across speakers, soft '/f/' endings, and long paused utterances
        off_wav = synth_klatt_phrase(rng, ["E", "S", "P", "LIGHT", "OFF"])
        self.assertEqual(classify_utterance_samples(off_wav, weights)[0], "LIGHT_OFF")
        self.assertEqual(classify_utterance_samples(off_wav * 0.08, weights)[0], "LIGHT_OFF")

        soft_f_off = off_wav.copy()
        tail_n = int(0.18 * 16000)
        soft_f_off[-tail_n:] *= np.linspace(1.0, 0.25, tail_n, dtype=np.float32)
        self.assertEqual(classify_utterance_samples(soft_f_off, weights)[0], "LIGHT_OFF")

        # 3. Must reject partial phrases, generic speech, pure noise, and short impulses
        for neg_tokens in (
            ["LIGHT", "ON"],
            ["LIGHT", "OFF"],
            ["TURN", "LIGHT", "ON"],
            ["TURN", "LIGHT", "OFF"],
            ["E", "S", "P"],
            ["UNK", "UNK", "UNK"],
        ):
            neg_wav = synth_klatt_phrase(rng, neg_tokens)
            self.assertEqual(classify_utterance_samples(neg_wav, weights)[0], "NONE")

        noise_only = (0.01 * rng.standard_normal(16000 * 2)).astype(np.float32)
        self.assertEqual(classify_utterance_samples(noise_only, weights)[0], "NONE")

        short_clap = np.zeros(16000, dtype=np.float32)
        short_clap[4000:4800] = 0.7 * rng.standard_normal(800).astype(np.float32)
        self.assertEqual(classify_utterance_samples(short_clap, weights)[0], "NONE")


if __name__ == "__main__":
    unittest.main()
