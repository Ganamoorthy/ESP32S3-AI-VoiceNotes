import math
import random
import tempfile
import unittest
from unittest import mock
from pathlib import Path

from .biquad_filters import high_pass, low_pass
from .dc_offset import remove_dc_offset
from .diagnostics import analyze
from .gain_control import peak_dbfs, rms_dbfs
from .neural_denoise import find_deep_filter, neural_denoise
from .noise_estimator import estimate_noise
from .peak_limiter import limit_peaks
from .pipeline import ProcessingConfig, process_samples
from .restoration import declick_samples, detect_tonal_interference_hz, remove_dma_buzz, remove_tonal_interference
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

    @staticmethod
    def _voice_and_buzz(with_buzz):
        rng = random.Random(7)
        sr = 16000
        voice, noisy = [], []
        for i in range(sr * 6):
            t = i / sr
            # Voiced bursts whose pitch sweeps through the buzz fundamental
            f0 = 110.0 + 20.0 * math.sin(2.0 * math.pi * 0.7 * t)
            v = 0.08 * math.sin(2.0 * math.pi * f0 * t) if (t % 2.0) > 1.0 else 0.0
            position = (3 * i) % 511
            buzz = 0.02 * math.exp(-position / 40.0) if with_buzz else 0.0
            voice.append(v)
            noisy.append(v + buzz + 0.002 * rng.gauss(0.0, 1.0))
        return sr, voice, noisy

    def test_dma_buzz_is_removed_without_touching_voice(self):
        sr, voice, noisy = self._voice_and_buzz(True)
        cleaned, removed = remove_dma_buzz(noisy, sr)
        self.assertTrue(math.isfinite(removed))
        mean = sum(cleaned) / len(cleaned)
        before = rms_dbfs([a - b for a, b in zip(noisy, voice)])
        after = rms_dbfs([a - b - mean for a, b in zip(cleaned, voice)])
        self.assertLess(after, before - 5.0)

    def test_dma_buzz_removal_leaves_other_recordings_unchanged(self):
        sr, _, clean = self._voice_and_buzz(False)
        self.assertEqual(remove_dma_buzz(clean, sr)[0], clean)

    def test_auto_mode_falls_back_to_studio_without_the_ai_program(self):
        sr, _, noisy = self._voice_and_buzz(True)
        with mock.patch("audio_processing.pipeline.find_deep_filter", return_value=None):
            auto = process_samples(noisy, sr, ProcessingConfig())
        self.assertEqual(auto, process_samples(noisy, sr, ProcessingConfig(noise_reduction="studio")))
        with mock.patch("audio_processing.pipeline.find_deep_filter", return_value=Path("x")), \
                mock.patch("audio_processing.pipeline.neural_denoise", side_effect=RuntimeError("broken.")), \
                self.assertWarns(UserWarning):
            self.assertEqual(process_samples(noisy, sr, ProcessingConfig()), auto)

    @unittest.skipUnless(find_deep_filter(), "DeepFilterNet program is not installed")
    def test_ai_denoiser_removes_noise_and_keeps_length(self):
        rng = random.Random(3)
        noise = [0.01 * rng.gauss(0.0, 1.0) for _ in range(16000 * 2 + 37)]
        cleaned = neural_denoise(noise, 16000)
        self.assertEqual(len(cleaned), len(noise))
        self.assertLess(rms_dbfs(cleaned[8000:24000]), rms_dbfs(noise[8000:24000]) - 12.0)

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
        enhanced = process_samples(samples, sr, ProcessingConfig(noise_reduction="studio"))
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

    def test_silence_threshold_dbfs_override_is_respected_in_pipeline(self):
        sr = 16000
        # Background at ~-60 dBFS, quiet speech burst at ~-26 dBFS (0.05 amplitude)
        samples = [0.001 * math.sin(2.0 * math.pi * 210.0 * i / sr) for i in range(sr * 2)]
        for i in range(int(0.5 * sr), int(1.3 * sr)):
            samples[i] = 0.05 * math.sin(2.0 * math.pi * 440.0 * i / sr)

        with mock.patch("audio_processing.pipeline.speech_segments", wraps=speech_segments) as spy:
            process_samples(
                samples,
                sr,
                ProcessingConfig(noise_reduction="studio", silence_threshold_dbfs=-35.0),
            )
            self.assertGreaterEqual(spy.call_count, 1)
            for call in spy.call_args_list:
                self.assertEqual(call.kwargs.get("threshold_dbfs"), -35.0)

    def test_check_mic_measure_and_verdict(self):
        import check_mic

        rng = random.Random(11)
        sr = 16000
        quiet_good = [0.0002 * rng.gauss(0.0, 1.0) for _ in range(sr * 3)]
        for i in range(sr, sr * 2):
            quiet_good[i] += 0.08 * math.sin(2.0 * math.pi * 300.0 * i / sr)
        noise, loudest, change = check_mic.measure(quiet_good)
        self.assertLess(noise, check_mic.GOOD_NOISE_DBFS)
        self.assertGreater(loudest - noise, check_mic.GOOD_VOICE_MARGIN_DB)
        self.assertIn("GOOD", check_mic.verdict(noise, loudest, change))

        self.assertIn("BAD", check_mic.verdict(-45.0, -20.0, 1.0))
        self.assertIn("FAIR", check_mic.verdict(-60.0, -20.0, 1.0))
        self.assertIn("weak", check_mic.verdict(-70.0, -55.0, 1.0))
        self.assertIn("loose wire", check_mic.verdict(-70.0, -30.0, 10.5))

        # Short buffer (< 480 samples) must not crash
        short_n, short_l, short_c = check_mic.measure([0.01] * 100)
        self.assertTrue(math.isfinite(short_n) and math.isfinite(short_l))
        self.assertEqual(short_c, 0.0)

    def test_non_resetting_serial_connection_preserves_relay_state(self):
        import record_audio

        events = []

        class FakeSerial:
            def __init__(self):
                self.port = None
                self.baudrate = None
                self.timeout = None
                self.write_timeout = None
                self._dtr = True
                self._rts = True

            @property
            def dtr(self):
                return self._dtr

            @dtr.setter
            def dtr(self, value):
                self._dtr = value
                events.append(("dtr", value))

            @property
            def rts(self):
                return self._rts

            @rts.setter
            def rts(self, value):
                self._rts = value
                events.append(("rts", value))

            def open(self):
                events.append(("open", self._dtr, self._rts))

            def reset_input_buffer(self):
                events.append(("flush_in",))

            def readline(self):
                return b"READY\r\n"

        with mock.patch("record_audio.serial.Serial", FakeSerial):
            ser = record_audio.open_esp32_serial("COM4", 921600)
            record_audio.wait_until_esp32_ready(ser)

        self.assertIn(("open", False, False), events)
        # Must not pulse RTS True when READY is already streaming
        self.assertNotIn(("rts", True), events)


if __name__ == "__main__":
    unittest.main()
