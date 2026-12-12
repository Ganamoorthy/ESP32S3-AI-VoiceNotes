# ESP32-S3 AI Voice Notes

An ESP32-S3 voice recorder and offline voice-command controller using an INMP441 I2S MEMS microphone. The ESP32 continuously runs on-device keyword spotting to control its built-in RGB LED (`"ESP light on"` / `"ESP light off"`), and seamlessly captures clean, oversampled 10-second PCM voice notes in UART-silent mode for studio Python DSP enhancement.

## Voice-Controlled RGB LED Commands (Always-On Offline KWS)

Whenever the ESP32-S3 is powered on and idle (not actively recording a 10-second WAV file for the computer), it listens continuously for two spoken commands:

| Spoken Command | Built-in RGB LED Action | UART Status Event |
|---|---|---|
| **"ESP light on"** | Turns built-in WS2812 RGB LED **ON (Green)** | `VOICE_CMD:LIGHT_ON` |
| **"ESP light off"** | Turns built-in WS2812 RGB LED **OFF** | `VOICE_CMD:LIGHT_OFF` |
| Any other speech / noise / partial phrase (e.g. *"light on"*, *"hello"*) | **Ignored** (LED state unchanged) | *(none)* |

### On-Device Speech Recognition Architecture
- **Non-Blocking Dual-Core FreeRTOS Pipeline (`src/main.c`)**:
  - **Core 0 (`audio_capture_task`, Priority 6)**: Dedicated I2S DMA reader (`48 kHz` $\rightarrow$ 6th-order Butterworth anti-aliasing filter $\rightarrow$ `16 kHz` decimation) pushing frames with `0`-tick wait into a lock-free `StreamBuffer` so audio capture is never blocked.
  - **Core 1 (`voice_command_kws_task`, Priority 3)**: Runs streaming utterance endpointing, `512`-pt FFT + `20` Log-Mel filterbanks + utterance CMVN + `4` articulatory sibilant/voicing ratios resampled to a speaking-rate-invariant `40 x 24` grid, classified by a **5-layer 1D Depthwise-Separable CNN (DS-CNN)** (`src/kws_engine.c`, `src/kws_weights.h`) plus a **two-stage phonetic prefix/tail verifier**.
- **Hardware WS2812 RGB LED Driver (`src/rgb_led.c`)**: Uses ESP-IDF's hardware RMT peripheral (`esp_driver_rmt`) on `GPIO 48` (ESP32-S3-DevKitC-1 v1.0 / N16R8) and mirrors to `GPIO 38` (DevKitC-1 v1.1).

## Key Quality Improvements

### 1. ESP32-S3 Capture Firmware (`src/main.c`)
- **48 kHz 3x Oversampling + 3:1 Anti-Aliased Decimation**: Clocks the INMP441 at its optimal 3.072 MHz datasheet BCLK (`48 kHz`) for full 61 dBA MEMS modulator SNR, filters through a 6th-order Butterworth anti-aliasing cascade (`6.8 kHz`), and decimates 3:1 to `16 kHz` (+4.8 dB oversampling SNR improvement).
- **UART-Silent PSRAM Recording**: Buffers the full 10-second capture (`320 KB`) in PSRAM/RAM while UART TX stays **100% silent**, eliminating the 62.5 Hz power-rail buzz caused by bursting UART packets while recording.
- **24-Bit Floating-Point Front-End DSP**: Extracts full 24-bit signed precision (`raw >> 8`), runs a 1.0 s filter-primed warmup (zero startup click/pop), removes DC offset + `<85 Hz` rumble *before* applying +12 dB gain, and uses smooth soft-knee saturation + TPDF dithering to 16-bit PCM.
- **Signal-Integrity Hardening**: Enables internal pull-down on `DOUT/SD` (`GPIO 6`) so tri-state bits never float, and lowers `BCLK`/`WS` GPIO drive strength (`GPIO_DRIVE_CAP_0`) to suppress jumper-wire ringing.

### 2. Python Studio Voice-Note Pipeline (`audio_processing/`)
- **Enabled by Default**: Both `python record_audio.py` and `python process_audio.py` now run the full **`studio`** restoration chain automatically (previously `noise_reduction` defaulted to `"none"` and boosted raw noise by up to +24 dB).
- **I2S De-Clicker (`restoration.py`)**: Repairs isolated digital bit-glitches and impulse clicks using local Median Absolute Deviation (MAD) interpolation before STFT.
- **Adaptive Hum & Tonal EMI Notch Canceller (`restoration.py`)**: Automatically detects and surgically notches narrowband stationary interference (50/60 Hz mains hum harmonics, 1 kHz USB Start-Of-Frame whine, UART burst harmonics, and regulator tones) without affecting voice pitch.
- **Studio OM-LSA / Decision-Directed Denoiser (`spectral_noise_reduction.py`)**: Combines Ephraim-Malah *a-priori* SNR tracking, Minimum Controlled Recursive Averaging (MCRA) continuous noise floor tracking, frequency-dependent perceptual oversubtraction, Speech Presence Probability (SPP) weighting, and musical-noise island suppression.
- **Smooth Downward Expander + Vocal Clarity EQ + Smart Speech AGC (`gain_control.py`, `biquad_filters.py`, `peak_limiter.py`)**: Gently quiets inter-word pauses without clipping consonants, cuts 220 Hz mud, boosts 2.8 kHz speech intelligibility, balances vocal dynamics to `-17.5 dBFS` RMS without over-amplifying low-SNR silence, and protects peaks with a 3 ms lookahead envelope limiter.

## Hardware Wiring & Low-Noise Tips

- **ESP32-S3 DevKitC-1**
- **INMP441 I2S MEMS microphone**
- **USB data cable**

| INMP441 pin | ESP32-S3 pin | Notes |
|---|---|---|
| `SCK` / `BCLK` | `GPIO 4` | Keep wire short (< 10 cm) |
| `WS` / `LRCLK` | `GPIO 5` | Keep wire short (< 10 cm) |
| `SD` / `DOUT` | `GPIO 6` | Internal pull-down enabled in firmware |
| `L/R` | `GND` | **Must be wired directly to `GND`** (selects Left channel; never leave floating!) |
| `VDD` | `3.3V` | Add a `0.1 uF` ceramic + `10 uF` capacitor across `VDD` and `GND` near the mic |
| `GND` | `GND` | Twist `GND` wire loosely with `VDD` to minimize power-loop EMI |

> **Important**: Never leave the INMP441 `L/R` pin floating—a floating `L/R` pin causes intermittent channel dropouts and severe digital static. Speak 8–15 cm from the microphone port.

## Project Structure

```text
ESP32S3_AI_VoiceNotes/
|-- platformio.ini
|-- src/
|   |-- main.c                         # Dual-core non-blocking I2S capture + UART + KWS tasks
|   |-- rgb_led.h / rgb_led.c          # Hardware RMT WS2812 built-in RGB LED driver (GPIO 48/38)
|   |-- kws_engine.h / kws_engine.c    # Streaming Mel-FFT + 1D DS-CNN + phonetic keyword spotter
|   `-- kws_weights.h                  # Exported Mel filterbank & DS-CNN model weights
|-- record_audio.py                    # Serial recorder + automatic studio enhancer
|-- process_audio.py                   # CLI launcher for audio enhancement
|-- requirements-audio.txt             # NumPy & Matplotlib dependencies
`-- audio_processing/                  # Studio voice restoration, KWS trainer, & analysis package
    |-- kws_model.py                   # Shared Python 40x24 Log-Mel + DS-CNN inference & C exporter
    |-- train_kws.py                   # Multi-speaker + Klatt formant KWS trainer
    |-- analyze_audio.py               # Diagnostic CLI
    |-- process_audio.py               # Enhancement CLI
    |-- pipeline.py                    # End-to-end 10-stage studio pipeline
    |-- restoration.py                 # I2S de-clicker & hum/USB EMI notch remover
    |-- spectral_noise_reduction.py    # Studio OM-LSA, Wiener, and soft spectral gate
    |-- biquad_filters.py              # 4th-order Butterworth, notches, & vocal EQ
    |-- dc_offset.py                   # DC removal
    |-- noise_estimator.py             # Confirmed non-speech noise profiling
    |-- gain_control.py                # Downward expander, speech compressor, & AGC
    |-- peak_limiter.py                # 3 ms lookahead distortion-free peak limiter
    |-- vad.py                         # Adaptive voice activity detection
    |-- diagnostics.py                 # Metrics, before/after SNR report, & plots
    |-- wav_io.py                      # Mono 16-bit PCM WAV I/O
    `-- test_audio_processing.py       # Automated unit & SNR benchmark tests
```

## Build & Upload ESP32-S3 Firmware

```powershell
pio run
pio run -t upload -p COM4
```
*(Replace `COM4` with your board's port from `pio device list`, and close Serial Monitor before recording.)*

## Capture & Automatically Enhance a Voice Note

```powershell
.\.venv\Scripts\python.exe record_audio.py --port COM4
```

This warms up the mic for 1.0 s, displays a live 10-second `"SPEAK NOW"` countdown while the ESP32 records in UART-silent mode, saves raw audio to `recording.wav`, and automatically writes the studio-enhanced output to `processed.wav` with a before/after SNR report.

## Re-Process an Existing WAV File

Studio enhancement (default):

```powershell
.\.venv\Scripts\python.exe process_audio.py recording.wav
```

Compare alternative denoising modes or options:

```powershell
.\.venv\Scripts\python.exe process_audio.py recording.wav --noise-reduction studio
.\.venv\Scripts\python.exe process_audio.py recording.wav --noise-reduction wiener
.\.venv\Scripts\python.exe process_audio.py recording.wav --noise-reduction spectral-gate
```

Inspect diagnostics and save a waveform + spectrum plot:

```powershell
.\.venv\Scripts\python.exe -m audio_processing.analyze_audio recording.wav --plot diagnostics_raw.png
.\.venv\Scripts\python.exe -m audio_processing.analyze_audio processed.wav --plot diagnostics_clean.png
```

## Run Automated Tests

```powershell
.\.venv\Scripts\python.exe -m unittest audio_processing.test_audio_processing
```
