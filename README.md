# ESP32-S3 AI Voice Notes

An ESP32-S3 voice recorder and offline voice-command relay controller using an **INMP441 I2S MEMS microphone**. The board continuously runs on-device speech recognition (**Espressif ESP-SR MultiNet7**, speaker-independent) to switch an external relay and LED circuit (`"Jarvis lights on"` / `"Jarvis lights off"`), and captures clean, 3x-oversampled 10-second PCM voice notes in UART-silent mode for studio Python DSP enhancement.

**Highlights**

- Two offline voice commands, with no cloud, Wi-Fi or voice training needed
- 64 built-in pronunciations (32 per command), tuned with real voice recordings
- 10-second voice notes recorded to the PC, with optional AI noise removal
- A microphone checker that tells you whether the signal is good enough

**Contents**: [Quick Start](#quick-start) · [Voice Commands](#voice-controlled-relay--external-led-always-on-offline) · [Audio Architecture](#audio-capture--enhancement-architecture) · [Wiring](#hardware-wiring) · [Project Structure](#project-structure) · [Setup & Usage](#setup-build--usage)

---

## Quick Start

1. **Wire** the microphone and relay as shown in [Hardware Wiring](#hardware-wiring).
2. **Upload** the firmware and speech model (replace `COM4` with your port from `pio device list`):
   ```powershell
   pio run -t upload -p COM4
   ```
3. **Open the serial monitor**, press the board's reset button, and check for `SPEECH=OK`:
   ```powershell
   pio device monitor -p COM4 -b 921600
   ```
4. **Say** "Jarvis lights on", then "Jarvis lights off". Each recognized command prints a line like this:
   ```text
   VOICE_CMD:LIGHT_ON (relay=ON gpio=3 conf=95% peak=-25dBFS noise=-62dBFS)
   ```

---

## Voice-Controlled Relay & External LED (Always-On, Offline)

Whenever the ESP32-S3 is powered on and idle (not recording a 10-second WAV file for the PC), it continuously listens for two spoken commands to switch the **Relay Module (`GPIO 3`)** and the external LED wired across `Relay COM -> Relay NO`:

| Spoken Command | Relay (`GPIO 3`) & External LED Action | UART Status Event |
|---|---|---|
| **"Jarvis lights on"** | Turns **Relay (`GPIO 3`) ON** (`COM -> NO` closes, LED **ON**) | `VOICE_CMD:LIGHT_ON` |
| **"Jarvis lights off"** | Turns **Relay (`GPIO 3`) OFF** (`COM -> NO` opens, LED **OFF**) | `VOICE_CMD:LIGHT_OFF` |
| Other speech / partial phrases (e.g. *"lights on"*, *"hello"*) | **Ignored** (relay state unchanged) | `VOICE_HEARD:ignored` |

> **Relay Polarity**: `#define RELAY_ACTIVE_LOW 1` in [src/main.c](src/main.c) configures Active-LOW relay control (`HIGH = OFF` at boot, `LOW = ON` when `"Jarvis lights on"` is spoken). The output level is pre-latched to `OFF` before enabling the GPIO driver to prevent boot clicks. Set `RELAY_ACTIVE_LOW` to `0` if using an Active-HIGH module.

### Getting the Best Recognition

- Speak **5–15 cm** from the microphone, at normal or slightly fast speed.
- Say the whole command in one go. Pauses of up to about 1.2 seconds are tolerated.
- Finish "off" with a clear "f" sound, because "on" and "off" differ only at the end.
- Commands can follow each other directly: "Jarvis lights on, Jarvis lights off".

**Known limits**: recognition gets less reliable farther from the microphone or in a noisy room. The relay switches on any match the model reports; `conf` is printed, but the firmware sets no minimum for it.

### On-Device Speech Pipeline (`src/main.c`, `src/speech_engine.c`)

- **Core 0 — `audio_capture_task` (Priority 6, 4 KB stack)**: Reads 32-bit I2S DMA frames at **48 kHz**, runs the 24-bit floating-point front-end DSP, decimates 3:1 to **16 kHz**, and pushes PCM16 samples into a lock-free FreeRTOS `StreamBuffer` (~500 ms) with a `0`-tick wait so audio capture never blocks on inference.
- **Core 1 — `voice_command_task` (Priority 3, 12 KB stack)**: Processes `10 ms` (160-sample) frames at `16 kHz`:
  1. **Noise Suppression**: ESP-SR `ns_pro_create` (with `ns_create` fallback) attenuates stationary MEMS hiss before detection.
  2. **VAD-Gated Listening & Pre-Roll**: WebRTC VAD (`VAD_MODE_1`) combined with an adaptive noise-floor threshold starts MultiNet7 only after `30 ms` of confirmed speech (`ONSET_CONFIRM_FRAMES = 3`), flushing a **500 ms circular pre-roll buffer** (`PREROLL_FRAMES = 50`) so the initial `"Jarvis"` syllable is preserved.
  3. **Utterance Hysteresis**: While listening, a lower sustain threshold (`SUSTAIN_FACTOR = 0.5`) and **1200 ms** trailing silence timeout (`END_SILENCE_FRAMES = 120`) prevent slow or quiet words from cutting off early. MultiNet7 uses a `6000 ms` active window (`LISTEN_WINDOW_MS`).
  4. **Post-Command Cooldown**: A `250 ms` echo guard (`POST_CMD_COOLDOWN_FRAMES = 25`) prevents double-triggers while still buffering audio into pre-roll for back-to-back commands.
  5. **Speech-Gated AGC**: Normalizes confirmed speech peaks toward ~`-9 dBFS` (`AGC_TARGET_PEAK = 11600`, max gain `6.0x`), capped by a noise ceiling (`AGC_NOISE_CEILING_RMS = 260`) so room silence is never amplified, with an instant clip guard (`28000`).
  6. **Recognition (`MultiNet7` English)**: Loaded from the `model` flash partition into PSRAM. 64 accent and connected-speech phoneme variants, 32 per command (including real-voice tuned pronunciations such as `"Jar-vees"`, soft/dropped `V`, and `"ohf"`/`"ov"`) map to `SPEECH_LIGHT_ON` and `SPEECH_LIGHT_OFF`.
- **Customizing Commands**: Edit the `PHRASES[]` table in [src/speech_engine.c](src/speech_engine.c). See [Adding a Pronunciation](#adding-a-pronunciation).
- **Model Storage**: `espressif/esp-sr` (`2.6.2`, [src/idf_component.yml](src/idf_component.yml)) is packed into `srmodels.bin` and flashed to the `4 MB` `model` partition at `0x310000` by [scripts/flash_speech_model.py](scripts/flash_speech_model.py). Requires **16 MB Flash** and **8 MB Octal PSRAM**.

### Adding a Pronunciation

If one speaker is often ignored, add how they say the command as a new row in `PHRASES[]`, then upload again:

```c
{SPEECH_LIGHT_ON, "JARVEES LIGHTS ON", "qnRVmS LiTS nN"},
```

The three fields are the command, a unique label, and the sounds. The sounds use ESP-SR's own alphabet, where upper and lower case mean different things:

| Letter | Sound | Letter | Sound | Letter | Sound |
|---|---|---|---|---|---|
| `q` | **j** in Jarvis | `m` | **ee** in see | `e` | **aw** in off |
| `n` | **ah** in on | `g` | **i** in sit | `b` | **oh** in go |
| `a` | **a** in cat | `c` | **u** in cup | `i` | **eye** in light |
| `d` | **ay** in day | | | | |

`R V W L T S Z N F B` sound as written. The full alphabet is in `managed_components/espressif__esp-sr/tool/multinet_g2p.py` after the first build.

Every label must be unique. Add only what you need, because each extra variant slightly raises the chance of false switching.

### Tuning (`src/speech_engine.c`)

| Setting | Value | What changing it does |
|---|---|---|
| `END_SILENCE_FRAMES` | `120` (1.2 s) | Higher allows longer pauses inside a command |
| `PREROLL_FRAMES` | `50` (0.5 s) | Higher keeps more sound from before speech is detected |
| `SUSTAIN_FACTOR` | `0.5` | Lower tolerates quieter sounds once a command has started |
| `AGC_MAX_GAIN` | `6.0` | Higher boosts quiet or distant voices, and other sounds too |

### Troubleshooting Missed Commands

1. Check microphone noise and voice level first:
   ```powershell
   .\.venv\Scripts\python.exe check_mic.py --port COM4
   ```
   Target background noise **below `-65 dBFS`** and voice **at least `25 dB` above noise**.
2. Inspect the serial monitor (`921600` baud):
   - At boot, verify `STATUS: SPEECH=OK RELAY_GPIO3=OFF BUF=PSRAM`. `SPEECH=ERR` means the `model` partition is missing or failed to load—re-run `pio run -t upload`.
   - For unrecognized speech (`>= 150 ms` or decoded text), the board prints:
     ```text
     VOICE_HEARD:ignored (peak=-25dBFS noise=-62dBFS heard="...")
     ```
     Use the `heard="..."` phoneme string to [add a pronunciation](#adding-a-pronunciation) for that speaker.
3. If only `READY` appears while you speak, your voice is too quiet to be detected. Move closer, then check the microphone wiring.
4. If the relay switches by itself, note the `conf` value on its `VOICE_CMD` line and remove the variants in `PHRASES[]` that you don't need.

---

## Audio Capture & Enhancement Architecture

### 1. ESP32-S3 Firmware Front-End (`src/main.c`)

- **48 kHz 3x Oversampling & 3:1 Decimation**: Clocks the INMP441 at its optimal `3.072 MHz` BCLK (`48 kHz`) for full 61 dBA SNR, applies a DC blocker (`0.9985` pole), `85 Hz` 2nd-order Butterworth high-pass filter, and a **6th-order Butterworth low-pass anti-aliasing cascade** (`6.8 kHz`, three biquad sections), then decimates 3:1 to `16 kHz`.
- **24-Bit Precision DSP**: Extracts full 24-bit signed samples (`raw >> 8`), runs a `1.0 s` filter-primed warmup at boot, applies `+12 dB` pre-gain (`4.0x`) *after* DC/rumble removal, uses soft-knee saturation above `0.85`, and quantizes to 16-bit PCM with TPDF dither.
- **UART-Silent PSRAM Recording**: Buffers the full 10-second capture (`160,000` samples = `320,000` bytes) in PSRAM/RAM while UART TX stays completely silent, preventing power-rail buzz during recording (falls back to direct streaming if allocation fails).
- **Signal Integrity & Power Stability**: Enables internal pull-down on `DOUT/SD` (`GPIO 6`), reduces `BCLK`/`WS` drive strength to `GPIO_DRIVE_CAP_0`, uses a 16-descriptor × 511-frame DMA ring (~170 ms at `48 kHz`), and keeps both CPU cores awake (`STEADY_CPU_LOAD = 1` idle hooks) to suppress `93.93 Hz` DMA-rate current pulsing.

### 2. UART Protocol (`921600` baud, `8N1`)

| Message | Direction | Meaning |
|---|---|---|
| `READY` | ESP32 → PC | Sent once per second while idle and listening for voice commands |
| `RECORD` | PC → ESP32 | Triggers a 10-second capture (voice commands pause during capture) |
| `RECORDING` | ESP32 → PC | PSRAM silent recording started |
| `PCMSTART` | ESP32 → PC | Immediately followed by `320,000` bytes of mono 16-bit LE PCM (`16 kHz`) |
| `PCMEND` | ESP32 → PC | End of PCM transfer |
| `PCMERROR` | ESP32 → PC | Capture or transfer error |
| `STATUS: ...` | ESP32 → PC | Boot status (`SPEECH`, `RELAY_GPIO3`, `BUF`) |
| `VOICE_CMD:LIGHT_ON` / `OFF` | ESP32 → PC | Relay switched, includes `relay`, `gpio`, `conf%`, `peak`, `noise` |
| `VOICE_HEARD:ignored` | ESP32 → PC | Speech heard without command match, includes `peak`, `noise`, `heard` |

### 3. Python Studio Restoration Pipeline (`audio_processing/`)

`process_samples()` runs a 10-stage enhancement chain (enabled automatically by both [record_audio.py](record_audio.py) and [process_audio.py](process_audio.py)):

1. **DC-Offset Removal** (`dc_offset.py`)
2. **I2S De-Clicker** (`restoration.py`) — local 20 ms MAD outlier detection repairs narrow digital glitches (`<= 5` samples) without touching plosives.
3. **4th-Order Butterworth Band-Limiting** (`biquad_filters.py`) — `85 Hz` high-pass and `6800 Hz` low-pass (with steady-state filter priming).
4. **DMA Buzz Remover** (`restoration.py`) — phase-locked folding at `DMA_BUZZ_PERIOD = 511` (`48000 / 511 = 93.93 Hz`) subtracts periodic ESP32 buffer buzz without notching voice frequencies (no-op when absent).
5. **Adaptive VAD & Noise Profiling** (`vad.py`, `noise_estimator.py`) — adaptive noise-floor threshold (or explicit `--silence-threshold-dbfs`) with confirmed non-speech profiling.
6. **Tonal Hum & USB EMI Notch Removal** (`restoration.py`) — detects and surgically notches up to 8 stationary narrowband tones (`50/60 Hz` harmonics, `62.5 Hz` UART burst multiples, `1 kHz` USB SOF whine, regulator tones).
7. **Broadband Denoising** — `auto` (default) uses **DeepFilterNet** (`neural_denoise.py`, `48 kHz` FFT-resampled, default limit `24 dB`) when installed and `48000 % sample_rate == 0`, otherwise falls back to **Studio OM-LSA / Decision-Directed** (`spectral_noise_reduction.py`, MCRA continuous noise tracking + perceptual oversubtraction + SPP weighting + musical-noise suppression, default limit `15 dB`). Also supports `wiener`, `spectral-gate`, and `none`.
8. **Smooth Downward Expander** (`gain_control.py`) — gently attenuates inter-word pauses without chopping consonant tails.
9. **Vocal Clarity EQ** (`biquad_filters.py`) — tailored for INMP441 (`-2.0 dB @ 220 Hz`, `+2.5 dB @ 2.8 kHz`, `-1.5 dB @ 5.3 kHz`).
10. **Speech Compressor/AGC & 3 ms Lookahead Limiter** (`gain_control.py`, `peak_limiter.py`) — SNR-safe leveling to `-17.5 dBFS` RMS (keeps background below `-44 dBFS`), 2.5:1 soft-knee compression above `-15 dBFS`, and peak limiting to `-1.0 dBFS`.

---

## Hardware Wiring

### INMP441 I2S MEMS Microphone

| INMP441 Pin | ESP32-S3 Pin | Notes |
|---|---|---|
| `SCK` / `BCLK` | `GPIO 4` | Keep wire short (`< 10 cm`) |
| `WS` / `LRCLK` | `GPIO 5` | Keep wire short (`< 10 cm`) |
| `SD` / `DOUT` | `GPIO 6` | Internal pull-down enabled in firmware |
| `L/R` | `GND` | **Must be wired to `GND`** (selects Left channel; never leave floating) |
| `VDD` | `3.3V` via `47–100 Ω` | Decouple with `0.1 µF` ceramic + `10 µF` near the mic |
| `GND` | `GND` | Twist loosely with `VDD` to minimize EMI loop area |

### Relay Module & External LED

> **Pin Conflict Warning**: `GPIO 4` is used by INMP441 `SCK / BCLK`. Connect **Relay `IN (S)` to `GPIO 3`**.

| From | To |
|---|---|
| Relay `VCC` (or `+`) | ESP32-S3 `5V` / `VIN` |
| Relay `GND` (or `-`) | ESP32-S3 `GND` |
| Relay `IN` (or `S`) | **ESP32-S3 `GPIO 3`** |
| Relay `COM` | ESP32-S3 `3V3` |
| Relay `NO` | `220 Ω` resistor → LED long leg (anode `+`) |
| LED short leg (cathode `-`) | ESP32-S3 `GND` |

Speak 5–15 cm from the microphone port, slightly off-axis to reduce breath pops.

---

## Project Structure

```text
ESP32S3_AI_VoiceNotes/
|-- CMakeLists.txt                     # ESP-IDF top-level project definition
|-- platformio.ini                     # PlatformIO config (16 MB flash, partitions, extra_scripts)
|-- partitions.csv                     # nvs (24K), phy_init (4K), factory (3M), model (4M @ 0x310000)
|-- dependencies.lock                  # Locked ESP-IDF component versions (esp-sr 2.6.2)
|-- scripts/
|   `-- flash_speech_model.py          # Pre-script: packs srmodels.bin and flashes to 0x310000
|-- src/
|   |-- CMakeLists.txt                 # Component registration & ESP-SR link requirement
|   |-- idf_component.yml              # espressif/esp-sr 2.6.2 dependency
|   |-- main.c                         # Dual-core I2S capture, front-end DSP, UART & GPIO 3 relay
|   `-- speech_engine.h / .c           # ESP-SR NS + VAD + 500 ms pre-roll + speech AGC + MultiNet7
|-- check_mic.py                       # Non-resetting live / offline WAV mic noise checker
|-- record_audio.py                    # Non-resetting serial recorder + auto studio enhancement
|-- process_audio.py                   # CLI launcher for audio_processing.process_audio
|-- requirements-audio.txt             # numpy>=1.26, matplotlib>=3.8, pyserial>=3.5
`-- audio_processing/
    |-- __init__.py                    # Exports ProcessingConfig, process_samples
    |-- __main__.py                    # Module entrypoint (`python -m audio_processing`)
    |-- analyze_audio.py               # Diagnostic report & spectrum plot CLI
    |-- process_audio.py               # Full enhancement CLI with all DSP flags
    |-- pipeline.py                    # End-to-end 10-stage ProcessingConfig pipeline
    |-- neural_denoise.py              # Optional offline DeepFilterNet (48 kHz) wrapper
    |-- restoration.py                 # I2S de-clicker, 93.93 Hz DMA buzz & EMI notch remover
    |-- spectral_noise_reduction.py    # Studio OM-LSA, Wiener, and soft spectral gate
    |-- biquad_filters.py              # Butterworth cascades, notches, & INMP441 clarity EQ
    |-- dc_offset.py                   # Mean DC removal
    |-- noise_estimator.py             # Confirmed non-speech noise profiling
    |-- gain_control.py                # Downward expander, speech compressor, & adaptive AGC
    |-- peak_limiter.py                # 3 ms lookahead peak limiter
    |-- vad.py                         # Adaptive energy-based VAD with hangover
    |-- diagnostics.py                 # Metrics, before/after SNR summary, & plots
    |-- wav_io.py                      # Mono 16-bit PCM WAV reader/writer
    `-- test_audio_processing.py       # 18 automated unit & SNR benchmark tests
```

*(Git-ignored local directories/files: `tools/` for `deep-filter.exe`, `managed_components/`, `.pio/`, `.venv/`, `.vscode/`, `.cache/`, `.clangd`, `compile_commands.json`, `kws_samples/`, `*.wav`, and `*.old`.)*

The `My Voice/` folder holds the voice samples used to tune the pronunciations. It is not needed to build or run the project.

---

## Setup, Build & Usage

**You need**: an ESP32-S3 board with 16 MB flash and 8 MB octal PSRAM (N16R8), [PlatformIO](https://platformio.org/install), and Python 3.10 or newer for the PC tools. The commands below are for Windows PowerShell; run them from the project folder.

### 1. Build & Upload ESP32-S3 Firmware

```powershell
pio run
pio run -t upload -p COM4
```

The first build downloads ESP-SR into `managed_components/` and takes several minutes; subsequent builds are fast because `board_build.esp-idf.overwrite_managed_components = no` is set. Always run `upload` (not app-only flash) the first time so `partitions.csv` and `srmodels.bin` are written. Close any open Serial Monitor before running Python serial tools.

### 2. Install Python Dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-audio.txt
```

### 3. Install the AI Denoiser (Optional, Recommended)

Download `deep-filter-0.5.6-x86_64-pc-windows-msvc.exe` from the [DeepFilterNet v0.5.6 release](https://github.com/Rikorose/DeepFilterNet/releases/tag/v0.5.6) and save it as `tools/deep-filter.exe`. You can also set the `DEEP_FILTER_EXE` environment variable or place `deep-filter` on `PATH`.

### 4. Check Microphone Noise Level

```powershell
.\.venv\Scripts\python.exe check_mic.py --port COM4
.\.venv\Scripts\python.exe check_mic.py --file recording.wav
```

### 5. Capture & Automatically Enhance a Voice Note

```powershell
.\.venv\Scripts\python.exe record_audio.py --port COM4
```

Opens the serial port with `DTR=False` and `RTS=False` so an active relay stays **ON** (falling back to an RTS reset only if `READY` is not seen within `3.5 s`). Saves raw audio to `recording.wav` and enhanced output to `processed.wav` with a before/after SNR report. Optional flags: `--output`, `--processed-output`, `--raw-only`.

### 6. Re-Process an Existing WAV File

```powershell
# Default: auto (DeepFilterNet AI if installed, otherwise studio)
.\.venv\Scripts\python.exe process_audio.py recording.wav

# Choose denoiser / strength
.\.venv\Scripts\python.exe process_audio.py recording.wav --noise-reduction ai --max-reduction-db 18
.\.venv\Scripts\python.exe process_audio.py recording.wav --noise-reduction studio
.\.venv\Scripts\python.exe process_audio.py recording.wav --noise-reduction wiener
.\.venv\Scripts\python.exe process_audio.py recording.wav --noise-reduction spectral-gate
```

Other flags: `--original-output`, `--processed-output`, `--gain-db`, `--high-pass-hz`, `--low-pass-hz`, `--ceiling-dbfs`, `--no-adaptive-gain`, `--no-declick`, `--no-buzz-removal`, `--no-hum-removal`, `--no-voice-eq`, `--no-expander`, `--silence-threshold-dbfs`, `--min-speech-ms`, `--hangover-ms`, `--analyze-only`.

### 7. Analyze & Plot Diagnostics

```powershell
.\.venv\Scripts\python.exe -m audio_processing.analyze_audio recording.wav --plot diagnostics_raw.png
.\.venv\Scripts\python.exe -m audio_processing.analyze_audio processed.wav --plot diagnostics_clean.png
```

Optional flags: `--speech-threshold-dbfs`, `--speech-start`, `--speech-end`.

### 8. Run Automated Tests

```powershell
.\.venv\Scripts\python.exe -m unittest -v audio_processing.test_audio_processing
```
