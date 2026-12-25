from __future__ import annotations

import argparse
from pathlib import Path
import time
import wave

import serial
from serial.tools import list_ports

# ---------------------------------------------------------
# SERIAL CONFIGURATION
# ---------------------------------------------------------

SERIAL_PORT = "COM4"
BAUD_RATE = 921600  # must match UART_BAUD_RATE in src/main.c

# ---------------------------------------------------------
# AUDIO CONFIGURATION
# ---------------------------------------------------------

SAMPLE_RATE = 16000
CHANNELS = 1
SAMPLE_WIDTH = 2
DURATION_SECONDS = 10

TOTAL_BYTES = (
    SAMPLE_RATE
    * CHANNELS
    * SAMPLE_WIDTH
    * DURATION_SECONDS
)

OUTPUT_FILE = Path(__file__).parent / "recording.wav"
PROCESSED_FILE = Path(__file__).parent / "processed.wav"


# ---------------------------------------------------------
# SERIAL HELPERS
# ---------------------------------------------------------

def available_ports_summary() -> str:
    ports = list(list_ports.comports())
    if not ports:
        return "none detected"
    return ", ".join(f"{p.device} ({p.description})" for p in ports)


def open_esp32_serial(port: str, baud_rate: int = BAUD_RATE) -> serial.Serial:
    """Open the serial port without toggling DTR/RTS so an active relay stays on."""
    ser = serial.Serial()
    ser.port = port
    ser.baudrate = baud_rate
    ser.timeout = 0.25
    ser.write_timeout = 10
    ser.dtr = False
    ser.rts = False
    ser.open()
    return ser


def wait_until_esp32_ready(ser: serial.Serial) -> None:
    """Sync with a running ESP32 without resetting it; reset only if unresponsive."""
    ser.reset_input_buffer()
    try:
        wait_for_message(ser, (b"READY",), timeout_s=3.5)
        return
    except TimeoutError:
        pass

    # Fallback: pulse RTS reset if the board was unresponsive on first attach.
    ser.dtr = False
    ser.rts = True
    time.sleep(0.1)
    ser.rts = False
    time.sleep(1.5)
    ser.reset_input_buffer()
    wait_for_message(ser, (b"READY",), timeout_s=15.0)


def wait_for_message(ser: serial.Serial, expected_messages: tuple[bytes, ...], timeout_s: float = 15.0) -> bytes:
    deadline = time.monotonic() + timeout_s

    while True:
        if time.monotonic() >= deadline:
            names = " or ".join(msg.decode(errors="replace") for msg in expected_messages)
            raise TimeoutError(
                f"Timed out waiting for {names}. "
                "Check that the firmware is uploaded and the serial port is correct."
            )

        line = ser.readline()
        if not line:
            continue

        line = line.strip()

        if b"PCMERROR" in line:
            raise RuntimeError("ESP32 reported an audio capture error (PCMERROR).")

        for expected in expected_messages:
            if expected in line:
                return expected

        print("ESP32:", line.decode(errors="replace"))


def wait_during_quiet_recording(ser: serial.Serial, duration_seconds: int) -> None:
    """Display a live recording countdown while ESP32 captures in UART-silent mode."""
    print("\n>>> SPEAK NOW! Recording in quiet mode (leave ~0.5-1s brief pause for best noise profile) <<<")
    start_time = time.monotonic()
    deadline = start_time + duration_seconds + 10.0
    bar_width = 25

    while True:
        if time.monotonic() >= deadline:
            raise TimeoutError("Timed out waiting for PCMSTART after quiet capture.")

        elapsed = min(float(duration_seconds), time.monotonic() - start_time)
        ratio = elapsed / max(1.0, float(duration_seconds))
        filled = int(round(ratio * bar_width))
        bar = "#" * filled + "-" * (bar_width - filled)
        print(
            f"\rRecording: [{bar}] {elapsed:4.1f}s / {duration_seconds:.1f}s",
            end="",
            flush=True,
        )

        if ser.in_waiting > 0:
            line = ser.readline().strip()
            if b"PCMERROR" in line:
                print()
                raise RuntimeError("ESP32 reported an audio capture error (PCMERROR).")
            if b"PCMSTART" in line:
                full_bar = "#" * bar_width
                print(f"\rRecording: [{full_bar}] {duration_seconds:4.1f}s / {duration_seconds:.1f}s")
                return
        else:
            time.sleep(0.05)


# ---------------------------------------------------------
# RECEIVE AUDIO DATA
# ---------------------------------------------------------

def receive_audio(ser: serial.Serial) -> bytearray:
    audio_data = bytearray()
    print("Transferring captured PCM audio from ESP32...")

    deadline = time.monotonic() + DURATION_SECONDS + 15.0

    while len(audio_data) < TOTAL_BYTES:
        if time.monotonic() >= deadline:
            raise TimeoutError("Audio reception timed out before all bytes arrived.")

        remaining = TOTAL_BYTES - len(audio_data)
        chunk = ser.read(min(4096, remaining))

        if not chunk:
            continue

        audio_data.extend(chunk)
        progress = (len(audio_data) / TOTAL_BYTES) * 100.0
        print(f"\rTransfer progress: {progress:5.1f}%", end="", flush=True)

    print("\nAudio data received.")
    return audio_data


def capture_take(ser: serial.Serial) -> bytearray:
    """Trigger one 10-second UART-silent capture on the ESP32 and return raw PCM16 bytes."""
    ser.reset_input_buffer()
    ser.write(b"RECORD\n")
    ser.flush()

    marker = wait_for_message(ser, (b"RECORDING", b"PCMSTART"), timeout_s=15.0)
    if marker == b"RECORDING":
        wait_during_quiet_recording(ser, DURATION_SECONDS)
    else:
        print("Recording stream started (legacy streaming mode)...")

    audio_data = receive_audio(ser)
    wait_for_message(ser, (b"PCMEND",), timeout_s=10.0)
    return audio_data


# ---------------------------------------------------------
# SAVE WAV FILE
# ---------------------------------------------------------

def save_wav(audio_data: bytes | bytearray, output_path: Path = OUTPUT_FILE) -> None:
    with wave.open(str(output_path), "wb") as wav:
        wav.setnchannels(CHANNELS)
        wav.setsampwidth(SAMPLE_WIDTH)
        wav.setframerate(SAMPLE_RATE)
        wav.writeframes(audio_data)

    print("\nRaw WAV file created successfully!")
    print(f"Location: {output_path}")
    print(f"File size: {output_path.stat().st_size} bytes")


def enhance_saved_recording(raw_path: Path, processed_path: Path) -> None:
    """Run the studio voice-note enhancement pipeline automatically."""
    from audio_processing.diagnostics import analyze, print_comparison_report
    from audio_processing.pipeline import ProcessingConfig, process_samples
    from audio_processing.wav_io import read_mono_pcm16, write_mono_pcm16

    print("\nRunning Studio Voice-Note Enhancement Pipeline...")
    sample_rate, samples = read_mono_pcm16(raw_path)
    before_report = analyze(samples, sample_rate)

    config = ProcessingConfig()  # Defaults to AI denoising (or studio if not installed) + voice clarity EQ + smart AGC
    processed = process_samples(samples, sample_rate, config)
    write_mono_pcm16(processed_path, sample_rate, processed)

    after_report = analyze(processed, sample_rate)
    print_comparison_report(before_report, after_report)
    print(f"\nEnhanced studio voice note saved to: {processed_path}")


# ---------------------------------------------------------
# MAIN PROGRAM
# ---------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Capture and enhance an ESP32-S3 voice note")
    parser.add_argument("--port", default=SERIAL_PORT, help=f"Serial port (default: {SERIAL_PORT})")
    parser.add_argument("--output", type=Path, default=OUTPUT_FILE, help="Raw WAV output path")
    parser.add_argument("--processed-output", type=Path, default=PROCESSED_FILE, help="Enhanced WAV output path")
    parser.add_argument("--raw-only", action="store_true", help="Skip automatic studio audio enhancement")
    args = parser.parse_args()

    print("ESP32-S3 AI Voice Notes Recorder")
    print("--------------------------------")
    print(f"Serial port: {args.port}")
    print(f"Baud rate: {BAUD_RATE}")
    print(f"Recording duration: {DURATION_SECONDS} seconds")
    print(f"Expected audio size: {TOTAL_BYTES} bytes")

    try:
        with open_esp32_serial(args.port, BAUD_RATE) as ser:
            print("\nConnected to ESP32-S3 (relay state preserved).")
            print("Waiting for ESP32 readiness...")
            wait_until_esp32_ready(ser)
            print("ESP32 is ready.")

            print("Warming up microphone (1.0 s)...")
            audio_data = capture_take(ser)
            print("Transmission completed without sample drops.")

            save_wav(audio_data, args.output)

            if not args.raw_only:
                enhance_saved_recording(args.output, args.processed_output)

    except serial.SerialException as error:
        print(f"\nSerial error: {error}")
        print(f"Detected serial ports: {available_ports_summary()}")

    except (TimeoutError, RuntimeError) as error:
        print(f"\nRecording error: {error}")


if __name__ == "__main__":
    main()
