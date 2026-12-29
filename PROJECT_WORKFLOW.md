# Project Workflow: From Start to End

This guide explains how the ESP32-S3 AI Voice Notes project works, one step at a time. Read it from top to bottom the first time. Setup commands and wiring are in [README.md](README.md).

**In one sentence:** the board listens to your voice, switches a light when it hears a Jarvis command, and can also record a 10-second voice note that your PC cleans.

| Part | What you will learn |
|---|---|
| [1. The big picture](#1-the-big-picture) | The two jobs the project does |
| [2. Start: power on](#2-start-power-on) | What happens before it can listen |
| [3. Middle, path A: voice command](#3-middle-path-a-voice-command) | From your voice to the light |
| [4. Inside the ML model](#4-inside-the-ml-model) | How MultiNet7 understands your words |
| [5. Middle, path B: voice note](#5-middle-path-b-voice-note) | From your voice to a WAV file |
| [6. Cleaning the recording](#6-cleaning-the-recording) | The 10 cleaning steps on the PC |
| [7. The free frameworks](#7-the-free-frameworks) | Which free tools we use, and for what |
| [8. End: how each job finishes](#8-end-how-each-job-finishes) | Where everything stops or repeats |
| [9. Which file does what](#9-which-file-does-what) | Where to look in the code |
| [10. Learn it step by step](#10-learn-it-step-by-step) | Small exercises in a good order |
| [11. Word list](#11-word-list) | Simple meanings of technical words |

---

## 1. The big picture

![The microphone sends sound to the ESP32-S3, which either switches the relay or records a voice note for the PC](docs/workflow/1-big-picture.svg)

| | Path A: voice command | Path B: voice note |
|---|---|---|
| **Starts when** | You say a Jarvis command | You run `record_audio.py` on the PC |
| **Works on** | The ESP32 only, no PC or internet needed | The ESP32 and the PC together |
| **Result** | The light goes on or off | `recording.wav` and `processed.wav` |

Only one path works at a time. While the board records a voice note, it ignores voice commands.

---

## 2. Start: power on

![Eight startup steps from power on to listening](docs/workflow/2-startup.svg)

1. **Power on.** The program starts at `app_main()` in `src/main.c`.
2. **Serial ready.** The USB connection to the PC is set to 921600 baud.
3. **Relay set OFF.** The light always starts off, even if it was on before.
4. **Microphone ready.** The board can now read sound from the INMP441.
5. **Memory reserved.** Space for one 10-second recording is set aside.
6. **Two workers start.** One captures sound on core 0. The other recognises speech on core 1. Because they are separate, slow recognition doesn't stop the capture.
7. **Speech model loads.** The board prints `STATUS: SPEECH=OK`. If it prints `SPEECH=ERR`, upload the firmware again.
8. **Listening.** The board prints `READY` once per second.

---

## 3. Middle, path A: voice command

![Flowchart of a voice command, from the microphone to the relay](docs/workflow/3-voice-command.svg)

| Step | What happens | Why |
|---|---|---|
| 1. Listen | The microphone gives 48,000 sound values per second | High quality input |
| 2. Clean | Low rumble and high hiss are removed, then the sound is made 4 times louder | Only the voice range is useful |
| 3. Make smaller | 48,000 values become 16,000 | The speech model needs 16,000 |
| 4. Reduce noise | Steady background noise is lowered | Makes words clearer |
| 5. Is it speech? | The board waits for 30 ms of real speech | Silence is not sent to the model |
| 6. Boost | A quiet voice is raised, up to 6 times | Soft voices can still work |
| 7. Compare | The sounds are compared with 64 pronunciations | People say "Jarvis" differently |
| 8. Is it a match? | The answer is ON, OFF or no match | Decides what to do |
| 9. Listen again | The board gets ready for the next command | It never stops listening |

The board always remembers the last half second. That is why the "Jar" in "Jarvis" is not lost while step 5 is still checking.

### Example: you say "Jarvis lights on"

| Moment | What happens |
|---|---|
| Before you speak | The board prints `READY` and waits |
| You start "Jarvis" | Speech is found, and the saved half second is added in front |
| You say "lights on" | The model compares the sounds as you speak |
| The words match | The relay switches and the light goes **on** |
| Right after | The monitor prints a line like the one below |

```text
VOICE_CMD:LIGHT_ON (relay=ON gpio=3 conf=95% peak=-25dBFS noise=-62dBFS)
```

`conf` is how sure the model is, `peak` is how loud you were, and `noise` is the background level.

If nothing matches, you see `VOICE_HEARD:ignored` and the light does not change.

---

## 4. Inside the ML model

This part explains steps 7 and 8 of the voice command. ML means machine learning: a program that learned from many examples instead of following rules written by hand.

The model is **MultiNet7 (English)**. It is made by Espressif, the company that makes the ESP32, and comes inside their free ESP-SR framework. It runs on the board, so your voice never goes to the internet.

![How MultiNet7 turns sound into a command](docs/workflow/6-ml-model.svg)

| Step | What happens |
|---|---|
| 1. Clean speech | The model gets sound in small pieces of 32 ms (about 1/30 of a second) |
| 2. Sound picture | Each piece becomes a few numbers that say which tones are strong. This is called MFCC |
| 3. Neural network | It looks at those numbers and guesses which speech sounds you made, such as "J", "AR" or "V" |
| 4. Compare | The guessed sounds are compared with our list of 64 allowed pronunciations |
| 5. Answer | It gives the best match, ON or OFF, with a `conf` score. If nothing fits, the answer is "no match" |

### Example: how the model sees the two commands

The model doesn't read English spelling. It uses one letter for each sound:

| You say | Jarvis | lights | on / off |
|---|---|---|---|
| Jarvis lights on | `qnRVgS` | `LiTS` | `nN` |
| Jarvis lights off | `qnRVgS` | `LiTS` | `eF` |

Here `q` is the "J" sound, `i` is the "eye" sound, and `n` is the "ah" sound. Only the last word is different, so say **on** and **off** clearly.

### Did we train the model?

**No.** Espressif already trained it, and we use it as it is.

| Question | Answer |
|---|---|
| What did our voice recordings do? | They showed how you say "Jarvis", so we could add matching pronunciations to the list |
| Does it learn while I use it? | No. It stays the same until you upload new firmware |
| How do I add a new way of saying it? | Add a line to `PHRASES` in `src/speech_engine.c`, then build and upload |
| Where is the model kept? | In the board's flash memory, in the `model` area of `partitions.csv`. The file is about 2.7 MB |
| Can I see inside it? | Only partly. Espressif gives the finished model, but its guide doesn't explain every layer |

### Which parts are AI and which are not?

| Part | AI? | Where it runs |
|---|---|---|
| MultiNet7: recognises the command | **Yes** | ESP32-S3 |
| DeepFilterNet: cleans the voice note | **Yes** | PC |
| Noise reduction before MultiNet7 | No, normal sound maths | ESP32-S3 |
| "Is it speech?" check (WebRTC VAD) | No, normal sound maths | ESP32-S3 |
| Relay, recording and serial messages | No, normal code | ESP32-S3 |

---

## 5. Middle, path B: voice note

You start this path from the PC:

```powershell
.\.venv\Scripts\python.exe record_audio.py --port COM4
```

![Messages exchanged between the PC and the ESP32 during a recording](docs/workflow/4-recording.svg)

1. The PC waits until the board says `READY`.
2. The PC sends `RECORD`.
3. The board answers `RECORDING`, and the PC shows **SPEAK NOW**.
4. The board records for 10 seconds into its own memory. It sends nothing during this time, because serial traffic can add buzz to the sound.
5. The board sends `PCMSTART`, which means the sound comes next.
6. The board sends the sound: 16,000 values × 10 seconds × 2 bytes = **320,000 bytes**.
7. The board sends `PCMEND`, then starts listening for commands again.
8. The PC saves `recording.wav`, cleans it, and saves `processed.wav`.

If something goes wrong, the board sends `PCMERROR` and the PC shows an error.

---

## 6. Cleaning the recording

This part runs only on the PC. `recording.wav` goes in and `processed.wav` comes out.

![Ten cleaning steps from recording.wav to processed.wav](docs/workflow/5-cleanup.svg)

| Step | In simple words |
|---|---|
| 1. Centre the wave | Moves the sound wave back to the middle |
| 2. Repair clicks | Fixes tiny electrical glitches |
| 3. Cut the edges | Keeps only 85 to 6800 Hz, where the voice is |
| 4. Remove buzz | Removes a repeating buzz made by the ESP32 itself |
| 5. Find the speech | Marks which parts are voice and which are silence |
| 6. Remove hum tones | Removes steady tones from mains power and USB |
| 7. Remove noise | Uses the DeepFilterNet AI if installed, otherwise the built-in `studio` filter |
| 8. Quiet the pauses | Lowers the sound between words |
| 9. Make the voice clearer | Less boxy sound, clearer consonants |
| 10. Set the volume | Makes the voice even and prevents distortion |

### The AI in step 7: DeepFilterNet

DeepFilterNet is a second ML model. It doesn't understand words. It only separates voice from noise.

1. The recording is changed from 16,000 to 48,000 samples per second, because DeepFilterNet needs that.
2. The AI first lowers the noise in each group of tones.
3. Then it repairs the fine detail of the voice.
4. The result is changed back to 16,000 samples per second.

It runs on your PC without internet, from `tools/deep-filter.exe`. If that file is missing, the project uses its own `studio` filter, which is normal sound maths and not AI.

---

## 7. The free frameworks

A framework or library is ready-made code that other people wrote, so we don't have to write everything ourselves. You don't pay for any of these.

![Free frameworks on the ESP32-S3 and on the PC](docs/workflow/7-free-frameworks.svg)

### On the ESP32-S3

| Name | What it does in this project | Licence |
|---|---|---|
| [ESP-SR](https://github.com/espressif/esp-sr) | Gives us MultiNet7, noise reduction and the speech check | Espressif MIT: free, but only on Espressif chips |
| [ESP-IDF](https://github.com/espressif/esp-idf) 6.1 | Controls the microphone, relay pin, serial port and memory | Apache 2.0 |
| [FreeRTOS](https://www.freertos.org/) (inside ESP-IDF) | Runs capture and recognition at the same time | MIT |

### On the PC

| Name | What it does in this project | Licence |
|---|---|---|
| [PlatformIO](https://platformio.org/) | Builds the firmware and uploads it to the board | Apache 2.0 |
| [Python](https://www.python.org/) | Runs the recording and cleaning scripts | Python licence (free) |
| [pySerial](https://pypi.org/project/pyserial/) | Sends and receives messages over USB | BSD |
| [NumPy](https://numpy.org/) | Does the fast sound maths in the cleaning steps | BSD |
| [Matplotlib](https://matplotlib.org/) | Draws a graph of a recording, only when you ask for it | Matplotlib licence (free) |
| [DeepFilterNet](https://github.com/Rikorose/DeepFilterNet) | The AI that removes noise from voice notes | MIT or Apache 2.0 |

**What the licences mean in simple words:** MIT, BSD and Apache 2.0 let you use, change and even sell your project for free. If you share it, keep the original licence text with it. The one special rule is ESP-SR, which you may use only on Espressif chips such as your ESP32-S3.

---

## 8. End: how each job finishes

| Job | How it ends | What you have at the end |
|---|---|---|
| Voice command | The relay switches and the board listens again | The light is on or off |
| Unknown speech | The board prints `VOICE_HEARD:ignored` and listens again | Nothing changes |
| Voice note | The PC prints a before/after report and the script closes | `recording.wav` and `processed.wav` |
| The whole project | It has no end of its own. It repeats until you remove the power | At the next power on, the light starts off |

---

## 9. Which file does what

| Stage | File | Job |
|---|---|---|
| Start, capture, relay, recording | `src/main.c` | The main program on the board |
| Recognising commands | `src/speech_engine.c` | Finds speech and matches the pronunciations |
| Speech model upload | `scripts/flash_speech_model.py` | Puts the speech model on the board |
| Memory layout | `partitions.csv` | Divides the flash into program and model areas |
| Recording from the PC | `record_audio.py` | Asks for a recording and saves it |
| Cleaning | `audio_processing/pipeline.py` | Runs the 10 cleaning steps in order |
| Cleaning an old file again | `process_audio.py` | Cleans a WAV file you already have |
| Checking the microphone | `check_mic.py` | Tells you if the sound is good enough |

---

## 10. Learn it step by step

Do these in order. Each one shows you a single part of the workflow.

- [ ] **See the start.** Open the monitor and press the reset button. Find `SPEECH=OK` and `READY`.
- [ ] **See path A.** Say "Jarvis lights on". Find the `VOICE_CMD` line.
- [ ] **See a "no match".** Say "hello, how are you". Look for a `VOICE_HEARD:ignored` line.
- [ ] **Check the sound.** Close the monitor and run `check_mic.py`. Compare a near voice with a far voice.
- [ ] **See path B.** Run `record_audio.py`, then listen to `recording.wav` and `processed.wav`.
- [ ] **Read the main program.** Open `src/main.c`, find `app_main()`, and match it with [part 2](#2-start-power-on).
- [ ] **Read the recogniser.** Open `src/speech_engine.c`, find `process_10ms_frame()`, and match it with [part 3](#3-middle-path-a-voice-command).
- [ ] **See what the model knows.** In the same file, find `PHRASES` and compare it with [part 4](#4-inside-the-ml-model).
- [ ] **Read the cleaner.** Open `audio_processing/pipeline.py`. Its comments are numbered, so you can follow the steps from [part 6](#6-cleaning-the-recording). The buzz step is marked 3b there.

Only one program can use the serial port at a time, so always close the monitor before you run a Python tool or upload.

---

## 11. Word list

| Word | Simple meaning |
|---|---|
| **Core** | One of the two processors inside the ESP32-S3 |
| **Sample** | One sound measurement; 16,000 samples make 1 second here |
| **Hz** | Times per second; low Hz is a deep sound, high Hz is a sharp sound |
| **dBFS** | Loudness where 0 is the maximum, so -20 is louder than -60 |
| **Relay** | A switch that the ESP32 controls electrically |
| **GPIO** | A pin on the board; GPIO 3 controls the relay |
| **Serial / UART** | The message line between the board and the PC over USB |
| **Baud** | The speed of the serial line |
| **PCM** | Plain sound numbers without compression |
| **PSRAM** | Extra memory on the board that holds the recording |
| **Flash** | Memory that keeps the program when the power is off |
| **ML model** | A program that learned from many examples, not from written rules |
| **Neural network** | The type of ML model used here; many small calculations in layers |
| **Training** | Teaching a model with examples; Espressif did this for us |
| **Phoneme** | One speech sound, such as "J" or "ee" |
| **MFCC** | Numbers that describe which tones are strong in a piece of sound |
| **MultiNet7** | Espressif's speech model that recognises the commands |
| **Framework / library** | Ready-made code that we use in our project |
| **Licence** | The rules for using someone else's code |
| **Firmware** | The program that runs on the ESP32 |
