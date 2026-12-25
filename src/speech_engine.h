#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/*
   Speaker-independent command recognition using Espressif ESP-SR MultiNet7
   (English). No voice training is needed. To change what can be said, edit the
   phrase table in speech_engine.c.
*/

typedef enum {
  SPEECH_NONE = 0,      /* Nothing to report yet. */
  SPEECH_LIGHT_ON = 1,  /* "Jarvis lights on" */
  SPEECH_LIGHT_OFF = 2, /* "Jarvis lights off" */
  SPEECH_NO_MATCH = 3,  /* Spoken utterance ended without matching a command. */
} speech_event_t;

typedef struct {
  speech_event_t event;
  float probability;
  int peak_dbfs;  /* Loudest raw mic sample in the utterance. */
  int noise_dbfs; /* Tracked background noise floor (RMS dBFS). */
  char heard[64]; /* Decoded phonemes from MultiNet7 (may be empty). */
} speech_result_t;

/* Loads the model from the "model" flash partition into PSRAM. Call this from
 * the task that will also call speech_engine_process(). */
bool speech_engine_init(void);

/* Safe to call from any task; takes effect at the next process call. */
void speech_engine_request_reset(void);

/* Feed 16 kHz mono 16-bit PCM. */
speech_result_t speech_engine_process(const int16_t *samples, size_t count);
