#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef enum
{
    KWS_CMD_NONE = 0,
    KWS_CMD_LIGHT_ON = 1,
    KWS_CMD_LIGHT_OFF = 2,
} kws_command_t;

typedef struct
{
    kws_command_t command;
    bool utterance_ended;
    uint32_t duration_ms;
    int16_t peak_dbfs;
    float prob_unknown;
    float prob_partial;
    float prob_light_on;
    float prob_light_off;
} kws_result_t;

bool kws_engine_init(void);
void kws_engine_reset_stream(void);

/*
   Feed 16 kHz mono 16-bit PCM samples into the streaming multi-window KWS engine.
   Computes incremental 10 ms Mel-FFT frames in a compact 32 KB static feature ring
   (zero dynamic heap failure risk) and evaluates multi-scale utterance windows.
*/
kws_result_t kws_engine_process_pcm16(const int16_t *samples, size_t count);
