#include "speech_engine.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "esp_heap_caps.h"
#include "esp_mn_iface.h"
#include "esp_mn_models.h"
#include "esp_mn_speech_commands.h"
#include "esp_ns.h"
#include "esp_partition.h"
#include "esp_vad.h"
#include "model_path.h"

#define MODEL_PARTITION "model"
#define SPEECH_SAMPLE_RATE 16000
#define SPEECH_FRAME_MS 10
#define SPEECH_FRAME_SAMPLES 160 /* 10 ms at 16 kHz (required by esp_ns & esp_vad) */
#define LISTEN_WINDOW_MS 6000

/* VAD-gated pre-roll and end-of-utterance framing (in 10 ms frames). */
#define PREROLL_FRAMES 50            /* 500 ms pre-roll preserves initial "Jarvis" onset */
#define ONSET_CONFIRM_FRAMES 3       /* 30 ms confirmed voice starts MultiNet window */
#define SUSTAIN_FACTOR 0.5f          /* Once listening, softer speech still counts as speech */
#define END_SILENCE_FRAMES 120       /* 1200 ms: slow speech has weak sounds that count as silence */
#define POST_CMD_COOLDOWN_FRAMES 25  /* 250 ms echo guard after a recognized command */
#define MIN_REPORT_SPEECH_FRAMES 15  /* 150 ms minimum speech to log VOICE_HEARD:ignored */

/* Speech-gated automatic gain: normalize active speech without boosting silence. */
#define AGC_TARGET_PEAK 11600.0f
#define AGC_MAX_GAIN 6.0f
#define AGC_NOISE_CEILING_RMS 260.0f /* Never boost background noise above ~-42 dBFS */
#define AGC_SPEECH_RELEASE 0.993f    /* ~6 dB/s release only on confirmed speech frames */
#define AGC_CLIP_GUARD_PEAK 28000.0f

/*
   Phonemes use the ESP-SR MultiNet7 English alphabet (tool/multinet_g2p.py):
     q=JH(j)  n=AA(ah/on)  R=R  V=V  W=W  g=IH(ih)  c=AH(uh)  e=AO(aw/off)
     m=IY(ee)  b=OW(oh)  a=AE(cat)  B=B
     L=L  i=AY(eye)  T=T  S=S  Z=Z  N=N  F=F
   Multiple accent and connected-speech variants map to each command ID.
   Every text key must be unique.
*/
static const struct {
  speech_event_t event;
  const char *text;
  const char *phonemes;
} PHRASES[] = {
    /* "Jarvis lights on" variants */
    {SPEECH_LIGHT_ON, "JARVIS LIGHTS ON", "qnRVgS LiTS nN"},
    {SPEECH_LIGHT_ON, "JARVIS LIGHTS AWN", "qnRVgS LiTS eN"},
    {SPEECH_LIGHT_ON, "JAAVIS LIGHTS ON", "qnVgS LiTS nN"},
    {SPEECH_LIGHT_ON, "JAAVIS LIGHTS AWN", "qnVgS LiTS eN"},
    {SPEECH_LIGHT_ON, "JARWIS LIGHTS ON", "qnRWgS LiTS nN"},
    {SPEECH_LIGHT_ON, "JAAWIS LIGHTS ON", "qnWgS LiTS nN"},
    {SPEECH_LIGHT_ON, "JARVIS LIGHT ON", "qnRVgS LiT nN"},
    {SPEECH_LIGHT_ON, "JAAVIS LIGHT ON", "qnVgS LiT nN"},
    /* Measured from "My Voice": "Jar-vees", soft or dropped V */
    {SPEECH_LIGHT_ON, "JARVEES LIGHTS ON", "qnRVmS LiTS nN"},
    {SPEECH_LIGHT_ON, "JARVEES LIGHTS AWN", "qnRVmS LiTS eN"},
    {SPEECH_LIGHT_ON, "JAAVEES LIGHTS ON", "qnVmS LiTS nN"},
    {SPEECH_LIGHT_ON, "JAAVEES LIGHTS AWN", "qnVmS LiTS eN"},
    {SPEECH_LIGHT_ON, "JAREES LIGHTS ON", "qnRmS LiTS nN"},
    {SPEECH_LIGHT_ON, "JAREES LIGHTS AWN", "qnRmS LiTS eN"},
    {SPEECH_LIGHT_ON, "JARVIS LIGHTS OWN", "qnRVgS LiTS bN"},
    {SPEECH_LIGHT_ON, "JARVEES LIGHTS OWN", "qnRVmS LiTS bN"},
    /* Measured from "My Voice": lighter first vowel ("Jah/Jaa") */
    {SPEECH_LIGHT_ON, "JURVIS LIGHTS ON", "qcRVgS LiTS nN"},
    {SPEECH_LIGHT_ON, "JURVIS LIGHTS AWN", "qcRVgS LiTS eN"},
    {SPEECH_LIGHT_ON, "JARRVIS LIGHTS ON", "qaRVgS LiTS nN"},
    {SPEECH_LIGHT_ON, "JARRVIS LIGHTS AWN", "qaRVgS LiTS eN"},
    {SPEECH_LIGHT_ON, "JARVEES LIGHTS UN", "qnRVmS LiTS cN"},
    /* Measured from "My Voice": quick "light on/off", "Jar-veez", "Jar-bees" */
    {SPEECH_LIGHT_ON, "JARVEES LIGHT ON", "qnRVmS LiT nN"},
    {SPEECH_LIGHT_ON, "JARVEES LIGHT AWN", "qnRVmS LiT eN"},
    {SPEECH_LIGHT_ON, "JAAVEES LIGHT ON", "qnVmS LiT nN"},
    {SPEECH_LIGHT_ON, "JARVIS LIGHT AWN", "qnRVgS LiT eN"},
    {SPEECH_LIGHT_ON, "JAAVEEZ LIGHTS ON", "qnVmZ LiTS nN"},
    {SPEECH_LIGHT_ON, "JAABEES LIGHTS ON", "qnBmS LiTS nN"},
    /* Measured from the sorted "Jarvis lights on" recordings */
    {SPEECH_LIGHT_ON, "JAAVEES LIGHTS ANN", "qaVmS LiTS nN"},
    {SPEECH_LIGHT_ON, "JAAVEES LIGHTS AUN", "qaVmS LiTS eN"},
    {SPEECH_LIGHT_ON, "JAAVEES LAITS ANN", "qaVmS LdTS nN"},
    {SPEECH_LIGHT_ON, "JAAVEES LAITS ON", "qnVmS LdTS nN"},
    {SPEECH_LIGHT_ON, "JARRVIS LIGHTS OWN", "qaRVgS LiTS bN"},
    /* "Jarvis lights off" variants */
    {SPEECH_LIGHT_OFF, "JARVIS LIGHTS OFF", "qnRVgS LiTS eF"},
    {SPEECH_LIGHT_OFF, "JARVIS LIGHTS AHF", "qnRVgS LiTS nF"},
    {SPEECH_LIGHT_OFF, "JAAVIS LIGHTS OFF", "qnVgS LiTS eF"},
    {SPEECH_LIGHT_OFF, "JARWIS LIGHTS OFF", "qnRWgS LiTS eF"},
    {SPEECH_LIGHT_OFF, "JAAWIS LIGHTS OFF", "qnWgS LiTS eF"},
    {SPEECH_LIGHT_OFF, "JARVIS LIGHT OFF", "qnRVgS LiT eF"},
    {SPEECH_LIGHT_OFF, "JAAVIS LIGHT OFF", "qnVgS LiT eF"},
    /* Measured from "My Voice": as above, plus "off" said close to "ohf" */
    {SPEECH_LIGHT_OFF, "JARVEES LIGHTS OFF", "qnRVmS LiTS eF"},
    {SPEECH_LIGHT_OFF, "JARVEES LIGHTS OHF", "qnRVmS LiTS bF"},
    {SPEECH_LIGHT_OFF, "JAAVEES LIGHTS OFF", "qnVmS LiTS eF"},
    {SPEECH_LIGHT_OFF, "JAAVEES LIGHTS OHF", "qnVmS LiTS bF"},
    {SPEECH_LIGHT_OFF, "JAREES LIGHTS OFF", "qnRmS LiTS eF"},
    {SPEECH_LIGHT_OFF, "JAREES LIGHTS OHF", "qnRmS LiTS bF"},
    {SPEECH_LIGHT_OFF, "JARVIS LIGHTS OHF", "qnRVgS LiTS bF"},
    {SPEECH_LIGHT_OFF, "JAAVIS LIGHTS OHF", "qnVgS LiTS bF"},
    /* Measured from "My Voice": lighter first vowel ("Jah/Jaa") */
    {SPEECH_LIGHT_OFF, "JURVIS LIGHTS OFF", "qcRVgS LiTS eF"},
    {SPEECH_LIGHT_OFF, "JURVIS LIGHTS OHF", "qcRVgS LiTS bF"},
    {SPEECH_LIGHT_OFF, "JARRVIS LIGHTS OFF", "qaRVgS LiTS eF"},
    {SPEECH_LIGHT_OFF, "JARRVIS LIGHTS OHF", "qaRVgS LiTS bF"},
    {SPEECH_LIGHT_OFF, "JARVEES LIGHTS UF", "qnRVmS LiTS cF"},
    /* Measured from "My Voice": quick "light on/off", "Jar-veez", "Jar-bees" */
    {SPEECH_LIGHT_OFF, "JARVEES LIGHT OFF", "qnRVmS LiT eF"},
    {SPEECH_LIGHT_OFF, "JARVEES LIGHT OHF", "qnRVmS LiT bF"},
    {SPEECH_LIGHT_OFF, "JAAVEES LIGHT OFF", "qnVmS LiT eF"},
    {SPEECH_LIGHT_OFF, "JARVIS LIGHT OHF", "qnRVgS LiT bF"},
    {SPEECH_LIGHT_OFF, "JAAVEEZ LIGHTS OFF", "qnVmZ LiTS eF"},
    {SPEECH_LIGHT_OFF, "JAABEES LIGHTS OFF", "qnBmS LiTS eF"},
    /* Measured from the sorted "Jarvis lights off" recordings */
    {SPEECH_LIGHT_OFF, "JAHVEES LIGHTS OFF", "qaVmS LiTS eF"},
    {SPEECH_LIGHT_OFF, "JAHVEES LIGHTS OHF", "qaVmS LiTS bF"},
    {SPEECH_LIGHT_OFF, "JAHVEES LIGHTS OV", "qaVmS LiTS eV"},
    {SPEECH_LIGHT_OFF, "JARVEES LIGHTS OV", "qnRVmS LiTS eV"},
    {SPEECH_LIGHT_OFF, "JAAVEES LIGHTS OV", "qnVmS LiTS eV"},
    {SPEECH_LIGHT_OFF, "JARRVIS LIGHTS OV", "qaRVgS LiTS eV"},
};

static const esp_mn_iface_t *multinet = NULL;
static model_iface_data_t *model = NULL;
static ns_handle_t ns_inst = NULL;
static vad_handle_t vad_inst = NULL;

static int16_t in_frame[SPEECH_FRAME_SAMPLES];
static size_t in_frame_fill = 0;

static int16_t *mn_chunk = NULL;
static size_t chunk_samples = 0;
static size_t mn_fill = 0;

static int16_t *preroll_buf = NULL; /* PREROLL_FRAMES * SPEECH_FRAME_SAMPLES */
static size_t preroll_head = 0;
static size_t preroll_count = 0;

static volatile bool reset_requested = false;

static bool listening = false;
static int onset_streak = 0;
static int silence_streak = 0;
static int speech_frame_count = 0;
static int cooldown_frames = 0;

static float noise_rms_ema = 50.0f;
static bool noise_seeded = false;
static float agc_envelope = 0.0f;
static float agc_gain = 1.0f;
static float agc_target_gain = 1.0f;

static int window_peak = 0;
static float window_noise_rms = 50.0f;

static int to_dbfs(float amplitude) {
  return (int)lrintf(20.0f * log10f(fmaxf(amplitude, 1.0f) / 32768.0f));
}

static void trim_copy(char *dst, size_t dst_size, const char *src) {
  if (dst_size == 0) {
    return;
  }
  if (src == NULL) {
    dst[0] = '\0';
    return;
  }
  while (*src == ' ') {
    src++;
  }
  strlcpy(dst, src, dst_size);
  size_t len = strlen(dst);
  while (len > 0 && dst[len - 1] == ' ') {
    dst[--len] = '\0';
  }
}

static void finish_utterance(bool enter_cooldown) {
  listening = false;
  mn_fill = 0;
  preroll_head = 0;
  preroll_count = 0;
  onset_streak = 0;
  silence_streak = 0;
  speech_frame_count = 0;
  window_peak = 0;
  if (enter_cooldown) {
    cooldown_frames = POST_CMD_COOLDOWN_FRAMES;
  }
  if (multinet != NULL && model != NULL) {
    multinet->clean(model);
  }
}

static void reset_stream_state(void) {
  in_frame_fill = 0;
  cooldown_frames = 0;
  finish_utterance(false);
}

/* Reading an erased partition as a model would crash, so check it first. */
static bool model_is_flashed(void) {
  const esp_partition_t *partition = esp_partition_find_first(
      ESP_PARTITION_TYPE_DATA, ESP_PARTITION_SUBTYPE_ANY, MODEL_PARTITION);
  uint32_t model_count = 0;
  return partition != NULL &&
         esp_partition_read(partition, 0, &model_count, sizeof(model_count)) ==
             ESP_OK &&
         model_count >= 1 && model_count <= 16;
}

bool speech_engine_init(void) {
  if (!model_is_flashed()) {
    return false;
  }

  srmodel_list_t *models = esp_srmodel_init(MODEL_PARTITION);
  if (models == NULL) {
    return false;
  }
  char *name = esp_srmodel_filter(models, ESP_MN_PREFIX, ESP_MN_ENGLISH);
  if (name == NULL) {
    return false;
  }
  multinet = esp_mn_handle_from_name(name);
  if (multinet == NULL) {
    return false;
  }
  model = multinet->create(name, LISTEN_WINDOW_MS);
  if (model == NULL || multinet->get_samp_rate(model) != SPEECH_SAMPLE_RATE) {
    return false;
  }

  if (esp_mn_commands_alloc(multinet, model) != ESP_OK) {
    return false;
  }
  bool has_on = false;
  bool has_off = false;
  for (size_t i = 0; i < sizeof(PHRASES) / sizeof(PHRASES[0]); i++) {
    if (esp_mn_commands_phoneme_add(PHRASES[i].event, PHRASES[i].text,
                                    PHRASES[i].phonemes) == ESP_OK) {
      if (PHRASES[i].event == SPEECH_LIGHT_ON) {
        has_on = true;
      } else if (PHRASES[i].event == SPEECH_LIGHT_OFF) {
        has_off = true;
      }
    }
  }
  if (!has_on || !has_off || esp_mn_commands_update() != NULL) {
    return false;
  }

  /* Optional ESP-SR front-end noise suppression + WebRTC VAD. */
  ns_inst = ns_pro_create(SPEECH_FRAME_MS, 1, SPEECH_SAMPLE_RATE);
  if (ns_inst == NULL) {
    ns_inst = ns_create(SPEECH_FRAME_MS);
  }
  vad_inst = vad_create(VAD_MODE_1);

  chunk_samples = (size_t)multinet->get_samp_chunksize(model);
  mn_chunk = heap_caps_aligned_alloc(16, chunk_samples * sizeof(int16_t),
                                     MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);

  const size_t preroll_bytes =
      PREROLL_FRAMES * SPEECH_FRAME_SAMPLES * sizeof(int16_t);
  preroll_buf =
      heap_caps_malloc(preroll_bytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  if (preroll_buf == NULL) {
    preroll_buf = malloc(preroll_bytes);
  }

  return mn_chunk != NULL && preroll_buf != NULL;
}

void speech_engine_request_reset(void) { reset_requested = true; }

static void measure_frame(const int16_t *frame, int *out_peak, float *out_rms) {
  int peak = 0;
  float sum_sq = 0.0f;
  for (size_t i = 0; i < SPEECH_FRAME_SAMPLES; i++) {
    const int s = (int)frame[i];
    const int mag = abs(s);
    if (mag > peak) {
      peak = mag;
    }
    sum_sq += (float)s * (float)s;
  }
  *out_peak = peak;
  *out_rms = sqrtf(sum_sq / (float)SPEECH_FRAME_SAMPLES);
}

static void update_speech_agc(int clean_peak, bool is_speech) {
  if (is_speech) {
    if (agc_envelope < 1.0f) {
      agc_envelope = (float)clean_peak;
    } else {
      agc_envelope =
          fmaxf((float)clean_peak, agc_envelope * AGC_SPEECH_RELEASE);
    }
    const float max_safe_gain =
        fminf(AGC_MAX_GAIN,
              fmaxf(1.0f, AGC_NOISE_CEILING_RMS / fmaxf(noise_rms_ema, 12.0f)));
    agc_target_gain =
        fminf(fmaxf(AGC_TARGET_PEAK / fmaxf(agc_envelope, 1.0f), 1.0f),
              max_safe_gain);
  } else if ((float)clean_peak * agc_target_gain > AGC_CLIP_GUARD_PEAK &&
             clean_peak > 0) {
    /* Hold speech gain during pauses, but drop instantly if an unconfirmed spike
     * would clip. */
    agc_target_gain = fmaxf(1.0f, AGC_CLIP_GUARD_PEAK / (float)clean_peak);
  }
}

static void build_result_from_multinet(esp_mn_state_t state,
                                       speech_result_t *out_res) {
  out_res->event = SPEECH_NO_MATCH;
  out_res->probability = 0.0f;
  out_res->peak_dbfs = to_dbfs((float)window_peak);
  out_res->noise_dbfs = to_dbfs(window_noise_rms);
  out_res->heard[0] = '\0';

  const esp_mn_results_t *found = multinet->get_results(model);
  if (found != NULL) {
    trim_copy(out_res->heard, sizeof(out_res->heard), found->raw_string);
    if (state == ESP_MN_STATE_DETECTED && found->num > 0) {
      out_res->event = (speech_event_t)found->command_id[0];
      out_res->probability = found->prob[0];
    }
  }
}

/* Apply smooth sample-level AGC to one 10 ms frame and push into MultiNet7. */
static bool feed_multinet_frame(const int16_t *clean_frame,
                                speech_result_t *out_res) {
  int16_t scaled[SPEECH_FRAME_SAMPLES];
  float gain = fminf(agc_gain, agc_target_gain);
  const float step = (agc_target_gain - gain) / (float)SPEECH_FRAME_SAMPLES;
  for (size_t i = 0; i < SPEECH_FRAME_SAMPLES; i++) {
    gain += step;
    const float sample = (float)clean_frame[i] * gain;
    scaled[i] = (int16_t)fminf(fmaxf(sample, -32768.0f), 32767.0f);
  }
  agc_gain = agc_target_gain;

  size_t offset = 0;
  while (offset < SPEECH_FRAME_SAMPLES) {
    size_t n = chunk_samples - mn_fill;
    const size_t rem = SPEECH_FRAME_SAMPLES - offset;
    if (n > rem) {
      n = rem;
    }
    memcpy(mn_chunk + mn_fill, scaled + offset, n * sizeof(int16_t));
    mn_fill += n;
    offset += n;

    if (mn_fill < chunk_samples) {
      break;
    }
    mn_fill = 0;

    const esp_mn_state_t state = multinet->detect(model, mn_chunk);
    if (state == ESP_MN_STATE_DETECTING) {
      continue;
    }

    build_result_from_multinet(state, out_res);
    finish_utterance(out_res->event == SPEECH_LIGHT_ON ||
                     out_res->event == SPEECH_LIGHT_OFF);
    return true;
  }
  return false;
}

static void finalize_utterance_on_silence(speech_result_t *out_res) {
  if (mn_fill > 0) {
    memset(mn_chunk + mn_fill, 0, (chunk_samples - mn_fill) * sizeof(int16_t));
    mn_fill = 0;
    const esp_mn_state_t state = multinet->detect(model, mn_chunk);
    if (state == ESP_MN_STATE_DETECTED) {
      build_result_from_multinet(state, out_res);
      finish_utterance(true);
      return;
    }
  }

  speech_result_t candidate = {.event = SPEECH_NONE};
  build_result_from_multinet(ESP_MN_STATE_TIMEOUT, &candidate);
  const bool report_ignored =
      (speech_frame_count >= MIN_REPORT_SPEECH_FRAMES) ||
      (candidate.heard[0] != '\0');
  finish_utterance(false);
  if (report_ignored) {
    *out_res = candidate;
  }
}

/* Push one denoised frame into the circular pre-roll ring buffer. */
static void push_preroll(const int16_t *clean_frame) {
  memcpy(preroll_buf + preroll_head * SPEECH_FRAME_SAMPLES, clean_frame,
         SPEECH_FRAME_SAMPLES * sizeof(int16_t));
  preroll_head = (preroll_head + 1) % PREROLL_FRAMES;
  if (preroll_count < PREROLL_FRAMES) {
    preroll_count++;
  }
}

static speech_result_t process_10ms_frame(const int16_t *raw_frame) {
  speech_result_t res = {.event = SPEECH_NONE};

  int raw_peak = 0;
  float raw_rms = 0.0f;
  measure_frame(raw_frame, &raw_peak, &raw_rms);

  int16_t clean_frame[SPEECH_FRAME_SAMPLES];
  if (ns_inst != NULL) {
    int16_t ns_in[SPEECH_FRAME_SAMPLES];
    memcpy(ns_in, raw_frame, sizeof(ns_in));
    ns_process(ns_inst, ns_in, clean_frame);
  } else {
    memcpy(clean_frame, raw_frame, sizeof(clean_frame));
  }

  int clean_peak = 0;
  float clean_rms = 0.0f;
  measure_frame(clean_frame, &clean_peak, &clean_rms);

  const vad_state_t vad =
      (vad_inst != NULL)
          ? vad_process(vad_inst, clean_frame, SPEECH_SAMPLE_RATE,
                        SPEECH_FRAME_MS)
          : VAD_SPEECH;

  if (!noise_seeded && vad == VAD_SILENCE) {
    noise_rms_ema = fminf(fmaxf(raw_rms, 8.0f), 1800.0f);
    noise_seeded = true;
  }

  const float rms_limit = fmaxf(noise_rms_ema * 2.0f, 42.0f);
  const float peak_limit = fmaxf(noise_rms_ema * 4.8f, 135.0f);
  const bool is_speech =
      (vad == VAD_SPEECH) &&
      (clean_rms > rms_limit || (float)clean_peak > peak_limit);
  /* A lower limit for staying in an utterance than for starting one, so quiet or
   * whispered sounds inside a command do not count as silence. */
  const bool still_speaking =
      (vad == VAD_SPEECH) &&
      (clean_rms > rms_limit * SUSTAIN_FACTOR ||
       (float)clean_peak > peak_limit * SUSTAIN_FACTOR);

  if (cooldown_frames > 0) {
    cooldown_frames--;
    /* Keep the audio, so a command spoken right after another is not cut. */
    push_preroll(clean_frame);
    if (!is_speech) {
      noise_rms_ema =
          fminf(fmaxf(0.96f * noise_rms_ema + 0.04f * raw_rms, 8.0f), 1800.0f);
    }
    return res;
  }

  if (!listening) {
    if (!is_speech) {
      noise_rms_ema =
          fminf(fmaxf(0.96f * noise_rms_ema + 0.04f * raw_rms, 8.0f), 1800.0f);
    }

    push_preroll(clean_frame);

    if (is_speech) {
      onset_streak++;
      if (raw_peak > window_peak) {
        window_peak = raw_peak;
      }
    } else if (onset_streak > 0) {
      onset_streak--;
      if (onset_streak == 0) {
        window_peak = 0;
      }
    }

    if (onset_streak >= ONSET_CONFIRM_FRAMES) {
      listening = true;
      window_noise_rms = noise_rms_ema;
      if (raw_peak > window_peak) {
        window_peak = raw_peak;
      }
      speech_frame_count = onset_streak;
      silence_streak = 0;
      onset_streak = 0;
      mn_fill = 0;

      /* Seed speech AGC from confirmed voice onset so pre-roll isn't boosted by
       * 8x silence gain. */
      update_speech_agc(clean_peak, true);
      agc_gain = agc_target_gain;

      const size_t start =
          (preroll_head + PREROLL_FRAMES - preroll_count) % PREROLL_FRAMES;
      const size_t frames_to_flush = preroll_count;
      preroll_head = 0;
      preroll_count = 0;

      for (size_t i = 0; i < frames_to_flush; i++) {
        const size_t idx = (start + i) % PREROLL_FRAMES;
        if (feed_multinet_frame(preroll_buf + idx * SPEECH_FRAME_SAMPLES,
                                &res)) {
          return res;
        }
      }
    }
    return res;
  }

  /* Active VAD-triggered listening window. */
  if (raw_peak > window_peak) {
    window_peak = raw_peak;
  }
  update_speech_agc(clean_peak, is_speech);

  if (is_speech) {
    speech_frame_count++;
  }
  if (still_speaking) {
    silence_streak = 0;
  } else {
    silence_streak++;
  }

  if (feed_multinet_frame(clean_frame, &res)) {
    return res;
  }

  if (silence_streak >= END_SILENCE_FRAMES) {
    finalize_utterance_on_silence(&res);
  }
  return res;
}

speech_result_t speech_engine_process(const int16_t *samples, size_t count) {
  speech_result_t result = {.event = SPEECH_NONE};
  if (mn_chunk == NULL || preroll_buf == NULL) {
    return result;
  }
  if (reset_requested) {
    reset_requested = false;
    reset_stream_state();
  }

  while (count > 0) {
    size_t n = SPEECH_FRAME_SAMPLES - in_frame_fill;
    if (n > count) {
      n = count;
    }
    memcpy(in_frame + in_frame_fill, samples, n * sizeof(int16_t));
    in_frame_fill += n;
    samples += n;
    count -= n;
    if (in_frame_fill < SPEECH_FRAME_SAMPLES) {
      break;
    }
    in_frame_fill = 0;

    const speech_result_t frame_res = process_10ms_frame(in_frame);
    if (frame_res.event != SPEECH_NONE) {
      if (result.event == SPEECH_NONE ||
          frame_res.event == SPEECH_LIGHT_ON ||
          frame_res.event == SPEECH_LIGHT_OFF) {
        result = frame_res;
      }
    }
  }
  return result;
}
