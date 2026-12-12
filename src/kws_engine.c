#include "kws_engine.h"
#include "kws_weights.h"

#include <math.h>
#include <string.h>

#define KWS_SAMPLE_RATE             16000U
#define KWS_FRAME_LEN               400U
#define KWS_FRAME_HOP               160U
#define KWS_OVERLAP_LEN             (KWS_FRAME_LEN - KWS_FRAME_HOP) /* 240 samples */
#define KWS_FFT_SIZE                512U
#define KWS_NUM_BINS                (KWS_FFT_SIZE / 2U + 1U)

/* Valid spoken command duration window: 0.50 s .. 2.95 s (50 .. 295 frames). */
#define KWS_MIN_UTTERANCE_FRAMES    50U
#define KWS_MAX_UTTERANCE_FRAMES    295U
#define KWS_RING_FRAMES             340U  /* 3.40 s circular feature ring (~35 KB static BSS) */

/* Streaming endpointer & sliding multi-window parameters (10 ms per frame). */
#define KWS_PREROLL_FRAMES          14U   /* 140 ms pre-roll before confirmed onset */
#define KWS_ONSET_CONFIRM_FRAMES    3U    /* 30 ms confirmed speech start */
#define KWS_SILENCE_HANG_FRAMES     50U   /* 500 ms pause keeps "ESP ... light ... off" together */
#define KWS_SLIDE_EVAL_STRIDE       12U   /* Evaluate sliding windows every 120 ms */
#define KWS_COOLDOWN_FRAMES         75U   /* 750 ms post-command cooldown */

#define KWS_CLASS_UNKNOWN           0U
#define KWS_CLASS_PARTIAL           1U
#define KWS_CLASS_LIGHT_ON          2U
#define KWS_CLASS_LIGHT_OFF         3U

#define KWS_ENDPOINT_THRESHOLD      0.56f
#define KWS_SLIDING_THRESHOLD       0.74f

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

typedef struct
{
    /* Sliding 25 ms PCM window (400 samples) + incremental 10 ms hop accumulator. */
    float pcm_window[KWS_FRAME_LEN];
    float hop_accum[KWS_FRAME_HOP];
    size_t hop_fill;

    /* Compact 3.40 s circular feature ring buffer (100% static BSS: zero malloc failure risk). */
    float ring_mel[KWS_RING_FRAMES][KWS_NUM_MELS];
    float ring_extra[KWS_RING_FRAMES][KWS_NUM_EXTRA];
    float ring_db[KWS_RING_FRAMES];
    float ring_hf_db[KWS_RING_FRAMES];
    size_t ring_head;
    size_t total_frames;

    /* Adaptive room noise tracker and multi-window speech state. */
    float noise_floor_db;
    float hf_noise_floor_db;
    bool in_utterance;
    size_t onset_streak;
    size_t silence_streak;
    size_t cooldown_remaining;
    size_t utterance_start_frame;
    size_t last_voiced_frame;
    size_t last_active_frame;
    float utterance_peak_db;
    size_t frames_since_slide;
    kws_command_t prev_slide_candidate;

    /* Scratch buffers for window evaluation & DS-CNN forward pass. */
    float win_mel[KWS_RING_FRAMES][KWS_NUM_MELS];
    float win_extra[KWS_RING_FRAMES][KWS_NUM_EXTRA];
    float win_dbs[KWS_RING_FRAMES];
    float win_hf_dbs[KWS_RING_FRAMES];
    float sorted_dbs[KWS_RING_FRAMES];

    float fft_re[KWS_FFT_SIZE];
    float fft_im[KWS_FFT_SIZE];
    float power_bins[KWS_NUM_BINS];
    float twiddle_cos[KWS_FFT_SIZE / 2U];
    float twiddle_sin[KWS_FFT_SIZE / 2U];

    float feat_grid[KWS_TIME_STEPS][KWS_FEAT_DIM];
    float conv1_out[KWS_TIME_STEPS][32];
    float pool1_out[20][32];
    float dw2_out[20][32];
    float pw2_out[20][32];
    float pool2_out[10][32];
    float dw3_out[10][32];
    float pw3_out[10][24];
    float zones_flat[120];
    float fc1_out[32];
} kws_state_t;

static kws_state_t kws_ctx;
static bool kws_initialized = false;


static inline float clampf(float x, float lo, float hi)
{
    if (x < lo)
    {
        return lo;
    }
    if (x > hi)
    {
        return hi;
    }
    return x;
}


static void fft512_init_twiddles(void)
{
    for (size_t k = 0; k < KWS_FFT_SIZE / 2U; k++)
    {
        const float angle = -2.0f * (float)M_PI * (float)k / (float)KWS_FFT_SIZE;
        kws_ctx.twiddle_cos[k] = cosf(angle);
        kws_ctx.twiddle_sin[k] = sinf(angle);
    }
}


static void fft512_inplace(float *re, float *im)
{
    size_t j = 0;
    for (size_t i = 1; i < KWS_FFT_SIZE; i++)
    {
        size_t bit = KWS_FFT_SIZE >> 1U;
        while ((j & bit) != 0U)
        {
            j ^= bit;
            bit >>= 1U;
        }
        j ^= bit;

        if (i < j)
        {
            const float tr = re[i];
            const float ti = im[i];
            re[i] = re[j];
            im[i] = im[j];
            re[j] = tr;
            im[j] = ti;
        }
    }

    for (size_t len = 2; len <= KWS_FFT_SIZE; len <<= 1U)
    {
        const size_t half = len >> 1U;
        const size_t step = KWS_FFT_SIZE / len;
        for (size_t i = 0; i < KWS_FFT_SIZE; i += len)
        {
            size_t tw = 0;
            for (size_t k = 0; k < half; k++)
            {
                const float wr = kws_ctx.twiddle_cos[tw];
                const float wi = kws_ctx.twiddle_sin[tw];
                tw += step;

                const size_t u = i + k;
                const size_t v = u + half;
                const float vr = re[v] * wr - im[v] * wi;
                const float vi = re[v] * wi + im[v] * wr;

                re[v] = re[u] - vr;
                im[v] = im[u] - vi;
                re[u] += vr;
                im[u] += vi;
            }
        }
    }
}


static float mean_power_range(const float *power, size_t bin_start, size_t bin_end_exclusive)
{
    float sum = 0.0f;
    const size_t count = bin_end_exclusive - bin_start;
    for (size_t k = bin_start; k < bin_end_exclusive; k++)
    {
        sum += power[k];
    }
    const float avg = sum / (float)count;
    return logf(avg > 1e-11f ? avg : 1e-11f);
}


static void sort_floats_insertion(float *arr, size_t n)
{
    for (size_t i = 1; i < n; i++)
    {
        const float key = arr[i];
        size_t j = i;
        while (j > 0 && arr[j - 1] > key)
        {
            arr[j] = arr[j - 1];
            j--;
        }
        arr[j] = key;
    }
}


static float percentile_15(float *scratch, const float *src, size_t n)
{
    memcpy(scratch, src, n * sizeof(float));
    sort_floats_insertion(scratch, n);
    const float pos = 0.15f * (float)(n - 1U);
    const size_t i0 = (size_t)pos;
    const size_t i1 = (i0 + 1U < n) ? (i0 + 1U) : i0;
    const float fr = pos - (float)i0;
    return (1.0f - fr) * scratch[i0] + fr * scratch[i1];
}


static void compute_single_frame_features(
    const float pcm400[KWS_FRAME_LEN],
    float prev_sample,
    float out_mel[KWS_NUM_MELS],
    float out_extra[KWS_NUM_EXTRA],
    float *out_rms_db,
    float *out_hf_db)
{
    float energy = 0.0f;
    for (size_t i = 0; i < KWS_FRAME_LEN; i++)
    {
        const float s = pcm400[i];
        energy += s * s;
        const float pre = (i == 0U) ? (s - 0.97f * prev_sample) : (s - 0.97f * pcm400[i - 1U]);
        kws_ctx.fft_re[i] = pre * kws_hann_window[i];
        kws_ctx.fft_im[i] = 0.0f;
    }
    for (size_t i = KWS_FRAME_LEN; i < KWS_FFT_SIZE; i++)
    {
        kws_ctx.fft_re[i] = 0.0f;
        kws_ctx.fft_im[i] = 0.0f;
    }

    *out_rms_db = 20.0f * log10f(sqrtf(energy / (float)KWS_FRAME_LEN + 1e-12f));

    fft512_inplace(kws_ctx.fft_re, kws_ctx.fft_im);

    for (size_t k = 0; k < KWS_NUM_BINS; k++)
    {
        const float r = kws_ctx.fft_re[k];
        const float im = kws_ctx.fft_im[k];
        kws_ctx.power_bins[k] = r * r + im * im;
    }

    for (size_t m = 0; m < KWS_NUM_MELS; m++)
    {
        const uint16_t b_start = kws_mel_bin_start[m];
        const uint16_t b_count = kws_mel_bin_count[m];
        const float *w_ptr = &kws_mel_weights[kws_mel_weight_offset[m]];
        float sum = 0.0f;
        for (uint16_t j = 0; j < b_count; j++)
        {
            sum += kws_ctx.power_bins[b_start + j] * w_ptr[j];
        }
        out_mel[m] = logf(sum > 1e-11f ? sum : 1e-11f);
    }

    /*
       Breath-immune articulatory bands matching Python kws_model.py:
       - 68..221 (2125..6875 Hz): captures quiet '/f/' friction in 'off' + '/s/' in 'ESP'
       - 10..65  (312..2000 Hz):  voiced F1/F2 formants, excluding <300 Hz lip-wind puff!
       - 9..32   (281..969 Hz):   low vowel + nasal '/n/' resonance band
    */
    const float p_sib = mean_power_range(kws_ctx.power_bins, 68U, 221U);
    const float p_voiced = mean_power_range(kws_ctx.power_bins, 10U, 65U);
    const float p_nasal = mean_power_range(kws_ctx.power_bins, 9U, 32U);
    const float p_mid_hi = mean_power_range(kws_ctx.power_bins, 32U, 219U);
    const float p_f2 = mean_power_range(kws_ctx.power_bins, 51U, 103U);
    const float p_f1 = mean_power_range(kws_ctx.power_bins, 10U, 30U);
    const float p_tot = mean_power_range(kws_ctx.power_bins, 6U, 221U);

    *out_hf_db = 4.3429448f * p_sib;

    out_extra[0] = clampf((p_sib - p_voiced) / 6.0f, -2.0f, 2.0f);
    out_extra[1] = clampf((p_nasal - p_mid_hi) / 6.0f, -2.0f, 2.0f);
    out_extra[2] = clampf((p_f2 - p_f1) / 6.0f, -2.0f, 2.0f);
    out_extra[3] = p_tot;
}


static void dscnn_forward(float probs_out[KWS_NUM_CLASSES])
{
    for (int t = 0; t < (int)KWS_TIME_STEPS; t++)
    {
        for (size_t co = 0; co < 32U; co++)
        {
            float acc = kws_conv1_b[co];
            const float *w_co = &kws_conv1_w[co * 5U * KWS_FEAT_DIM];
            for (int ki = 0; ki < 5; ki++)
            {
                const int ti = t + ki - 2;
                if (ti >= 0 && ti < (int)KWS_TIME_STEPS)
                {
                    const float *x_row = kws_ctx.feat_grid[ti];
                    const float *w_k = &w_co[(size_t)ki * KWS_FEAT_DIM];
                    for (size_t ci = 0; ci < KWS_FEAT_DIM; ci++)
                    {
                        acc += x_row[ci] * w_k[ci];
                    }
                }
            }
            kws_ctx.conv1_out[t][co] = (acc > 0.0f) ? acc : 0.0f;
        }
    }

    for (size_t t = 0; t < 20U; t++)
    {
        for (size_t c = 0; c < 32U; c++)
        {
            const float a = kws_ctx.conv1_out[2U * t][c];
            const float b = kws_ctx.conv1_out[2U * t + 1U][c];
            kws_ctx.pool1_out[t][c] = (a >= b) ? a : b;
        }
    }

    for (int t = 0; t < 20; t++)
    {
        for (size_t c = 0; c < 32U; c++)
        {
            float acc = kws_dw2_b[c];
            const float *w_c = &kws_dw2_w[c * 5U];
            for (int ki = 0; ki < 5; ki++)
            {
                const int ti = t + ki - 2;
                if (ti >= 0 && ti < 20)
                {
                    acc += kws_ctx.pool1_out[ti][c] * w_c[ki];
                }
            }
            kws_ctx.dw2_out[t][c] = (acc > 0.0f) ? acc : 0.0f;
        }

        for (size_t co = 0; co < 32U; co++)
        {
            float acc = kws_pw2_b[co];
            const float *w_co = &kws_pw2_w[co * 32U];
            for (size_t ci = 0; ci < 32U; ci++)
            {
                acc += kws_ctx.dw2_out[t][ci] * w_co[ci];
            }
            kws_ctx.pw2_out[t][co] = (acc > 0.0f) ? acc : 0.0f;
        }
    }

    for (size_t t = 0; t < 10U; t++)
    {
        for (size_t c = 0; c < 32U; c++)
        {
            const float a = kws_ctx.pw2_out[2U * t][c];
            const float b = kws_ctx.pw2_out[2U * t + 1U][c];
            kws_ctx.pool2_out[t][c] = (a >= b) ? a : b;
        }
    }

    for (int t = 0; t < 10; t++)
    {
        for (size_t c = 0; c < 32U; c++)
        {
            float acc = kws_dw3_b[c];
            const float *w_c = &kws_dw3_w[c * 3U];
            for (int ki = 0; ki < 3; ki++)
            {
                const int ti = t + ki - 1;
                if (ti >= 0 && ti < 10)
                {
                    acc += kws_ctx.pool2_out[ti][c] * w_c[ki];
                }
            }
            kws_ctx.dw3_out[t][c] = (acc > 0.0f) ? acc : 0.0f;
        }

        for (size_t co = 0; co < 24U; co++)
        {
            float acc = kws_pw3_b[co];
            const float *w_co = &kws_pw3_w[co * 32U];
            for (size_t ci = 0; ci < 32U; ci++)
            {
                acc += kws_ctx.dw3_out[t][ci] * w_co[ci];
            }
            kws_ctx.pw3_out[t][co] = (acc > 0.0f) ? acc : 0.0f;
        }
    }

    for (size_t z = 0; z < 5U; z++)
    {
        for (size_t c = 0; c < 24U; c++)
        {
            kws_ctx.zones_flat[z * 24U + c] =
                0.5f * (kws_ctx.pw3_out[2U * z][c] + kws_ctx.pw3_out[2U * z + 1U][c]);
        }
    }

    for (size_t o = 0; o < 32U; o++)
    {
        float acc = kws_fc1_b[o];
        const float *w_o = &kws_fc1_w[o * 120U];
        for (size_t i = 0; i < 120U; i++)
        {
            acc += kws_ctx.zones_flat[i] * w_o[i];
        }
        kws_ctx.fc1_out[o] = (acc > 0.0f) ? acc : 0.0f;
    }

    float logits[KWS_NUM_CLASSES];
    float max_logit = -1e30f;
    for (size_t c = 0; c < KWS_NUM_CLASSES; c++)
    {
        float acc = kws_fc2_b[c];
        const float *w_c = &kws_fc2_w[c * 32U];
        for (size_t i = 0; i < 32U; i++)
        {
            acc += kws_ctx.fc1_out[i] * w_c[i];
        }
        logits[c] = acc;
        if (acc > max_logit)
        {
            max_logit = acc;
        }
    }

    float sum_exp = 0.0f;
    for (size_t c = 0; c < KWS_NUM_CLASSES; c++)
    {
        probs_out[c] = expf(logits[c] - max_logit);
        sum_exp += probs_out[c];
    }
    for (size_t c = 0; c < KWS_NUM_CLASSES; c++)
    {
        probs_out[c] /= sum_exp;
    }
}


static bool phonetic_guardrail_check(float *out_on_vs_off_tail)
{
    float prefix_sibilant_peak = -10.0f;
    for (size_t t = 1; t < 28U; t++)
    {
        if (kws_ctx.feat_grid[t][20] > prefix_sibilant_peak)
        {
            prefix_sibilant_peak = kws_ctx.feat_grid[t][20];
        }
    }

    float core_sibilant_min = 10.0f;
    float voiced_core_max = -10.0f;
    for (size_t t = 12; t < 36U; t++)
    {
        if (kws_ctx.feat_grid[t][20] < core_sibilant_min)
        {
            core_sibilant_min = kws_ctx.feat_grid[t][20];
        }
        if (kws_ctx.feat_grid[t][21] > voiced_core_max)
        {
            voiced_core_max = kws_ctx.feat_grid[t][21];
        }
    }

    size_t active_frames = 0;
    for (size_t t = 0; t < KWS_TIME_STEPS; t++)
    {
        if (kws_ctx.feat_grid[t][23] > -1.55f)
        {
            active_frames++;
        }
    }

    const bool prefix_valid =
        (active_frames >= 13U) &&
        ((prefix_sibilant_peak - core_sibilant_min) >= 0.12f) &&
        (voiced_core_max >= -0.50f);

    float tail_coda_sib = -10.0f;
    for (size_t t = 31; t < 40U; t++)
    {
        if (kws_ctx.feat_grid[t][20] > tail_coda_sib)
        {
            tail_coda_sib = kws_ctx.feat_grid[t][20];
        }
    }

    float tail_vowel_sib = 10.0f;
    for (size_t t = 25; t < 35U; t++)
    {
        if (kws_ctx.feat_grid[t][20] < tail_vowel_sib)
        {
            tail_vowel_sib = kws_ctx.feat_grid[t][20];
        }
    }

    float tail_coda_voicing_sum = 0.0f;
    for (size_t t = 32; t < 39U; t++)
    {
        tail_coda_voicing_sum += kws_ctx.feat_grid[t][21];
    }

    const float tail_coda_voicing = tail_coda_voicing_sum / 7.0f;
    const float f_jump = (tail_coda_sib > tail_vowel_sib) ? (tail_coda_sib - tail_vowel_sib) : 0.0f;
    *out_on_vs_off_tail = (tail_coda_voicing * 1.15f) - (tail_coda_sib * 1.35f) - (f_jump * 1.05f);
    return prefix_valid;
}


static bool evaluate_ring_lookback_window(
    size_t anchor_end_offset_from_head,
    size_t lookback_frames,
    float conf_threshold,
    kws_result_t *out_res)
{
    if (kws_ctx.total_frames < (anchor_end_offset_from_head + lookback_frames) ||
        lookback_frames < KWS_MIN_UTTERANCE_FRAMES)
    {
        return false;
    }
    if ((anchor_end_offset_from_head + lookback_frames) > KWS_RING_FRAMES)
    {
        if (anchor_end_offset_from_head >= KWS_RING_FRAMES - KWS_MIN_UTTERANCE_FRAMES)
        {
            return false;
        }
        lookback_frames = KWS_RING_FRAMES - anchor_end_offset_from_head;
    }

    const size_t end_ring =
        (kws_ctx.ring_head + KWS_RING_FRAMES - anchor_end_offset_from_head) % KWS_RING_FRAMES;
    const size_t start_ring =
        (end_ring + KWS_RING_FRAMES - lookback_frames) % KWS_RING_FRAMES;

    float peak_db = -120.0f;
    float hf_peak_db = -120.0f;

    for (size_t i = 0; i < lookback_frames; i++)
    {
        const size_t r = (start_ring + i) % KWS_RING_FRAMES;
        const float db = kws_ctx.ring_db[r];
        const float hdb = kws_ctx.ring_hf_db[r];
        kws_ctx.win_dbs[i] = db;
        kws_ctx.win_hf_dbs[i] = hdb;
        if (db > peak_db)
        {
            peak_db = db;
        }
        if (hdb > hf_peak_db)
        {
            hf_peak_db = hdb;
        }
    }

    const float local_noise_db = percentile_15(kws_ctx.sorted_dbs, kws_ctx.win_dbs, lookback_frames);
    const float ref_noise_db = (local_noise_db < kws_ctx.noise_floor_db + 3.0f)
        ? local_noise_db
        : kws_ctx.noise_floor_db;

    if ((peak_db - ref_noise_db) < 6.5f || peak_db < -58.0f)
    {
        return false;
    }

    const float ta = ref_noise_db + 4.5f;
    const float tb = peak_db - 28.5f;
    const float thresh_db = (ta > tb) ? ta : tb;

    bool found = false;
    size_t first_act = 0;
    size_t last_act = 0;
    for (size_t i = 0; i < lookback_frames; i++)
    {
        if (kws_ctx.win_dbs[i] >= thresh_db)
        {
            if (!found)
            {
                first_act = i;
                found = true;
            }
            last_act = i;
        }
    }
    if (!found)
    {
        return false;
    }

    /* High-frequency fricative tail extension preserves quiet '/f/' in "ESP light off"! */
    const float local_hf_noise = percentile_15(kws_ctx.sorted_dbs, kws_ctx.win_hf_dbs, lookback_frames);
    const float ref_hf_noise = (local_hf_noise < kws_ctx.hf_noise_floor_db + 3.0f)
        ? local_hf_noise
        : kws_ctx.hf_noise_floor_db;
    const float hta = ref_hf_noise + 4.5f;
    const float htb = hf_peak_db - 22.0f;
    const float hf_thresh_db = (hta > htb) ? hta : htb;

    size_t max_tail_scan = last_act + 38U;
    if (max_tail_scan > lookback_frames)
    {
        max_tail_scan = lookback_frames;
    }
    size_t gap = 0;
    for (size_t idx = last_act + 1U; idx < max_tail_scan; idx++)
    {
        if (kws_ctx.win_dbs[idx] >= thresh_db || kws_ctx.win_hf_dbs[idx] >= hf_thresh_db)
        {
            last_act = idx;
            gap = 0;
        }
        else
        {
            gap++;
            if (gap > 4U)
            {
                break;
            }
        }
    }

    const size_t f0 = (first_act > 2U) ? (first_act - 2U) : 0U;
    size_t f1 = last_act + 3U;
    if (f1 >= lookback_frames)
    {
        f1 = lookback_frames - 1U;
    }

    const size_t span = f1 - f0 + 1U;
    if (span < KWS_MIN_UTTERANCE_FRAMES || span > KWS_MAX_UTTERANCE_FRAMES)
    {
        return false;
    }

    float mel_peak = -120.0f;
    float max_tot_log = -120.0f;
    for (size_t i = 0; i < span; i++)
    {
        const size_t r = (start_ring + f0 + i) % KWS_RING_FRAMES;
        for (size_t m = 0; m < KWS_NUM_MELS; m++)
        {
            const float v = kws_ctx.ring_mel[r][m];
            kws_ctx.win_mel[i][m] = v;
            if (v > mel_peak)
            {
                mel_peak = v;
            }
        }
        for (size_t e = 0; e < KWS_NUM_EXTRA; e++)
        {
            kws_ctx.win_extra[i][e] = kws_ctx.ring_extra[r][e];
        }
        if (kws_ctx.win_extra[i][3] > max_tot_log)
        {
            max_tot_log = kws_ctx.win_extra[i][3];
        }
    }

    const float mel_floor = mel_peak - 11.5f;
    for (size_t i = 0; i < span; i++)
    {
        for (size_t m = 0; m < KWS_NUM_MELS; m++)
        {
            if (kws_ctx.win_mel[i][m] < mel_floor)
            {
                kws_ctx.win_mel[i][m] = mel_floor;
            }
        }
        kws_ctx.win_extra[i][3] = clampf((kws_ctx.win_extra[i][3] - max_tot_log) / 6.0f, -2.0f, 0.0f);
    }

    /* Resample [span] -> [KWS_TIME_STEPS = 40] */
    float global_sum = 0.0f;
    float band_sums[KWS_NUM_MELS] = {0};

    for (size_t t = 0; t < KWS_TIME_STEPS; t++)
    {
        const float src = ((float)t * (float)(span - 1U)) / (float)(KWS_TIME_STEPS - 1U);
        const size_t i0 = (size_t)src;
        const size_t i1 = (i0 + 1U < span) ? (i0 + 1U) : i0;
        const float fr = src - (float)i0;
        const float omf = 1.0f - fr;

        for (size_t m = 0; m < KWS_NUM_MELS; m++)
        {
            const float v = omf * kws_ctx.win_mel[i0][m] + fr * kws_ctx.win_mel[i1][m];
            kws_ctx.feat_grid[t][m] = v;
            global_sum += v;
            band_sums[m] += v;
        }
        for (size_t e = 0; e < KWS_NUM_EXTRA; e++)
        {
            kws_ctx.feat_grid[t][KWS_NUM_MELS + e] =
                omf * kws_ctx.win_extra[i0][e] + fr * kws_ctx.win_extra[i1][e];
        }
    }

    /* Hybrid 50% Per-Band + 50% Global CMVN matching Python kws_model.py. */
    const float total_elems = (float)(KWS_TIME_STEPS * KWS_NUM_MELS);
    const float global_mean = global_sum / total_elems;
    float band_center[KWS_NUM_MELS];
    for (size_t m = 0; m < KWS_NUM_MELS; m++)
    {
        const float band_mean = band_sums[m] / (float)KWS_TIME_STEPS;
        band_center[m] = 0.5f * global_mean + 0.5f * band_mean;
    }

    float var_sum = 0.0f;
    for (size_t t = 0; t < KWS_TIME_STEPS; t++)
    {
        for (size_t m = 0; m < KWS_NUM_MELS; m++)
        {
            const float centered = kws_ctx.feat_grid[t][m] - band_center[m];
            kws_ctx.feat_grid[t][m] = centered;
            var_sum += centered * centered;
        }
    }

    float mel_std = sqrtf(var_sum / total_elems);
    if (mel_std < 0.5f)
    {
        mel_std = 0.5f;
    }
    const float inv_std = 1.0f / mel_std;
    for (size_t t = 0; t < KWS_TIME_STEPS; t++)
    {
        for (size_t m = 0; m < KWS_NUM_MELS; m++)
        {
            kws_ctx.feat_grid[t][m] = clampf(kws_ctx.feat_grid[t][m] * inv_std, -3.5f, 3.5f);
        }
    }

    float probs[KWS_NUM_CLASSES];
    dscnn_forward(probs);

    out_res->command = KWS_CMD_NONE;
    out_res->duration_ms = (uint32_t)(span * 10U);
    out_res->peak_dbfs = (int16_t)lrintf(peak_db);
    out_res->prob_unknown = probs[KWS_CLASS_UNKNOWN];
    out_res->prob_partial = probs[KWS_CLASS_PARTIAL];
    out_res->prob_light_on = probs[KWS_CLASS_LIGHT_ON];
    out_res->prob_light_off = probs[KWS_CLASS_LIGHT_OFF];

    float tail_on_vs_off = 0.0f;
    if (!phonetic_guardrail_check(&tail_on_vs_off))
    {
        return true;
    }

    /* Two-stage decision matching Python decide_command_from_probs_and_features. */
    const float p_non_cmd = out_res->prob_unknown + out_res->prob_partial;
    const float p_cmd_total = out_res->prob_light_on + out_res->prob_light_off;

    if (p_cmd_total < conf_threshold || p_cmd_total <= (p_non_cmd + 0.16f))
    {
        return true;
    }

    const float tail_bias = clampf(tail_on_vs_off * 0.22f, -0.24f, 0.20f);
    const float score_on = out_res->prob_light_on + tail_bias;
    const float score_off = out_res->prob_light_off - tail_bias;

    if (score_off > (score_on + 0.06f) && score_off >= 0.42f)
    {
        out_res->command = KWS_CMD_LIGHT_OFF;
        if (score_off > out_res->prob_light_off)
        {
            out_res->prob_light_off = clampf(score_off, 0.0f, 1.0f);
        }
    }
    else if (score_on > (score_off + 0.06f) && score_on >= 0.42f)
    {
        out_res->command = KWS_CMD_LIGHT_ON;
        if (score_on > out_res->prob_light_on)
        {
            out_res->prob_light_on = clampf(score_on, 0.0f, 1.0f);
        }
    }

    return true;
}


static kws_result_t evaluate_multiscale_windows(
    size_t anchor_end_offset_from_head,
    size_t primary_speech_span,
    float conf_threshold)
{
    const size_t scales[6] = {
        primary_speech_span,
        95U,
        135U,
        180U,
        230U,
        290U
    };

    kws_result_t best = {
        .command = KWS_CMD_NONE,
        .utterance_ended = false,
        .duration_ms = (uint32_t)(primary_speech_span * 10U),
        .peak_dbfs = (int16_t)lrintf(kws_ctx.utterance_peak_db),
        .prob_unknown = 1.0f,
        .prob_partial = 0.0f,
        .prob_light_on = 0.0f,
        .prob_light_off = 0.0f,
    };
    float best_cmd_score = -1.0f;

    for (size_t i = 0; i < 6U; i++)
    {
        const size_t win = scales[i];
        if (win < KWS_MIN_UTTERANCE_FRAMES)
        {
            continue;
        }
        kws_result_t cand = best;
        if (!evaluate_ring_lookback_window(anchor_end_offset_from_head, win, conf_threshold, &cand))
        {
            continue;
        }
        const float cmd_sum = cand.prob_light_on + cand.prob_light_off;

        if (cand.command != KWS_CMD_NONE)
        {
            if (best.command == KWS_CMD_NONE || cmd_sum > best_cmd_score)
            {
                best = cand;
                best_cmd_score = cmd_sum;
            }
        }
        else if (best.command == KWS_CMD_NONE && cmd_sum > best_cmd_score)
        {
            best = cand;
            best_cmd_score = cmd_sum;
        }
    }

    return best;
}


bool kws_engine_init(void)
{
    if (kws_initialized)
    {
        return true;
    }

    memset(&kws_ctx, 0, sizeof(kws_ctx));
    fft512_init_twiddles();
    kws_initialized = true;
    kws_engine_reset_stream();
    return true;
}


void kws_engine_reset_stream(void)
{
    if (!kws_initialized)
    {
        return;
    }

    memset(kws_ctx.pcm_window, 0, sizeof(kws_ctx.pcm_window));
    kws_ctx.hop_fill = 0;
    kws_ctx.ring_head = 0;
    kws_ctx.total_frames = 0;

    kws_ctx.noise_floor_db = -58.0f;
    kws_ctx.hf_noise_floor_db = -65.0f;
    kws_ctx.in_utterance = false;
    kws_ctx.onset_streak = 0;
    kws_ctx.silence_streak = 0;
    kws_ctx.cooldown_remaining = 0;
    kws_ctx.utterance_start_frame = 0;
    kws_ctx.last_voiced_frame = 0;
    kws_ctx.last_active_frame = 0;
    kws_ctx.utterance_peak_db = -90.0f;
    kws_ctx.frames_since_slide = 0;
    kws_ctx.prev_slide_candidate = KWS_CMD_NONE;
}


static kws_result_t step_10ms_hop(const float hop_samples[KWS_FRAME_HOP])
{
    kws_result_t out = {
        .command = KWS_CMD_NONE,
        .utterance_ended = false,
        .duration_ms = 0,
        .peak_dbfs = -90,
        .prob_unknown = 1.0f,
        .prob_partial = 0.0f,
        .prob_light_on = 0.0f,
        .prob_light_off = 0.0f,
    };

    const float prev_before_window = kws_ctx.pcm_window[KWS_FRAME_HOP - 1U];
    memmove(
        kws_ctx.pcm_window,
        &kws_ctx.pcm_window[KWS_FRAME_HOP],
        KWS_OVERLAP_LEN * sizeof(float)
    );
    memcpy(
        &kws_ctx.pcm_window[KWS_OVERLAP_LEN],
        hop_samples,
        KWS_FRAME_HOP * sizeof(float)
    );

    float hop_db = -90.0f;
    float hf_db = -90.0f;
    compute_single_frame_features(
        kws_ctx.pcm_window,
        prev_before_window,
        kws_ctx.ring_mel[kws_ctx.ring_head],
        kws_ctx.ring_extra[kws_ctx.ring_head],
        &hop_db,
        &hf_db
    );
    kws_ctx.ring_db[kws_ctx.ring_head] = hop_db;
    kws_ctx.ring_hf_db[kws_ctx.ring_head] = hf_db;
    kws_ctx.ring_head = (kws_ctx.ring_head + 1U) % KWS_RING_FRAMES;
    kws_ctx.total_frames++;

    if (kws_ctx.total_frames < 4U)
    {
        return out;
    }

    if (kws_ctx.cooldown_remaining > 0)
    {
        kws_ctx.cooldown_remaining--;
        return out;
    }

    if (!kws_ctx.in_utterance)
    {
        if (hop_db < kws_ctx.noise_floor_db + 5.0f)
        {
            kws_ctx.noise_floor_db = 0.94f * kws_ctx.noise_floor_db + 0.06f * hop_db;
            kws_ctx.hf_noise_floor_db = 0.94f * kws_ctx.hf_noise_floor_db + 0.06f * hf_db;
        }
        else
        {
            kws_ctx.noise_floor_db = 0.997f * kws_ctx.noise_floor_db + 0.003f * hop_db;
            kws_ctx.hf_noise_floor_db = 0.997f * kws_ctx.hf_noise_floor_db + 0.003f * hf_db;
        }
        kws_ctx.noise_floor_db = clampf(kws_ctx.noise_floor_db, -72.0f, -30.0f);
        kws_ctx.hf_noise_floor_db = clampf(kws_ctx.hf_noise_floor_db, -95.0f, -20.0f);
    }

    const float onset_thresh = fmaxf(kws_ctx.noise_floor_db + 6.5f, -56.0f);
    const float sustain_thresh = fmaxf(kws_ctx.noise_floor_db + 4.5f, -59.0f);
    const float hf_sustain_thresh = kws_ctx.hf_noise_floor_db + 5.0f;

    if (!kws_ctx.in_utterance)
    {
        if (hop_db >= onset_thresh)
        {
            kws_ctx.onset_streak++;
            if (kws_ctx.onset_streak >= KWS_ONSET_CONFIRM_FRAMES &&
                kws_ctx.total_frames > KWS_PREROLL_FRAMES)
            {
                kws_ctx.in_utterance = true;
                kws_ctx.silence_streak = 0;
                kws_ctx.frames_since_slide = 0;
                kws_ctx.prev_slide_candidate = KWS_CMD_NONE;
                kws_ctx.utterance_peak_db = hop_db;
                kws_ctx.last_voiced_frame = kws_ctx.total_frames;
                kws_ctx.last_active_frame = kws_ctx.total_frames;
                const size_t back = KWS_PREROLL_FRAMES + KWS_ONSET_CONFIRM_FRAMES;
                kws_ctx.utterance_start_frame =
                    (kws_ctx.total_frames > back) ? (kws_ctx.total_frames - back) : 0U;
            }
        }
        else
        {
            kws_ctx.onset_streak = 0;
        }
        return out;
    }

    /* Active utterance tracking (tracks BOTH voiced energy AND unvoiced '/f/' friction!). */
    if (hop_db > kws_ctx.utterance_peak_db)
    {
        kws_ctx.utterance_peak_db = hop_db;
    }

    const bool voiced_now = (hop_db >= sustain_thresh);
    const bool fricative_tail_now =
        (hf_db >= hf_sustain_thresh) &&
        ((kws_ctx.total_frames - kws_ctx.last_voiced_frame) <= 40U);

    if (voiced_now)
    {
        kws_ctx.last_voiced_frame = kws_ctx.total_frames;
        kws_ctx.last_active_frame = kws_ctx.total_frames;
        kws_ctx.silence_streak = 0;
    }
    else if (fricative_tail_now)
    {
        kws_ctx.last_active_frame = kws_ctx.total_frames;
        kws_ctx.silence_streak = 0;
    }
    else
    {
        kws_ctx.silence_streak++;
    }

    /*
       Compute anchor offset so lookback windows end 60 ms past actual speech/fricative
       (NEVER wasting lookback budget on 500 ms of trailing dead silence!).
    */
    const size_t target_end_frame = kws_ctx.last_active_frame + 6U;
    const size_t end_offset = (kws_ctx.total_frames > target_end_frame)
        ? (kws_ctx.total_frames - target_end_frame)
        : 0U;
    const size_t effective_end_frame = kws_ctx.total_frames - end_offset;
    const size_t speech_span = (effective_end_frame > kws_ctx.utterance_start_frame)
        ? (effective_end_frame - kws_ctx.utterance_start_frame)
        : 0U;

    kws_ctx.frames_since_slide++;

    /* 1. Fast sliding multi-window check once >=120 ms post-fricative pause begins. */
    if (kws_ctx.silence_streak >= 12U &&
        speech_span >= KWS_MIN_UTTERANCE_FRAMES &&
        kws_ctx.frames_since_slide >= KWS_SLIDE_EVAL_STRIDE)
    {
        kws_ctx.frames_since_slide = 0;
        const kws_result_t slide_res =
            evaluate_multiscale_windows(end_offset, speech_span, KWS_SLIDING_THRESHOLD);
        if (slide_res.command != KWS_CMD_NONE)
        {
            if (slide_res.command == kws_ctx.prev_slide_candidate)
            {
                kws_ctx.in_utterance = false;
                kws_ctx.onset_streak = 0;
                kws_ctx.silence_streak = 0;
                kws_ctx.prev_slide_candidate = KWS_CMD_NONE;
                kws_ctx.cooldown_remaining = KWS_COOLDOWN_FRAMES;
                out = slide_res;
                out.utterance_ended = true;
                return out;
            }
            kws_ctx.prev_slide_candidate = slide_res.command;
        }
        else
        {
            kws_ctx.prev_slide_candidate = KWS_CMD_NONE;
        }
    }

    /* 2. Finalize utterance after 500 ms genuine silence or 2.95 s active speech cap. */
    const bool ended_by_pause = (kws_ctx.silence_streak >= KWS_SILENCE_HANG_FRAMES);
    const bool ended_by_cap = (speech_span >= KWS_MAX_UTTERANCE_FRAMES);
    if (!ended_by_pause && !ended_by_cap)
    {
        return out;
    }

    kws_ctx.in_utterance = false;
    kws_ctx.onset_streak = 0;
    kws_ctx.silence_streak = 0;
    kws_ctx.prev_slide_candidate = KWS_CMD_NONE;

    out = evaluate_multiscale_windows(end_offset, speech_span, KWS_ENDPOINT_THRESHOLD);
    if (out.command != KWS_CMD_NONE)
    {
        kws_ctx.cooldown_remaining = KWS_COOLDOWN_FRAMES;
        out.utterance_ended = true;
    }
    else if (speech_span >= 22U &&
             kws_ctx.utterance_peak_db >= (kws_ctx.noise_floor_db + 8.0f))
    {
        out.utterance_ended = true;
        out.duration_ms = (uint32_t)(speech_span * 10U);
        out.peak_dbfs = (int16_t)lrintf(kws_ctx.utterance_peak_db);
    }

    return out;
}


kws_result_t kws_engine_process_pcm16(const int16_t *samples, size_t count)
{
    kws_result_t reported = {
        .command = KWS_CMD_NONE,
        .utterance_ended = false,
        .duration_ms = 0,
        .peak_dbfs = -90,
        .prob_unknown = 1.0f,
        .prob_partial = 0.0f,
        .prob_light_on = 0.0f,
        .prob_light_off = 0.0f,
    };

    if (!kws_initialized || samples == NULL)
    {
        return reported;
    }

    for (size_t i = 0; i < count; i++)
    {
        kws_ctx.hop_accum[kws_ctx.hop_fill++] = (float)samples[i] * (1.0f / 32768.0f);
        if (kws_ctx.hop_fill == KWS_FRAME_HOP)
        {
            kws_ctx.hop_fill = 0;
            const kws_result_t step_res = step_10ms_hop(kws_ctx.hop_accum);
            if (step_res.command != KWS_CMD_NONE)
            {
                reported = step_res;
            }
            else if (step_res.utterance_ended && reported.command == KWS_CMD_NONE)
            {
                reported = step_res;
            }
        }
    }

    return reported;
}
