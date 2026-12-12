#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "freertos/FreeRTOS.h" /* IWYU pragma: keep */
#include "freertos/semphr.h"
#include "freertos/stream_buffer.h"
#include "freertos/task.h"

#include "driver/gpio.h"
#include "driver/i2s_std.h"
#include "driver/uart.h"
#include "esp_attr.h"
#include "esp_err.h"
#include "esp_heap_caps.h"
#include "esp_log.h" /* IWYU pragma: keep */

#include "kws_engine.h"
#include "rgb_led.h"

/* ---------------------------------------------------------
   HARDWARE PIN CONFIGURATION (INMP441)
   --------------------------------------------------------- */

#define I2S_BCLK_GPIO           GPIO_NUM_4
#define I2S_WS_GPIO             GPIO_NUM_5
#define I2S_DIN_GPIO            GPIO_NUM_6

/* ---------------------------------------------------------
   AUDIO & OVERSAMPLING CONFIGURATION
   ---------------------------------------------------------
   INMP441 achieves its full 61 dBA SNR specification when
   clocked at 48 kHz (BCLK = 3.072 MHz). Capturing at 48 kHz
   and decimating 3:1 to 16 kHz after a 6th-order anti-aliasing
   filter eliminates ultrasonic aliasing and adds ~4.8 dB of
   oversampling SNR gain while keeping 16 kHz PCM output.
   --------------------------------------------------------- */

#define OUTPUT_SAMPLE_RATE      16000
#define DECIMATION_FACTOR       3
#define CAPTURE_SAMPLE_RATE     (OUTPUT_SAMPLE_RATE * DECIMATION_FACTOR)

/* Must be an exact multiple of DECIMATION_FACTOR (3). 384 @ 48kHz = 128 @ 16kHz (8 ms). */
#define CAPTURE_CHUNK_SAMPLES   384
#define OUTPUT_CHUNK_SAMPLES    (CAPTURE_CHUNK_SAMPLES / DECIMATION_FACTOR)

#define RECORD_SECONDS          10
#define TOTAL_SAMPLES           (OUTPUT_SAMPLE_RATE * RECORD_SECONDS)

/* 1.0 s warmup at boot lets the INMP441 settle and primes IIR filter states. */
#define WARMUP_CAPTURE_SAMPLES  CAPTURE_SAMPLE_RATE

/* Pre-gain applied AFTER DC removal and 85 Hz high-pass filtering (+12 dB = 4.0x). */
#define PREGAIN_LINEAR          4.0f
#define HPF_CUTOFF_HZ           85.0f
#define LPF_CUTOFF_HZ           6800.0f

#define UART_PORT               UART_NUM_0
#define UART_BAUD_RATE          921600
#define UART_BUFFER_SIZE        8192
#define UART_TX_CHUNK_BYTES     4096

/* Generous DMA ring buffer (~170 ms at 48 kHz) to prevent dropouts. */
#define DMA_DESC_NUM            16
#define DMA_FRAME_NUM           511

/* Lock-free audio stream buffer between Core 0 capture task and Core 1 KWS task (~500 ms). */
#define KWS_STREAM_BUF_BYTES    (OUTPUT_SAMPLE_RATE * sizeof(int16_t) / 2)

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ---------------------------------------------------------
   ON-CHIP FLOATING-POINT DSP STRUCTURES
   --------------------------------------------------------- */

typedef struct
{
    float b0;
    float b1;
    float b2;
    float a1;
    float a2;
    float z1;
    float z2;
} biquad_t;

typedef struct
{
    float dc_prev_x;
    float dc_prev_y;
    biquad_t hpf;
    biquad_t lpf[3];
    uint32_t prng_state;
} frontend_dsp_t;

static i2s_chan_handle_t rx_handle;
static volatile bool dma_overflowed = false;

static int16_t *recording_buffer = NULL;
static StreamBufferHandle_t kws_stream_buf = NULL;
static SemaphoreHandle_t uart_tx_mutex = NULL;
static SemaphoreHandle_t record_start_sem = NULL;
static SemaphoreHandle_t record_done_sem = NULL;

static volatile bool uart_recording_active = false;
static volatile bool capture_record_ok = false;


/* ---------------------------------------------------------
   BIQUAD & FRONTEND DSP INITIALIZATION
   --------------------------------------------------------- */

static void biquad_design_lowpass(biquad_t *section, float fs, float fc, float q)
{
    const float omega = 2.0f * (float)M_PI * fc / fs;
    const float sin_w = sinf(omega);
    const float cos_w = cosf(omega);
    const float alpha = sin_w / (2.0f * q);
    const float inv_a0 = 1.0f / (1.0f + alpha);

    const float b1 = 1.0f - cos_w;
    const float b0 = 0.5f * b1;

    section->b0 = b0 * inv_a0;
    section->b1 = b1 * inv_a0;
    section->b2 = b0 * inv_a0;
    section->a1 = (-2.0f * cos_w) * inv_a0;
    section->a2 = (1.0f - alpha) * inv_a0;
    section->z1 = 0.0f;
    section->z2 = 0.0f;
}


static void biquad_design_highpass(biquad_t *section, float fs, float fc, float q)
{
    const float omega = 2.0f * (float)M_PI * fc / fs;
    const float sin_w = sinf(omega);
    const float cos_w = cosf(omega);
    const float alpha = sin_w / (2.0f * q);
    const float inv_a0 = 1.0f / (1.0f + alpha);

    const float half_one_plus_cos = 0.5f * (1.0f + cos_w);

    section->b0 = half_one_plus_cos * inv_a0;
    section->b1 = -(1.0f + cos_w) * inv_a0;
    section->b2 = half_one_plus_cos * inv_a0;
    section->a1 = (-2.0f * cos_w) * inv_a0;
    section->a2 = (1.0f - alpha) * inv_a0;
    section->z1 = 0.0f;
    section->z2 = 0.0f;
}


static inline float biquad_step(biquad_t *section, float x)
{
    const float y = section->b0 * x + section->z1;
    section->z1 = section->b1 * x - section->a1 * y + section->z2;
    section->z2 = section->b2 * x - section->a2 * y;
    return y;
}


static void frontend_dsp_reset(frontend_dsp_t *dsp)
{
    const float fs = (float)CAPTURE_SAMPLE_RATE;

    dsp->dc_prev_x = 0.0f;
    dsp->dc_prev_y = 0.0f;
    dsp->prng_state = 0xA341316CU;

    biquad_design_highpass(&dsp->hpf, fs, HPF_CUTOFF_HZ, 0.70710678f);
    biquad_design_lowpass(&dsp->lpf[0], fs, LPF_CUTOFF_HZ, 0.51763809f);
    biquad_design_lowpass(&dsp->lpf[1], fs, LPF_CUTOFF_HZ, 0.70710678f);
    biquad_design_lowpass(&dsp->lpf[2], fs, LPF_CUTOFF_HZ, 1.93185165f);
}


static inline uint32_t xorshift32(uint32_t *state)
{
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}


static inline float frontend_filter_48k_sample(frontend_dsp_t *dsp, int32_t raw_i2s_word)
{
    const int32_t s24 = raw_i2s_word >> 8;
    const float x = (float)s24 * (1.0f / 8388608.0f);

    const float dc_clean = x - dsp->dc_prev_x + 0.9985f * dsp->dc_prev_y;
    dsp->dc_prev_x = x;
    dsp->dc_prev_y = dc_clean;

    float y = biquad_step(&dsp->hpf, dc_clean);
    y = biquad_step(&dsp->lpf[0], y);
    y = biquad_step(&dsp->lpf[1], y);
    y = biquad_step(&dsp->lpf[2], y);
    return y;
}


static inline int16_t quantize_soft_dithered(frontend_dsp_t *dsp, float sample)
{
    float amplified = sample * PREGAIN_LINEAR;

    const float knee = 0.85f;
    const float headroom = 1.0f - knee;
    const float abs_val = fabsf(amplified);

    if (abs_val > knee)
    {
        const float excess = (abs_val - knee) / headroom;
        const float compressed = knee + headroom * (excess / (1.0f + excess));
        amplified = (amplified >= 0.0f) ? compressed : -compressed;
    }

    const float r1 = (float)(xorshift32(&dsp->prng_state) & 0xFFFFU) * (1.0f / 65536.0f);
    const float r2 = (float)(xorshift32(&dsp->prng_state) & 0xFFFFU) * (1.0f / 65536.0f);
    const float tpdf_dither = r1 - r2;

    float scaled = amplified * 32767.0f + tpdf_dither;
    if (scaled > 32767.0f)
    {
        scaled = 32767.0f;
    }
    else if (scaled < -32768.0f)
    {
        scaled = -32768.0f;
    }

    return (int16_t)lrintf(scaled);
}


/* ---------------------------------------------------------
   UART INITIALIZATION & THREAD-SAFE TRANSMISSION
   --------------------------------------------------------- */

static void uart_init(void)
{
    const uart_config_t uart_config = {
        .baud_rate = UART_BAUD_RATE,
        .data_bits = UART_DATA_8_BITS,
        .parity = UART_PARITY_DISABLE,
        .stop_bits = UART_STOP_BITS_1,
        .flow_ctrl = UART_HW_FLOWCTRL_DISABLE,
        .source_clk = UART_SCLK_DEFAULT
    };

    if (uart_is_driver_installed(UART_PORT))
    {
        ESP_ERROR_CHECK(uart_driver_delete(UART_PORT));
    }

    ESP_ERROR_CHECK(uart_driver_install(
        UART_PORT,
        UART_BUFFER_SIZE,
        UART_BUFFER_SIZE,
        0,
        NULL,
        0
    ));

    ESP_ERROR_CHECK(uart_param_config(UART_PORT, &uart_config));

    ESP_ERROR_CHECK(uart_set_pin(
        UART_PORT,
        UART_PIN_NO_CHANGE,
        UART_PIN_NO_CHANGE,
        UART_PIN_NO_CHANGE,
        UART_PIN_NO_CHANGE
    ));
}


static bool serial_write_raw(const uint8_t *data, size_t length)
{
    size_t sent = 0;

    while (sent < length)
    {
        size_t chunk = length - sent;
        if (chunk > UART_TX_CHUNK_BYTES)
        {
            chunk = UART_TX_CHUNK_BYTES;
        }

        int result = uart_write_bytes(
            UART_PORT,
            (const char *)(data + sent),
            chunk
        );

        if (result <= 0)
        {
            return false;
        }

        sent += (size_t)result;
    }

    return true;
}


static bool serial_write_locked(const uint8_t *data, size_t length)
{
    if (uart_tx_mutex == NULL)
    {
        return serial_write_raw(data, length);
    }

    if (xSemaphoreTake(uart_tx_mutex, pdMS_TO_TICKS(250)) != pdTRUE)
    {
        return false;
    }
    const bool ok = serial_write_raw(data, length);
    (void)xSemaphoreGive(uart_tx_mutex);
    return ok;
}


/* ---------------------------------------------------------
   MICROPHONE INITIALIZATION
   --------------------------------------------------------- */

static IRAM_ATTR bool on_dma_overflow(
    i2s_chan_handle_t handle, i2s_event_data_t *event, void *context)
{
    dma_overflowed = true;
    return false;
}


static void microphone_init(void)
{
    i2s_chan_config_t channel_config =
        I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_0, I2S_ROLE_MASTER);

    channel_config.dma_desc_num = DMA_DESC_NUM;
    channel_config.dma_frame_num = DMA_FRAME_NUM;

    ESP_ERROR_CHECK(i2s_new_channel(&channel_config, NULL, &rx_handle));

    i2s_std_config_t std_config = {
        .clk_cfg = I2S_STD_CLK_DEFAULT_CONFIG(CAPTURE_SAMPLE_RATE),

        .slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(
            I2S_DATA_BIT_WIDTH_32BIT,
            I2S_SLOT_MODE_MONO
        ),

        .gpio_cfg = {
            .mclk = I2S_GPIO_UNUSED,
            .bclk = I2S_BCLK_GPIO,
            .ws = I2S_WS_GPIO,
            .dout = I2S_GPIO_UNUSED,
            .din = I2S_DIN_GPIO,

            .invert_flags = {
                .mclk_inv = false,
                .bclk_inv = false,
                .ws_inv = false
            }
        }
    };

    std_config.slot_cfg.slot_mask = I2S_STD_SLOT_LEFT;

    ESP_ERROR_CHECK(i2s_channel_init_std_mode(rx_handle, &std_config));

    (void)gpio_set_pull_mode(I2S_DIN_GPIO, GPIO_PULLDOWN_ONLY);
    (void)gpio_set_drive_capability(I2S_BCLK_GPIO, GPIO_DRIVE_CAP_0);
    (void)gpio_set_drive_capability(I2S_WS_GPIO, GPIO_DRIVE_CAP_0);

    const i2s_event_callbacks_t callbacks = {
        .on_recv_q_ovf = on_dma_overflow
    };

    ESP_ERROR_CHECK(i2s_channel_register_event_callback(
        rx_handle,
        &callbacks,
        NULL
    ));
}


/* ---------------------------------------------------------
   CORE 0 HIGH-PRIORITY NON-BLOCKING AUDIO CAPTURE TASK
   --------------------------------------------------------- */

static void audio_capture_task(void *arg)
{
    static int32_t raw_samples[CAPTURE_CHUNK_SAMPLES];
    static int16_t pcm_chunk[OUTPUT_CHUNK_SAMPLES];
    static frontend_dsp_t dsp_chain;

    frontend_dsp_reset(&dsp_chain);
    ESP_ERROR_CHECK(i2s_channel_enable(rx_handle));

    /* Initial 1.0 s warmup primes DC blocker and anti-aliasing filters cleanly. */
    size_t warmed = 0;
    while (warmed < WARMUP_CAPTURE_SAMPLES)
    {
        size_t bytes_read = 0;
        if (i2s_channel_read(rx_handle, raw_samples, sizeof(raw_samples), &bytes_read, 1000) == ESP_OK)
        {
            const size_t n = bytes_read / sizeof(int32_t);
            for (size_t i = 0; i < n; i++)
            {
                (void)frontend_filter_48k_sample(&dsp_chain, raw_samples[i]);
            }
            warmed += n;
        }
    }

    size_t decim_phase = 0;
    bool recording_to_ram = false;
    size_t recorded_samples = 0;

    while (1)
    {
        /* Non-blocking check for a host RECORD request. */
        if (!recording_to_ram &&
            record_start_sem != NULL &&
            xSemaphoreTake(record_start_sem, 0) == pdTRUE)
        {
            recording_to_ram = true;
            recorded_samples = 0;
            dma_overflowed = false;
            capture_record_ok = true;
        }

        size_t bytes_read = 0;
        esp_err_t err = i2s_channel_read(
            rx_handle,
            raw_samples,
            sizeof(raw_samples),
            &bytes_read,
            1000
        );

        if (err != ESP_OK || bytes_read == 0)
        {
            if (recording_to_ram)
            {
                capture_record_ok = false;
                recording_to_ram = false;
                (void)xSemaphoreGive(record_done_sem);
            }
            continue;
        }

        const size_t samples_read = bytes_read / sizeof(int32_t);
        size_t out_count = 0;

        for (size_t i = 0; i < samples_read; i++)
        {
            const float filtered = frontend_filter_48k_sample(&dsp_chain, raw_samples[i]);
            decim_phase++;

            if (decim_phase == DECIMATION_FACTOR)
            {
                decim_phase = 0;
                const int16_t s16 = quantize_soft_dithered(&dsp_chain, filtered);
                pcm_chunk[out_count++] = s16;

                if (recording_to_ram && recorded_samples < TOTAL_SAMPLES)
                {
                    if (recording_buffer != NULL)
                    {
                        recording_buffer[recorded_samples++] = s16;
                    }
                    else
                    {
                        recorded_samples++;
                    }
                }
            }
        }

        if (recording_to_ram)
        {
            /* Stream fallback only if PSRAM/RAM buffer could not be allocated. */
            if (recording_buffer == NULL && out_count > 0)
            {
                if (!serial_write_raw((const uint8_t *)pcm_chunk, out_count * sizeof(int16_t)))
                {
                    capture_record_ok = false;
                }
            }

            if (recorded_samples >= TOTAL_SAMPLES)
            {
                if (dma_overflowed)
                {
                    capture_record_ok = false;
                }
                recording_to_ram = false;
                (void)xSemaphoreGive(record_done_sem);
            }
        }
        else if (out_count > 0 && kws_stream_buf != NULL)
        {
            /*
               Non-blocking push (0 ticks wait) into lock-free stream buffer so
               the capture task NEVER blocks on speech recognition inference.
            */
            (void)xStreamBufferSend(
                kws_stream_buf,
                pcm_chunk,
                out_count * sizeof(int16_t),
                0
            );
        }
    }
}


/* ---------------------------------------------------------
   CORE 1 ASYNCHRONOUS KEYWORD-SPOTTING & RGB LED TASK
   --------------------------------------------------------- */

static void voice_command_kws_task(void *arg)
{
    static int16_t kws_pcm_buf[OUTPUT_CHUNK_SAMPLES * 2];
    char line_buf[96];

    while (1)
    {
        const size_t rx_bytes = xStreamBufferReceive(
            kws_stream_buf,
            kws_pcm_buf,
            sizeof(kws_pcm_buf),
            pdMS_TO_TICKS(100)
        );

        if (rx_bytes == 0 || uart_recording_active)
        {
            continue;
        }

        const size_t sample_count = rx_bytes / sizeof(int16_t);
        const kws_result_t result = kws_engine_process_pcm16(kws_pcm_buf, sample_count);

        if (result.command == KWS_CMD_LIGHT_ON)
        {
            (void)rgb_led_set_green(true);
            if (!uart_recording_active)
            {
                const int pct_on = (int)lrintf(result.prob_light_on * 100.0f);
                const int len = snprintf(
                    line_buf,
                    sizeof(line_buf),
                    "VOICE_CMD:LIGHT_ON (conf=%d%% peak=%ddBFS)\n",
                    pct_on,
                    (int)result.peak_dbfs
                );
                if (len > 0)
                {
                    (void)serial_write_locked((const uint8_t *)line_buf, (size_t)len);
                }
            }
        }
        else if (result.command == KWS_CMD_LIGHT_OFF)
        {
            (void)rgb_led_set_green(false);
            if (!uart_recording_active)
            {
                const int pct_off = (int)lrintf(result.prob_light_off * 100.0f);
                const int len = snprintf(
                    line_buf,
                    sizeof(line_buf),
                    "VOICE_CMD:LIGHT_OFF (conf=%d%% peak=%ddBFS)\n",
                    pct_off,
                    (int)result.peak_dbfs
                );
                if (len > 0)
                {
                    (void)serial_write_locked((const uint8_t *)line_buf, (size_t)len);
                }
            }
        }
        else if (result.utterance_ended && !uart_recording_active)
        {
            const int pct_on = (int)lrintf(result.prob_light_on * 100.0f);
            const int pct_off = (int)lrintf(result.prob_light_off * 100.0f);
            const int len = snprintf(
                line_buf,
                sizeof(line_buf),
                "VOICE_HEARD:ignored (dur=%ums peak=%ddBFS on=%d%% off=%d%%)\n",
                (unsigned)result.duration_ms,
                (int)result.peak_dbfs,
                pct_on,
                pct_off
            );
            if (len > 0)
            {
                (void)serial_write_locked((const uint8_t *)line_buf, (size_t)len);
            }
        }
    }
}


/* ---------------------------------------------------------
   UART PROTOCOL: WAIT FOR RECORD & TRANSFER WAV PCM
   --------------------------------------------------------- */

static bool wait_for_record_command(void)
{
    char command[16];
    size_t index = 0;
    bool overflowed = false;
    TickType_t next_ready_message = xTaskGetTickCount();
    static const uint8_t ready_message[] = "READY\n";

    while (1)
    {
        uint8_t received;

        if ((int32_t)(xTaskGetTickCount() - next_ready_message) >= 0)
        {
            (void)serial_write_locked(ready_message, sizeof(ready_message) - 1);
            next_ready_message = xTaskGetTickCount() + pdMS_TO_TICKS(1000);
        }

        int length = uart_read_bytes(
            UART_PORT,
            &received,
            1,
            pdMS_TO_TICKS(100)
        );

        if (length <= 0)
        {
            continue;
        }

        if (received == '\r' || received == '\n')
        {
            if (overflowed)
            {
                index = 0;
                overflowed = false;
                continue;
            }

            if (index == 0)
            {
                continue;
            }

            command[index] = '\0';

            if (strcmp(command, "RECORD") == 0)
            {
                return true;
            }

            index = 0;
        }
        else if (!overflowed && index < sizeof(command) - 1)
        {
            command[index++] = (char)received;
        }
        else
        {
            overflowed = true;
        }
    }
}


static bool execute_host_recording_session(void)
{
    static const uint8_t recording_marker[] = "RECORDING\n";
    static const uint8_t start_marker[] = "PCMSTART\n";
    static const uint8_t end_marker[] = "PCMEND\n";

    uart_recording_active = true;
    (void)xStreamBufferReset(kws_stream_buf);

    /* Hold UART mutex across the entire capture + binary PCM transfer session. */
    if (xSemaphoreTake(uart_tx_mutex, pdMS_TO_TICKS(1000)) != pdTRUE)
    {
        uart_recording_active = false;
        return false;
    }

    bool ok = true;
    if (recording_buffer != NULL)
    {
        ok = serial_write_raw(recording_marker, sizeof(recording_marker) - 1) &&
             (uart_wait_tx_done(UART_PORT, pdMS_TO_TICKS(500)) == ESP_OK);
    }
    else
    {
        ok = serial_write_raw(start_marker, sizeof(start_marker) - 1);
    }

    if (ok)
    {
        /* Drain any stale completion token and trigger Core 0 quiet capture. */
        (void)xSemaphoreTake(record_done_sem, 0);
        (void)xSemaphoreGive(record_start_sem);

        /* Wait up to 15 seconds for the 10-second capture to finish. */
        if (xSemaphoreTake(record_done_sem, pdMS_TO_TICKS((RECORD_SECONDS + 5) * 1000)) != pdTRUE)
        {
            ok = false;
        }
        else if (!capture_record_ok)
        {
            ok = false;
        }
    }

    if (ok && recording_buffer != NULL)
    {
        ok = serial_write_raw(start_marker, sizeof(start_marker) - 1) &&
             serial_write_raw((const uint8_t *)recording_buffer, TOTAL_SAMPLES * sizeof(int16_t)) &&
             serial_write_raw(end_marker, sizeof(end_marker) - 1) &&
             (uart_wait_tx_done(UART_PORT, portMAX_DELAY) == ESP_OK);
    }
    else if (ok)
    {
        ok = serial_write_raw(end_marker, sizeof(end_marker) - 1) &&
             (uart_wait_tx_done(UART_PORT, portMAX_DELAY) == ESP_OK);
    }

    (void)xSemaphoreGive(uart_tx_mutex);

    kws_engine_reset_stream();
    (void)xStreamBufferReset(kws_stream_buf);
    uart_recording_active = false;
    return ok;
}


/* ---------------------------------------------------------
   MAIN APPLICATION
   --------------------------------------------------------- */

void app_main(void)
{
    /* Disable ESP-IDF logging because UART0 carries the binary audio protocol. */
    esp_log_level_set("*", ESP_LOG_NONE);

    uart_init();
    const bool rgb_ok = (rgb_led_init() == ESP_OK);
    if (rgb_ok)
    {
        /* Brief 250 ms green boot wink confirms RGB LED hardware is wired and active. */
        (void)rgb_led_set_green(true);
        vTaskDelay(pdMS_TO_TICKS(250));
        (void)rgb_led_set_green(false);
    }
    microphone_init();

    const size_t buffer_bytes = TOTAL_SAMPLES * sizeof(int16_t);
    recording_buffer = (int16_t *)heap_caps_malloc(
        buffer_bytes,
        MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT
    );
    if (recording_buffer == NULL)
    {
        recording_buffer = (int16_t *)malloc(buffer_bytes);
    }

    uart_tx_mutex = xSemaphoreCreateMutex();
    record_start_sem = xSemaphoreCreateBinary();
    record_done_sem = xSemaphoreCreateBinary();
    kws_stream_buf = xStreamBufferCreate(KWS_STREAM_BUF_BYTES, OUTPUT_CHUNK_SAMPLES * sizeof(int16_t));

    const bool kws_ready = kws_engine_init();

    {
        char boot_msg[96];
        const int n = snprintf(
            boot_msg,
            sizeof(boot_msg),
            "STATUS: KWS=%s RGB=%s BUF=%s (Say 'ESP light on' or 'ESP light off')\n",
            kws_ready ? "OK" : "ERR",
            rgb_ok ? "OK" : "ERR",
            (recording_buffer != NULL) ? "PSRAM" : "STREAM"
        );
        if (n > 0)
        {
            (void)serial_write_locked((const uint8_t *)boot_msg, (size_t)n);
        }
    }

    /* Core 0: Dedicated high-priority I2S capture & front-end DSP task (never blocked). */
    xTaskCreatePinnedToCore(
        audio_capture_task,
        "audio_cap",
        4096,
        NULL,
        6,
        NULL,
        0
    );

    /* Core 1: Asynchronous keyword-spotting & RGB LED control task. */
    if (kws_ready && kws_stream_buf != NULL)
    {
        xTaskCreatePinnedToCore(
            voice_command_kws_task,
            "kws_voice",
            6144,
            NULL,
            3,
            NULL,
            1
        );
    }

    while (1)
    {
        wait_for_record_command();

        if (!execute_host_recording_session())
        {
            static const uint8_t error_message[] = "PCMERROR\n";
            (void)serial_write_locked(error_message, sizeof(error_message) - 1);
        }
    }
}
