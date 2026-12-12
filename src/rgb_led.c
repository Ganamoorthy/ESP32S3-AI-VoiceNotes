#include "rgb_led.h"

#include <stddef.h>
#include "driver/gpio.h"
#include "driver/rmt_common.h" /* IWYU pragma: keep */
#include "driver/rmt_encoder.h"
#include "driver/rmt_tx.h"
#include "hal/rmt_types.h" /* IWYU pragma: keep */

/* 10 MHz RMT tick = 0.1 us resolution for exact WS2812B/SK6812 pulse timing. */
#define WS2812_RMT_RESOLUTION_HZ    10000000U
#define WS2812_MEM_BLOCK_SYMBOLS    48U
#define WS2812_BITS_PER_PIXEL       24U
#define WS2812_TOTAL_SYMBOLS        (WS2812_BITS_PER_PIXEL + 1U)

/* WS2812 timing in 0.1 us ticks: T0H=0.4us (4), T0L=0.85us (8), T1H=0.8us (8), T1L=0.45us (4). */
#define WS2812_T0H_TICKS            4U
#define WS2812_T0L_TICKS            8U
#define WS2812_T1H_TICKS            8U
#define WS2812_T1L_TICKS            4U
#define WS2812_RESET_HALF_TICKS     400U /* 40 us + 40 us = 80 us latch reset (>50 us spec) */

#define RGB_LED_GREEN_BRIGHTNESS    64U
#define RGB_LED_MAX_CHANNELS        2U

static rmt_channel_handle_t led_channels[RGB_LED_MAX_CHANNELS];
static size_t active_channel_count = 0;
static rmt_encoder_handle_t copy_encoder = NULL;
static rmt_symbol_word_t ws2812_frame[WS2812_TOTAL_SYMBOLS];
static bool led_state_on = false;


static void encode_ws2812_grb(uint8_t red, uint8_t green, uint8_t blue)
{
    /* Addressable WS2812/SK6812 pixels expect 24-bit color in G-R-B MSB-first order. */
    const uint32_t grb = ((uint32_t)green << 16) | ((uint32_t)red << 8) | (uint32_t)blue;

    for (size_t bit = 0; bit < WS2812_BITS_PER_PIXEL; bit++)
    {
        const bool is_one = ((grb >> (23U - bit)) & 0x01U) != 0U;
        if (is_one)
        {
            ws2812_frame[bit] = (rmt_symbol_word_t){
                .duration0 = WS2812_T1H_TICKS,
                .level0 = 1U,
                .duration1 = WS2812_T1L_TICKS,
                .level1 = 0U,
            };
        }
        else
        {
            ws2812_frame[bit] = (rmt_symbol_word_t){
                .duration0 = WS2812_T0H_TICKS,
                .level0 = 1U,
                .duration1 = WS2812_T0L_TICKS,
                .level1 = 0U,
            };
        }
    }

    ws2812_frame[WS2812_BITS_PER_PIXEL] = (rmt_symbol_word_t){
        .duration0 = WS2812_RESET_HALF_TICKS,
        .level0 = 0U,
        .duration1 = WS2812_RESET_HALF_TICKS,
        .level1 = 0U,
    };
}


esp_err_t rgb_led_init(void)
{
    if (copy_encoder != NULL)
    {
        return ESP_OK;
    }

    const rmt_copy_encoder_config_t encoder_cfg = {};
    esp_err_t err = rmt_new_copy_encoder(&encoder_cfg, &copy_encoder);
    if (err != ESP_OK)
    {
        return err;
    }

    const gpio_num_t candidate_gpios[RGB_LED_MAX_CHANNELS] = {
        (gpio_num_t)RGB_LED_PRIMARY_GPIO,
        (gpio_num_t)RGB_LED_SECONDARY_GPIO,
    };

    active_channel_count = 0;
    for (size_t i = 0; i < RGB_LED_MAX_CHANNELS; i++)
    {
        const rmt_tx_channel_config_t tx_cfg = {
            .gpio_num = candidate_gpios[i],
            .clk_src = RMT_CLK_SRC_DEFAULT,
            .resolution_hz = WS2812_RMT_RESOLUTION_HZ,
            .mem_block_symbols = WS2812_MEM_BLOCK_SYMBOLS,
            .trans_queue_depth = 2,
            .intr_priority = 0,
            .flags = {
                .invert_out = 0,
                .with_dma = 0,
                .allow_pd = 0,
                .init_level = 0,
            },
        };

        rmt_channel_handle_t chan = NULL;
        if (rmt_new_tx_channel(&tx_cfg, &chan) == ESP_OK)
        {
            if (rmt_enable(chan) == ESP_OK)
            {
                led_channels[active_channel_count++] = chan;
            }
            else
            {
                (void)rmt_del_channel(chan);
            }
        }
    }

    if (active_channel_count == 0)
    {
        return ESP_FAIL;
    }

    led_state_on = false;
    return rgb_led_set_color(0, 0, 0);
}


esp_err_t rgb_led_set_color(uint8_t red, uint8_t green, uint8_t blue)
{
    if (copy_encoder == NULL || active_channel_count == 0)
    {
        return ESP_ERR_INVALID_STATE;
    }

    encode_ws2812_grb(red, green, blue);

    const rmt_transmit_config_t tx_config = {
        .loop_count = 0,
        .flags = {
            .eot_level = 0,
            .queue_nonblocking = 0,
        },
    };

    esp_err_t result = ESP_OK;
    for (size_t i = 0; i < active_channel_count; i++)
    {
        esp_err_t err = rmt_transmit(
            led_channels[i],
            copy_encoder,
            ws2812_frame,
            sizeof(ws2812_frame),
            &tx_config
        );
        if (err == ESP_OK)
        {
            err = rmt_tx_wait_all_done(led_channels[i], 50);
        }
        if (err != ESP_OK)
        {
            result = err;
        }
    }

    return result;
}


esp_err_t rgb_led_set_green(bool on)
{
    led_state_on = on;
    if (on)
    {
        return rgb_led_set_color(0U, RGB_LED_GREEN_BRIGHTNESS, 0U);
    }
    return rgb_led_set_color(0U, 0U, 0U);
}


bool rgb_led_is_on(void)
{
    return led_state_on;
}
