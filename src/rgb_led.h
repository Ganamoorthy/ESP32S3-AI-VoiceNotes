#pragma once

#include <stdbool.h>
#include <stdint.h>
#include "esp_err.h"

/*
   ESP32-S3-DevKitC-1 v1.0 / N16R8 wires the built-in addressable WS2812 RGB LED
   to GPIO 48, while DevKitC-1 v1.1 wires it to GPIO 38. Neither pin conflicts
   with I2S (GPIO 4/5/6), UART0 (GPIO 43/44), or Octal PSRAM (GPIO 26..37), so
   driving both ensures plug-and-play operation across DevKitC-1 revisions.
*/
#define RGB_LED_PRIMARY_GPIO    48
#define RGB_LED_SECONDARY_GPIO  38

esp_err_t rgb_led_init(void);
esp_err_t rgb_led_set_color(uint8_t red, uint8_t green, uint8_t blue);
esp_err_t rgb_led_set_green(bool on);
bool rgb_led_is_on(void);
