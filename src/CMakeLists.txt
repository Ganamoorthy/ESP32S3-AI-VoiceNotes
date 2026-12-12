idf_component_register(
    SRCS "main.c" "rgb_led.c" "kws_engine.c"
    INCLUDE_DIRS "."
    REQUIRES esp_driver_i2s esp_driver_uart esp_driver_gpio esp_driver_rmt heap
)
