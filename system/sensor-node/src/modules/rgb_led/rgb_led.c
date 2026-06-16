#include "modules/rgb_led/rgb_led.h"

#include "esp_check.h"
#include "led_strip.h"

static led_strip_handle_t rgb_led;
static bool rgb_led_ready;

void rgb_led_init(int gpio_num, uint32_t led_count)
{
    led_strip_config_t strip_config = {
        .strip_gpio_num = gpio_num,
        .max_leds = led_count,
    };
    led_strip_rmt_config_t rmt_config = {
        .resolution_hz = 10 * 1000 * 1000,
        .flags.with_dma = false,
    };

    ESP_ERROR_CHECK(led_strip_new_rmt_device(&strip_config, &rmt_config, &rgb_led));
    rgb_led_ready = true;
    rgb_led_clear();
}

void rgb_led_set_pixel(uint32_t index, uint8_t red, uint8_t green, uint8_t blue)
{
    ESP_ERROR_CHECK(rgb_led_ready ? ESP_OK : ESP_ERR_INVALID_STATE);
    ESP_ERROR_CHECK(led_strip_set_pixel(rgb_led, index, red, green, blue));
    ESP_ERROR_CHECK(led_strip_refresh(rgb_led));
}

void rgb_led_clear(void)
{
    ESP_ERROR_CHECK(rgb_led_ready ? ESP_OK : ESP_ERR_INVALID_STATE);
    ESP_ERROR_CHECK(led_strip_clear(rgb_led));
}

bool rgb_led_is_ready(void)
{
    return rgb_led_ready;
}
