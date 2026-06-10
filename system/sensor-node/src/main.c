#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "led_strip.h"

static const char *TAG = "sensor_node";

#define RGB_LED_GPIO 48
#define RGB_LED_COUNT 1
#define COLOR_STEP_DELAY_MS 500

typedef struct {
    uint8_t red;
    uint8_t green;
    uint8_t blue;
    const char *name;
} rgb_color_t;

static const rgb_color_t COLOR_SEQUENCE[] = {
    {.red = 32, .green = 0, .blue = 0, .name = "red"},
    {.red = 0, .green = 32, .blue = 0, .name = "green"},
    {.red = 0, .green = 0, .blue = 32, .name = "blue"},
    {.red = 32, .green = 32, .blue = 0, .name = "yellow"},
    {.red = 0, .green = 32, .blue = 32, .name = "cyan"},
    {.red = 32, .green = 0, .blue = 32, .name = "magenta"},
    {.red = 32, .green = 32, .blue = 32, .name = "white"},
};

static led_strip_handle_t rgb_led;

static void configure_rgb_led(void)
{
    led_strip_config_t strip_config = {
        .strip_gpio_num = RGB_LED_GPIO,
        .max_leds = RGB_LED_COUNT,
    };
    led_strip_rmt_config_t rmt_config = {
        .resolution_hz = 10 * 1000 * 1000,
        .flags.with_dma = false,
    };

    ESP_LOGI(TAG, "Configuring onboard RGB LED on GPIO %d", RGB_LED_GPIO);
    ESP_ERROR_CHECK(led_strip_new_rmt_device(&strip_config, &rmt_config, &rgb_led));
    ESP_ERROR_CHECK(led_strip_clear(rgb_led));
}

void app_main(void)
{
    size_t color_index = 0;

    configure_rgb_led();

    ESP_LOGI(TAG, "Starting RGB color loop");

    while (1) {
        const rgb_color_t *color = &COLOR_SEQUENCE[color_index];

        ESP_LOGI(TAG, "Showing %s", color->name);
        ESP_ERROR_CHECK(led_strip_set_pixel(rgb_led, 0, color->red, color->green, color->blue));
        ESP_ERROR_CHECK(led_strip_refresh(rgb_led));

        color_index = (color_index + 1) % (sizeof(COLOR_SEQUENCE) / sizeof(COLOR_SEQUENCE[0]));
        vTaskDelay(pdMS_TO_TICKS(COLOR_STEP_DELAY_MS));
    }
}
