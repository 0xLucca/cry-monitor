#include "driver/gpio.h"
#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

static const char *TAG = "sensor_node";

#define LED_GPIO GPIO_NUM_2
#define BLINK_INTERVAL_MS 1000

void app_main(void)
{
    int led_on = 0;

    gpio_reset_pin(LED_GPIO);
    gpio_set_direction(LED_GPIO, GPIO_MODE_OUTPUT);
    gpio_set_level(LED_GPIO, 0);

    ESP_LOGI(TAG, "Starting blink app on GPIO %d", LED_GPIO);

    while (1) {
        led_on = !led_on;
        gpio_set_level(LED_GPIO, led_on);
        vTaskDelay(pdMS_TO_TICKS(BLINK_INTERVAL_MS));
    }
}
