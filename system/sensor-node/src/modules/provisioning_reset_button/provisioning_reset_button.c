#include "modules/provisioning_reset_button/provisioning_reset_button.h"

#include <stdbool.h>

#include "driver/gpio.h"
#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#include "modules/rgb_led/rgb_led.h"

static const char *TAG = "provisioning_button";

#define WIFI_RESET_THRESHOLD_MS 3000
#define FACTORY_RESET_THRESHOLD_MS 10000
#define POLL_INTERVAL_MS 50

static void reset_button_task(void *context)
{
    wifi_provisioning_t *provisioning = context;
    TickType_t pressed_at = 0;
    bool was_pressed = false;
    bool wifi_feedback = false;
    bool factory_feedback = false;

    while (true) {
        bool pressed = gpio_get_level(SENSOR_NODE_RESET_BUTTON_GPIO) == 0;
        TickType_t now = xTaskGetTickCount();
        if (pressed && !was_pressed) {
            pressed_at = now;
            wifi_feedback = false;
            factory_feedback = false;
        }
        if (pressed) {
            uint32_t held_ms = pdTICKS_TO_MS(now - pressed_at);
            if (held_ms >= FACTORY_RESET_THRESHOLD_MS && !factory_feedback) {
                rgb_led_set_pixel(0, 32, 0, 32);
                factory_feedback = true;
                ESP_LOGW(TAG, "Release now to clear Wi-Fi and receiver pairing");
            } else if (held_ms >= WIFI_RESET_THRESHOLD_MS && !wifi_feedback) {
                rgb_led_set_pixel(0, 32, 14, 0);
                wifi_feedback = true;
                ESP_LOGW(TAG, "Release now to clear Wi-Fi only");
            }
        } else if (was_pressed) {
            uint32_t held_ms = pdTICKS_TO_MS(now - pressed_at);
            if (held_ms >= FACTORY_RESET_THRESHOLD_MS) {
                wifi_provisioning_request_factory_reset(provisioning);
            } else if (held_ms >= WIFI_RESET_THRESHOLD_MS) {
                wifi_provisioning_request_wifi_reset(provisioning);
            } else {
                ESP_LOGI(TAG, "Reset button released before the 3-second threshold");
            }
        }
        was_pressed = pressed;
        vTaskDelay(pdMS_TO_TICKS(POLL_INTERVAL_MS));
    }
}

esp_err_t provisioning_reset_button_start(wifi_provisioning_t *provisioning)
{
    if (provisioning == NULL || SENSOR_NODE_RESET_BUTTON_GPIO < 0) {
        return ESP_ERR_INVALID_ARG;
    }
    gpio_config_t config = {
        .pin_bit_mask = 1ULL << SENSOR_NODE_RESET_BUTTON_GPIO,
        .mode = GPIO_MODE_INPUT,
        .pull_up_en = GPIO_PULLUP_ENABLE,
        .pull_down_en = GPIO_PULLDOWN_DISABLE,
        .intr_type = GPIO_INTR_DISABLE,
    };
    esp_err_t result = gpio_config(&config);
    if (result != ESP_OK) {
        return result;
    }
    if (xTaskCreate(reset_button_task, "provision_reset", 3072, provisioning, 3, NULL) != pdPASS) {
        return ESP_ERR_NO_MEM;
    }
    ESP_LOGI(
        TAG,
        "GPIO%d reset enabled: hold 3 seconds for Wi-Fi reset, 10 seconds for factory reset",
        SENSOR_NODE_RESET_BUTTON_GPIO);
    return ESP_OK;
}
