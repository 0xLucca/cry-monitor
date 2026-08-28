#include <stdbool.h>
#include <stdio.h>

#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "nvs_flash.h"

#include "modules/provisioning_reset_button/provisioning_reset_button.h"
#include "modules/receiver_connection/receiver_connection.h"
#include "modules/rgb_led/rgb_led.h"
#include "modules/wifi_provisioning/wifi_provisioning.h"

static const char *TAG = "secure_connectivity";

#define RGB_LED_GPIO 48
#define RGB_LED_COUNT 1
#define INITIAL_RETRY_MS 1000
#define MAX_RETRY_MS 30000
#define SUCCESS_INTERVAL_MS 10000

static wifi_provisioning_t provisioning;

void app_main(void)
{
    bool wifi_ready = false;
    receiver_credentials_t receiver = {0};
    uint32_t retry_ms = INITIAL_RETRY_MS;
    esp_err_t nvs_result;

    setvbuf(stdout, NULL, _IONBF, 0);
    rgb_led_init(RGB_LED_GPIO, RGB_LED_COUNT);
    rgb_led_set_pixel(0, 0, 0, 0);

    nvs_result = nvs_flash_init();
    if (nvs_result == ESP_ERR_NVS_NO_FREE_PAGES || nvs_result == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        nvs_result = nvs_flash_init();
    }
    ESP_ERROR_CHECK(nvs_result);

    ESP_LOGW(TAG, "Laboratory prototype: setup AP uses the shared sensornode-setup password");
    ESP_ERROR_CHECK(wifi_provisioning_init(&provisioning));
    ESP_ERROR_CHECK(provisioning_reset_button_start(&provisioning));
    ESP_ERROR_CHECK(wifi_provisioning_bootstrap(&provisioning, pdMS_TO_TICKS(30000), &wifi_ready));

    if (!wifi_ready) {
        wifi_provisioning_status_t status = {0};
        ESP_ERROR_CHECK(wifi_provisioning_get_status(&provisioning, &status));
        if (status.provisioning_active) {
            ESP_LOGI(TAG, "Provisioning portal is active; connect to the sensor setup AP");
            while (true) {
                vTaskDelay(pdMS_TO_TICKS(1000));
            }
        }
        ESP_LOGW(TAG, "Configured Wi-Fi is unavailable; retrying without exposing the portal");
        while (!wifi_station_wait_until_connected(&provisioning.station, pdMS_TO_TICKS(5000))) {
            ESP_LOGW(TAG, "Wi-Fi remains unavailable; pairing state is preserved");
        }
    }

    ESP_ERROR_CHECK(wifi_provisioning_get_receiver_credentials(&provisioning, &receiver));
    while (true) {
        char error[128] = {0};
        esp_err_t result = receiver_connection_ping(&receiver, error, sizeof(error));
        if (result == ESP_OK) {
            printf("STATUS:CMO1_OK receiver_id=%s address=%s port=%u\n",
                receiver.receiver_id, receiver.last_address, receiver.port);
            rgb_led_set_pixel(0, 0, 24, 0);
            retry_ms = INITIAL_RETRY_MS;
            vTaskDelay(pdMS_TO_TICKS(SUCCESS_INTERVAL_MS));
        } else {
            printf("STATUS:CMO1_RETRY error=%s retry_ms=%lu\n",
                error[0] == '\0' ? esp_err_to_name(result) : error,
                (unsigned long) retry_ms);
            rgb_led_set_pixel(0, 24, 0, 0);
            vTaskDelay(pdMS_TO_TICKS(retry_ms));
            retry_ms = retry_ms >= MAX_RETRY_MS / 2U ? MAX_RETRY_MS : retry_ms * 2U;
        }
    }
}
