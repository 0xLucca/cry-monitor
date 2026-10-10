// Diagnostic-only image: simulate missing Wi-Fi in RAM and block credential saves.
// Link with --wrap for wifi_credentials_load, wifi_credentials_save, and receiver_credentials_save.
#include <stdio.h>
#include <string.h>
#include "esp_check.h"
#include "esp_wifi.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "nvs_flash.h"
#include "modules/wifi_provisioning/wifi_provisioning.h"

static wifi_provisioning_t provisioning;

esp_err_t __real_wifi_credentials_load(wifi_credentials_t *credentials);

esp_err_t __wrap_wifi_credentials_load(wifi_credentials_t *credentials)
{
    memset(credentials, 0, sizeof(*credentials));
    return ESP_ERR_NVS_NOT_FOUND;
}

esp_err_t __wrap_wifi_credentials_save(const wifi_credentials_t *credentials)
{
    (void) credentials;
    return ESP_ERR_NOT_SUPPORTED;
}

esp_err_t __wrap_receiver_credentials_save(const receiver_credentials_t *credentials)
{
    (void) credentials;
    return ESP_ERR_NOT_SUPPORTED;
}

void app_main(void)
{
    wifi_credentials_t saved = {0};
    bool connected = false;
    setvbuf(stdout, NULL, _IONBF, 0);
    ESP_ERROR_CHECK(nvs_flash_init());
    ESP_ERROR_CHECK(__real_wifi_credentials_load(&saved));
    ESP_ERROR_CHECK(wifi_provisioning_init(&provisioning));
    ESP_ERROR_CHECK(wifi_provisioning_bootstrap(&provisioning, 0, &connected));
    // Retain APSTA and use RAM-only station config for a LAN-interface rejection test.
    wifi_config_t wifi = {0};
    memcpy(wifi.sta.ssid, saved.ssid, strlen(saved.ssid));
    memcpy(wifi.sta.password, saved.password, strlen(saved.password));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_STA, &wifi));
    ESP_ERROR_CHECK(esp_wifi_connect());
    printf("STATUS:SECURITY_SETUP_TEST_READY CREDENTIAL_SAVES:DISABLED\n");
    while (!provisioning.setup_expired) {
        vTaskDelay(pdMS_TO_TICKS(1000));
    }
    vTaskDelay(pdMS_TO_TICKS(1000));
    printf("STATUS:SECURITY_SETUP_TEST_EXPIRED HTTP_STOPPED:%d WIFI_STOPPED:%d\n",
        provisioning.http_server.handle == NULL, !provisioning.station.started);
    while (true) {
        vTaskDelay(pdMS_TO_TICKS(1000));
    }
}
