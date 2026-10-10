#ifndef SENSOR_NODE_WIFI_PROVISIONING_H
#define SENSOR_NODE_WIFI_PROVISIONING_H

#include <stdbool.h>
#include <stddef.h>

#include "esp_err.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"

#include "modules/provisioning_dns/provisioning_dns.h"
#include "modules/provisioning_http/provisioning_http.h"
#include "modules/receiver_credentials/receiver_credentials.h"
#include "modules/serial_control/serial_control.h"
#include "modules/wifi_credentials/wifi_credentials.h"
#include "modules/wifi_station/wifi_station.h"

#define WIFI_PROVISIONING_MAX_NETWORKS 24

typedef struct {
    bool provisioning_active;
    bool reboot_scheduled;
    bool paired;
    bool receiver_validation_active;
    char ap_ssid[WIFI_CREDENTIALS_MAX_SSID_LEN + 1];
    char receiver_id[RECEIVER_UUID_MAX_LENGTH + 1];
    char last_error[96];
    wifi_station_status_t station_status;
} wifi_provisioning_status_t;

typedef struct wifi_provisioning {
    wifi_station_t station;
    wifi_credentials_t saved_wifi_credentials;
    provisioning_http_server_t http_server;
    provisioning_dns_server_t dns_server;
    serial_control_t serial_control;
    SemaphoreHandle_t mutex;
    wifi_station_network_t cached_networks[WIFI_PROVISIONING_MAX_NETWORKS];
    size_t cached_network_count;
    TickType_t last_scan_ticks;
    bool provisioning_active;
    bool reboot_scheduled;
    bool connection_test_active;
    bool receiver_validation_active;
    receiver_credentials_t receiver_credentials;
    bool setup_expiry_task_started;
    bool setup_expired;
    char setup_password[17];
    char setup_token[33];
    char ap_ssid[WIFI_CREDENTIALS_MAX_SSID_LEN + 1];
    char last_error[96];
} wifi_provisioning_t;

esp_err_t wifi_provisioning_init(wifi_provisioning_t *provisioning);
// Split local configuration from services so microphone inference can start
// before the Wi-Fi driver. Calls must be ordered by the startup coordinator.
esp_err_t wifi_provisioning_init_state(wifi_provisioning_t *provisioning);
esp_err_t wifi_provisioning_start_services(wifi_provisioning_t *provisioning);
esp_err_t wifi_provisioning_load_saved(wifi_provisioning_t *provisioning, bool *configured);
esp_err_t wifi_provisioning_prepare(
    wifi_provisioning_t *provisioning,
    bool *configured);
esp_err_t wifi_provisioning_connect_saved(wifi_provisioning_t *provisioning);
esp_err_t wifi_provisioning_bootstrap(
    wifi_provisioning_t *provisioning,
    TickType_t station_timeout_ticks,
    bool *connected);
esp_err_t wifi_provisioning_get_status(wifi_provisioning_t *provisioning, wifi_provisioning_status_t *status);
esp_err_t wifi_provisioning_get_networks(
    wifi_provisioning_t *provisioning,
    wifi_station_network_t *networks,
    size_t max_networks,
    size_t *network_count);
esp_err_t wifi_provisioning_submit_credentials(
    wifi_provisioning_t *provisioning,
    const char *ssid,
    const char *password,
    const char *pairing_code);
esp_err_t wifi_provisioning_get_receiver_credentials(
    wifi_provisioning_t *provisioning,
    receiver_credentials_t *credentials);
esp_err_t wifi_provisioning_request_wifi_reset(wifi_provisioning_t *provisioning);
esp_err_t wifi_provisioning_request_factory_reset(wifi_provisioning_t *provisioning);

#endif  /* SENSOR_NODE_WIFI_PROVISIONING_H */
