#ifndef SENSOR_NODE_WIFI_STATION_H
#define SENSOR_NODE_WIFI_STATION_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "esp_event.h"
#include "esp_netif.h"
#include "esp_wifi.h"
#include "freertos/FreeRTOS.h"
#include "freertos/event_groups.h"
#include "freertos/semphr.h"

#include "modules/wifi_credentials/wifi_credentials.h"

typedef enum {
    WIFI_STATION_STATE_IDLE = 0,
    WIFI_STATION_STATE_CONNECTING,
    WIFI_STATION_STATE_CONNECTED,
    WIFI_STATION_STATE_FAILED,
    WIFI_STATION_STATE_PROVISIONING,
} wifi_station_state_t;

typedef struct {
    wifi_station_state_t state;
    wifi_err_reason_t last_disconnect_reason;
    bool connected;
    bool provisioning_ap_active;
    char last_error[96];
} wifi_station_status_t;

typedef struct {
    char ssid[WIFI_CREDENTIALS_MAX_SSID_LEN + 1];
    int8_t rssi;
    wifi_auth_mode_t authmode;
    uint8_t channel;
} wifi_station_network_t;

typedef struct {
    EventGroupHandle_t event_group;
    SemaphoreHandle_t mutex;
    esp_netif_t *sta_netif;
    esp_netif_t *ap_netif;
    esp_event_handler_instance_t wifi_event_instance;
    esp_event_handler_instance_t ip_event_instance;
    wifi_station_status_t status;
    bool initialized;
    bool started;
    bool auto_reconnect;
    bool using_ap_hint;
    char ap_ssid[WIFI_CREDENTIALS_MAX_SSID_LEN + 1];
} wifi_station_t;

esp_err_t wifi_station_init(wifi_station_t *station);
void wifi_station_stop_driver(wifi_station_t *station);
esp_err_t wifi_station_connect(wifi_station_t *station, const wifi_credentials_t *credentials);
bool wifi_station_wait_until_connected(wifi_station_t *station, TickType_t timeout_ticks);
void wifi_station_disconnect(wifi_station_t *station);
esp_err_t wifi_station_start_provisioning_ap(
    wifi_station_t *station,
    char *password,
    size_t password_size,
    char *ap_ssid_buffer,
    size_t ap_ssid_buffer_size);
esp_err_t wifi_station_scan_networks(
    wifi_station_t *station,
    wifi_station_network_t *networks,
    size_t max_networks,
    size_t *network_count);
void wifi_station_get_status(wifi_station_t *station, wifi_station_status_t *status);
const char *wifi_station_state_to_string(wifi_station_state_t state);
const char *wifi_station_disconnect_reason_to_string(wifi_err_reason_t reason);

#endif  /* SENSOR_NODE_WIFI_STATION_H */
