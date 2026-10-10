#include "modules/wifi_station/wifi_station.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "esp_check.h"
#include "esp_log.h"
#include "esp_random.h"
#include "esp_mac.h"

static const char *TAG = "wifi_station";

#define WIFI_STATION_CONNECTED_BIT BIT0
#define WIFI_PROVISIONING_AP_CHANNEL 1
#define WIFI_PROVISIONING_MAX_CONNECTIONS 4

static void wifi_station_lock(wifi_station_t *station)
{
    if (station != NULL && station->mutex != NULL) {
        xSemaphoreTake(station->mutex, portMAX_DELAY);
    }
}

static void wifi_station_unlock(wifi_station_t *station)
{
    if (station != NULL && station->mutex != NULL) {
        xSemaphoreGive(station->mutex);
    }
}

static void wifi_station_set_error_locked(wifi_station_t *station, const char *message)
{
    if (station == NULL) {
        return;
    }

    if (message == NULL) {
        station->status.last_error[0] = '\0';
        return;
    }

    snprintf(station->status.last_error, sizeof(station->status.last_error), "%s", message);
}

static esp_err_t wifi_station_ensure_started(wifi_station_t *station)
{
    if (station->started) {
        return ESP_OK;
    }

    ESP_RETURN_ON_ERROR(esp_wifi_start(), TAG, "Failed to start Wi-Fi");
    station->started = true;
    return ESP_OK;
}

static int wifi_station_compare_by_rssi(const void *left, const void *right)
{
    const wifi_ap_record_t *left_record = (const wifi_ap_record_t *) left;
    const wifi_ap_record_t *right_record = (const wifi_ap_record_t *) right;

    return (int) right_record->rssi - (int) left_record->rssi;
}

static void wifi_station_event_handler(
    void *arg,
    esp_event_base_t event_base,
    int32_t event_id,
    void *event_data)
{
    wifi_station_t *station = (wifi_station_t *) arg;

    if (station == NULL) {
        return;
    }

    if (event_base == WIFI_EVENT && event_id == WIFI_EVENT_STA_START) {
        wifi_station_lock(station);
        station->status.state = WIFI_STATION_STATE_CONNECTING;
        wifi_station_set_error_locked(station, NULL);
        wifi_station_unlock(station);
        ESP_LOGI(TAG, "Wi-Fi station started");
        return;
    }

    if (event_base == WIFI_EVENT && event_id == WIFI_EVENT_STA_DISCONNECTED) {
        wifi_event_sta_disconnected_t *event = (wifi_event_sta_disconnected_t *) event_data;
        const char *reason_text = wifi_station_disconnect_reason_to_string(event->reason);

        xEventGroupClearBits(station->event_group, WIFI_STATION_CONNECTED_BIT);
        wifi_station_lock(station);
        station->status.connected = false;
        station->status.state = WIFI_STATION_STATE_FAILED;
        station->status.last_disconnect_reason = event->reason;
        snprintf(
            station->status.last_error,
            sizeof(station->status.last_error),
            "Disconnected: %s (%d)",
            reason_text,
            (int) event->reason);
        wifi_station_unlock(station);

        ESP_LOGW(TAG, "Wi-Fi disconnected: reason=%d (%s)", event->reason, reason_text);
        if (station->auto_reconnect) {
            wifi_station_lock(station);
            station->status.state = WIFI_STATION_STATE_CONNECTING;
            wifi_station_unlock(station);
            esp_wifi_connect();
        }
        return;
    }

    if (event_base == IP_EVENT && event_id == IP_EVENT_STA_GOT_IP) {
        ip_event_got_ip_t *event = (ip_event_got_ip_t *) event_data;

        xEventGroupSetBits(station->event_group, WIFI_STATION_CONNECTED_BIT);
        wifi_station_lock(station);
        station->status.connected = true;
        station->status.state = WIFI_STATION_STATE_CONNECTED;
        station->status.last_disconnect_reason = WIFI_REASON_UNSPECIFIED;
        wifi_station_set_error_locked(station, NULL);
        wifi_station_unlock(station);
        ESP_LOGI(TAG, "Wi-Fi connected, IP=" IPSTR, IP2STR(&event->ip_info.ip));
    }
}

esp_err_t wifi_station_init(wifi_station_t *station)
{
    wifi_init_config_t wifi_init_cfg = WIFI_INIT_CONFIG_DEFAULT();
    esp_err_t result = ESP_OK;

    if (station == NULL) {
        return ESP_ERR_INVALID_ARG;
    }

    memset(station, 0, sizeof(*station));

    station->event_group = xEventGroupCreate();
    station->mutex = xSemaphoreCreateMutex();
    if (station->event_group == NULL || station->mutex == NULL) {
        return ESP_ERR_NO_MEM;
    }

    result = esp_netif_init();
    if (result != ESP_OK && result != ESP_ERR_INVALID_STATE) {
        return result;
    }

    result = esp_event_loop_create_default();
    if (result != ESP_OK && result != ESP_ERR_INVALID_STATE) {
        return result;
    }

    station->sta_netif = esp_netif_create_default_wifi_sta();
    station->ap_netif = esp_netif_create_default_wifi_ap();
    ESP_RETURN_ON_FALSE(
        station->sta_netif != NULL && station->ap_netif != NULL,
        ESP_ERR_NO_MEM,
        TAG,
        "Failed to create default Wi-Fi netifs");

    ESP_RETURN_ON_ERROR(esp_wifi_init(&wifi_init_cfg), TAG, "Failed to initialize Wi-Fi");
    ESP_RETURN_ON_ERROR(esp_wifi_set_storage(WIFI_STORAGE_RAM), TAG, "Failed to set Wi-Fi storage");
    ESP_RETURN_ON_ERROR(
        esp_event_handler_instance_register(
            WIFI_EVENT,
            ESP_EVENT_ANY_ID,
            &wifi_station_event_handler,
            station,
            &station->wifi_event_instance),
        TAG,
        "Failed to register Wi-Fi event handler");
    ESP_RETURN_ON_ERROR(
        esp_event_handler_instance_register(
            IP_EVENT,
            IP_EVENT_STA_GOT_IP,
            &wifi_station_event_handler,
            station,
            &station->ip_event_instance),
        TAG,
        "Failed to register IP event handler");
    ESP_RETURN_ON_ERROR(esp_wifi_set_mode(WIFI_MODE_STA), TAG, "Failed to enter STA mode");

    station->status.state = WIFI_STATION_STATE_IDLE;
    station->initialized = true;
    return ESP_OK;
}

esp_err_t wifi_station_connect(wifi_station_t *station, const wifi_credentials_t *credentials)
{
    wifi_config_t wifi_cfg = {
        .sta = {
            .scan_method = WIFI_ALL_CHANNEL_SCAN,
            .failure_retry_cnt = 5,
        },
    };

    if (station == NULL || credentials == NULL || !credentials->valid) {
        return ESP_ERR_INVALID_ARG;
    }

    memcpy(wifi_cfg.sta.ssid, credentials->ssid, strlen(credentials->ssid));
    memcpy(wifi_cfg.sta.password, credentials->password, strlen(credentials->password) + 1U);

    station->auto_reconnect = true;
    xEventGroupClearBits(station->event_group, WIFI_STATION_CONNECTED_BIT);

    ESP_RETURN_ON_ERROR(
        esp_wifi_set_mode(station->status.provisioning_ap_active ? WIFI_MODE_APSTA : WIFI_MODE_STA),
        TAG,
        "Failed to set Wi-Fi mode for connection");
    ESP_RETURN_ON_ERROR(wifi_station_ensure_started(station), TAG, "Failed to ensure Wi-Fi start");
    esp_wifi_disconnect();
    ESP_RETURN_ON_ERROR(esp_wifi_set_config(WIFI_IF_STA, &wifi_cfg), TAG, "Failed to configure STA");

    wifi_station_lock(station);
    station->status.connected = false;
    station->status.state = WIFI_STATION_STATE_CONNECTING;
    station->status.last_disconnect_reason = WIFI_REASON_UNSPECIFIED;
    wifi_station_set_error_locked(station, NULL);
    wifi_station_unlock(station);

    ESP_LOGI(TAG, "Connecting to Wi-Fi SSID '%s'", credentials->ssid);
    return esp_wifi_connect();
}

void wifi_station_stop_driver(wifi_station_t *station)
{
    if (station == NULL || !station->initialized || !station->started) {
        return;
    }

    station->auto_reconnect = false;
    xEventGroupClearBits(station->event_group, WIFI_STATION_CONNECTED_BIT);
    esp_wifi_stop();
    station->started = false;
}

bool wifi_station_wait_until_connected(wifi_station_t *station, TickType_t timeout_ticks)
{
    EventBits_t bits = 0;

    if (station == NULL || station->event_group == NULL) {
        return false;
    }

    bits = xEventGroupWaitBits(
        station->event_group,
        WIFI_STATION_CONNECTED_BIT,
        pdFALSE,
        pdFALSE,
        timeout_ticks);

    return (bits & WIFI_STATION_CONNECTED_BIT) != 0;
}

void wifi_station_disconnect(wifi_station_t *station)
{
    if (station == NULL || !station->initialized) {
        return;
    }

    station->auto_reconnect = false;
    xEventGroupClearBits(station->event_group, WIFI_STATION_CONNECTED_BIT);
    if (station->started) {
        esp_wifi_disconnect();
    }
}

esp_err_t wifi_station_start_provisioning_ap(
    wifi_station_t *station,
    char *password,
    size_t password_size,
    char *ap_ssid_buffer,
    size_t ap_ssid_buffer_size)
{
    uint8_t mac[6] = {0};
    wifi_config_t ap_cfg = {
        .ap = {
            .channel = WIFI_PROVISIONING_AP_CHANNEL,
            .max_connection = WIFI_PROVISIONING_MAX_CONNECTIONS,
            .authmode = WIFI_AUTH_WPA2_PSK,
            .pmf_cfg = {
                .required = false,
            },
        },
    };

    if (station == NULL || password == NULL || password_size < 17 || ap_ssid_buffer == NULL || ap_ssid_buffer_size == 0) {
        return ESP_ERR_INVALID_ARG;
    }

    if (password[0] == '\0') {
        // Start the radio before drawing entropy; do not open an unconfigured AP.
        ESP_RETURN_ON_ERROR(esp_wifi_set_mode(WIFI_MODE_STA), TAG, "Failed to start setup entropy source");
        ESP_RETURN_ON_ERROR(wifi_station_ensure_started(station), TAG, "Failed to start Wi-Fi");
        uint8_t random_bytes[8];
        esp_fill_random(random_bytes, sizeof(random_bytes));
        for (size_t index = 0; index < sizeof(random_bytes); ++index) {
            snprintf(password + index * 2U, password_size - index * 2U, "%02x", random_bytes[index]);
        }
    }

    ESP_RETURN_ON_ERROR(esp_read_mac(mac, ESP_MAC_WIFI_SOFTAP), TAG, "Failed to read Wi-Fi MAC");
    snprintf(
        station->ap_ssid,
        sizeof(station->ap_ssid),
        "SensorNode-Setup-%02X%02X",
        mac[4],
        mac[5]);
    memcpy(ap_cfg.ap.ssid, station->ap_ssid, strlen(station->ap_ssid) + 1U);
    memcpy(ap_cfg.ap.password, password, strlen(password) + 1U);
    ap_cfg.ap.ssid_len = strlen(station->ap_ssid);

    station->auto_reconnect = false;
    ESP_RETURN_ON_ERROR(esp_wifi_set_mode(WIFI_MODE_APSTA), TAG, "Failed to enter APSTA mode");
    ESP_RETURN_ON_ERROR(esp_wifi_set_config(WIFI_IF_AP, &ap_cfg), TAG, "Failed to configure SoftAP");
    ESP_RETURN_ON_ERROR(wifi_station_ensure_started(station), TAG, "Failed to ensure Wi-Fi start");

    wifi_station_lock(station);
    station->status.state = WIFI_STATION_STATE_PROVISIONING;
    station->status.provisioning_ap_active = true;
    station->status.connected = false;
    wifi_station_unlock(station);

    snprintf(ap_ssid_buffer, ap_ssid_buffer_size, "%s", station->ap_ssid);
    ESP_LOGI(TAG, "Provisioning AP ready: SSID=%s", station->ap_ssid);
    return ESP_OK;
}

esp_err_t wifi_station_scan_networks(
    wifi_station_t *station,
    wifi_station_network_t *networks,
    size_t max_networks,
    size_t *network_count)
{
    wifi_ap_record_t *records = NULL;
    uint16_t ap_count = 0;
    size_t output_count = 0;
    esp_err_t result = ESP_OK;

    if (station == NULL || networks == NULL || max_networks == 0 || network_count == NULL) {
        return ESP_ERR_INVALID_ARG;
    }

    *network_count = 0;

    ESP_RETURN_ON_ERROR(wifi_station_ensure_started(station), TAG, "Failed to ensure Wi-Fi start for scan");
    ESP_RETURN_ON_ERROR(esp_wifi_scan_start(NULL, true), TAG, "Failed to scan for Wi-Fi networks");
    ESP_RETURN_ON_ERROR(esp_wifi_scan_get_ap_num(&ap_count), TAG, "Failed to read Wi-Fi scan count");
    if (ap_count == 0) {
        return ESP_OK;
    }

    records = calloc(ap_count, sizeof(*records));
    ESP_RETURN_ON_FALSE(records != NULL, ESP_ERR_NO_MEM, TAG, "Failed to allocate scan records");

    result = esp_wifi_scan_get_ap_records(&ap_count, records);
    if (result != ESP_OK) {
        free(records);
        return result;
    }

    qsort(records, ap_count, sizeof(*records), wifi_station_compare_by_rssi);

    for (uint16_t index = 0; index < ap_count && output_count < max_networks; ++index) {
        bool duplicate = false;
        size_t ssid_length = strnlen((const char *) records[index].ssid, sizeof(records[index].ssid));

        if (ssid_length == 0) {
            continue;
        }

        for (size_t existing = 0; existing < output_count; ++existing) {
            if (strncmp(networks[existing].ssid, (const char *) records[index].ssid, sizeof(networks[existing].ssid)) == 0) {
                duplicate = true;
                break;
            }
        }

        if (duplicate) {
            continue;
        }

        snprintf(networks[output_count].ssid, sizeof(networks[output_count].ssid), "%s", (const char *) records[index].ssid);
        networks[output_count].rssi = records[index].rssi;
        networks[output_count].authmode = records[index].authmode;
        networks[output_count].channel = records[index].primary;
        output_count++;
    }

    free(records);
    *network_count = output_count;
    return ESP_OK;
}

void wifi_station_get_status(wifi_station_t *station, wifi_station_status_t *status)
{
    if (station == NULL || status == NULL) {
        return;
    }

    wifi_station_lock(station);
    memcpy(status, &station->status, sizeof(*status));
    wifi_station_unlock(station);
}

const char *wifi_station_state_to_string(wifi_station_state_t state)
{
    switch (state) {
    case WIFI_STATION_STATE_IDLE:
        return "idle";
    case WIFI_STATION_STATE_CONNECTING:
        return "connecting";
    case WIFI_STATION_STATE_CONNECTED:
        return "connected";
    case WIFI_STATION_STATE_FAILED:
        return "failed";
    case WIFI_STATION_STATE_PROVISIONING:
        return "provisioning";
    default:
        return "unknown";
    }
}

const char *wifi_station_disconnect_reason_to_string(wifi_err_reason_t reason)
{
    switch (reason) {
    case WIFI_REASON_UNSPECIFIED:
        return "UNSPECIFIED";
    case WIFI_REASON_AUTH_EXPIRE:
        return "AUTH_EXPIRE";
    case WIFI_REASON_AUTH_LEAVE:
        return "AUTH_LEAVE";
    case WIFI_REASON_ASSOC_LEAVE:
        return "ASSOC_LEAVE";
    case WIFI_REASON_HANDSHAKE_TIMEOUT:
        return "HANDSHAKE_TIMEOUT";
    case WIFI_REASON_STA_LEAVING:
        return "STA_LEAVING";
    case WIFI_REASON_AUTH_FAIL:
        return "AUTH_FAIL";
    case WIFI_REASON_NO_AP_FOUND:
        return "NO_AP_FOUND";
    case WIFI_REASON_NO_AP_FOUND_W_COMPATIBLE_SECURITY:
        return "NO_AP_FOUND_W_COMPATIBLE_SECURITY";
    case WIFI_REASON_NO_AP_FOUND_IN_AUTHMODE_THRESHOLD:
        return "NO_AP_FOUND_IN_AUTHMODE_THRESHOLD";
    case WIFI_REASON_NO_AP_FOUND_IN_RSSI_THRESHOLD:
        return "NO_AP_FOUND_IN_RSSI_THRESHOLD";
    case WIFI_REASON_BEACON_TIMEOUT:
        return "BEACON_TIMEOUT";
    case WIFI_REASON_CONNECTION_FAIL:
        return "CONNECTION_FAIL";
    default:
        return "UNKNOWN";
    }
}
