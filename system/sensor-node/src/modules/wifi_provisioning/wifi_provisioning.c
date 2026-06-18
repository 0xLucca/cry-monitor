#include "modules/wifi_provisioning/wifi_provisioning.h"

#include <stdio.h>
#include <string.h>

#include "esp_check.h"
#include "esp_log.h"
#include "esp_system.h"

static const char *TAG = "wifi_provisioning";

#define WIFI_PROVISIONING_AP_PASSWORD "sensornode-setup"
#define WIFI_PROVISIONING_BOOT_CONNECT_TIMEOUT_MS 30000
#define WIFI_PROVISIONING_CONFIGURE_TIMEOUT_MS 20000
#define WIFI_PROVISIONING_SCAN_CACHE_TICKS pdMS_TO_TICKS(15000)
#define WIFI_PROVISIONING_REBOOT_DELAY_MS 1500

typedef struct {
    wifi_provisioning_t *provisioning;
    wifi_credentials_t credentials;
} wifi_provisioning_attempt_t;

static void wifi_provisioning_lock(wifi_provisioning_t *provisioning)
{
    if (provisioning != NULL && provisioning->mutex != NULL) {
        xSemaphoreTake(provisioning->mutex, portMAX_DELAY);
    }
}

static void wifi_provisioning_unlock(wifi_provisioning_t *provisioning)
{
    if (provisioning != NULL && provisioning->mutex != NULL) {
        xSemaphoreGive(provisioning->mutex);
    }
}

static void wifi_provisioning_set_last_error(wifi_provisioning_t *provisioning, const char *message)
{
    wifi_provisioning_lock(provisioning);
    if (message == NULL) {
        provisioning->last_error[0] = '\0';
    } else {
        snprintf(provisioning->last_error, sizeof(provisioning->last_error), "%s", message);
    }
    wifi_provisioning_unlock(provisioning);
}

static void wifi_provisioning_reboot_task(void *arg)
{
    uint32_t delay_ms = *((uint32_t *) arg);

    free(arg);
    vTaskDelay(pdMS_TO_TICKS(delay_ms));
    esp_restart();
}

static esp_err_t wifi_provisioning_schedule_reboot(wifi_provisioning_t *provisioning, uint32_t delay_ms)
{
    uint32_t *delay_arg = NULL;

    wifi_provisioning_lock(provisioning);
    if (provisioning->reboot_scheduled) {
        wifi_provisioning_unlock(provisioning);
        return ESP_OK;
    }
    provisioning->reboot_scheduled = true;
    wifi_provisioning_unlock(provisioning);

    delay_arg = malloc(sizeof(*delay_arg));
    ESP_RETURN_ON_FALSE(delay_arg != NULL, ESP_ERR_NO_MEM, TAG, "Failed to allocate reboot delay");
    *delay_arg = delay_ms;
    if (xTaskCreate(wifi_provisioning_reboot_task, "prov_reboot", 2048, delay_arg, 2, NULL) != pdPASS) {
        free(delay_arg);
        return ESP_ERR_NO_MEM;
    }

    return ESP_OK;
}

static esp_err_t wifi_provisioning_enter_mode(wifi_provisioning_t *provisioning)
{
    esp_err_t result = ESP_OK;

    wifi_provisioning_lock(provisioning);
    if (provisioning->provisioning_active) {
        wifi_provisioning_unlock(provisioning);
        return ESP_OK;
    }
    wifi_provisioning_unlock(provisioning);

    ESP_RETURN_ON_ERROR(
        wifi_station_start_provisioning_ap(
            &provisioning->station,
            WIFI_PROVISIONING_AP_PASSWORD,
            provisioning->ap_ssid,
            sizeof(provisioning->ap_ssid)),
        TAG,
        "Failed to start provisioning SoftAP");

    result = provisioning_dns_start(&provisioning->dns_server);
    if (result != ESP_OK) {
        return result;
    }

    result = provisioning_http_start(&provisioning->http_server, provisioning);
    if (result != ESP_OK) {
        provisioning_dns_stop(&provisioning->dns_server);
        return result;
    }

    wifi_provisioning_lock(provisioning);
    provisioning->provisioning_active = true;
    provisioning->cached_network_count = 0;
    provisioning->last_scan_ticks = 0;
    wifi_provisioning_unlock(provisioning);

    ESP_LOGI(
        TAG,
        "Provisioning active on SSID '%s' with password '%s'",
        provisioning->ap_ssid,
        WIFI_PROVISIONING_AP_PASSWORD);
    ESP_LOGI(
        TAG,
        "Serial command 'wifi-reset' wipes saved Wi-Fi credentials; a physical button will replace this later");
    return ESP_OK;
}

static void wifi_provisioning_handle_serial_command(void *context, const char *line)
{
    wifi_provisioning_t *provisioning = (wifi_provisioning_t *) context;

    if (strcmp(line, "wifi-reset") != 0) {
        ESP_LOGW(TAG, "Ignoring unknown serial command: %s", line);
        return;
    }

    ESP_LOGW(TAG, "Received serial wifi-reset command");
    wifi_provisioning_request_factory_reset(provisioning);
}

static void wifi_provisioning_set_station_ap_active(wifi_provisioning_t *provisioning, bool active)
{
    if (provisioning == NULL || provisioning->station.mutex == NULL) {
        return;
    }

    xSemaphoreTake(provisioning->station.mutex, portMAX_DELAY);
    provisioning->station.status.provisioning_ap_active = active;
    xSemaphoreGive(provisioning->station.mutex);
}

static void wifi_provisioning_finish_connection_attempt(wifi_provisioning_t *provisioning)
{
    wifi_provisioning_lock(provisioning);
    provisioning->connection_test_active = false;
    wifi_provisioning_unlock(provisioning);
}

static void wifi_provisioning_connect_task(void *arg)
{
    wifi_provisioning_attempt_t *attempt = (wifi_provisioning_attempt_t *) arg;
    wifi_provisioning_t *provisioning = attempt->provisioning;
    wifi_station_status_t station_status = {0};
    esp_err_t result = ESP_OK;

    ESP_LOGI(
        TAG,
        "Testing submitted Wi-Fi credentials for SSID '%s' in STA-only mode",
        attempt->credentials.ssid);

    vTaskDelay(pdMS_TO_TICKS(500));
    provisioning_http_stop(&provisioning->http_server);
    provisioning_dns_stop(&provisioning->dns_server);
    wifi_provisioning_lock(provisioning);
    provisioning->provisioning_active = false;
    provisioning->cached_network_count = 0;
    wifi_provisioning_unlock(provisioning);
    wifi_provisioning_set_station_ap_active(provisioning, false);
    wifi_provisioning_set_last_error(provisioning, NULL);
    wifi_station_stop_driver(&provisioning->station);

    result = wifi_station_connect(&provisioning->station, &attempt->credentials);
    if (result == ESP_OK &&
        wifi_station_wait_until_connected(&provisioning->station, pdMS_TO_TICKS(WIFI_PROVISIONING_CONFIGURE_TIMEOUT_MS))) {
        result = wifi_credentials_save(&attempt->credentials);
        if (result == ESP_OK) {
            wifi_provisioning_set_last_error(provisioning, NULL);
            wifi_provisioning_finish_connection_attempt(provisioning);
            ESP_LOGI(TAG, "Provisioning succeeded for SSID '%s'; scheduling reboot", attempt->credentials.ssid);
            wifi_provisioning_schedule_reboot(provisioning, WIFI_PROVISIONING_REBOOT_DELAY_MS);
            free(attempt);
            vTaskDelete(NULL);
            return;
        }

        wifi_station_disconnect(&provisioning->station);
        wifi_provisioning_set_last_error(provisioning, "Connected, but failed to save Wi-Fi credentials");
    } else {
        wifi_station_get_status(&provisioning->station, &station_status);
        wifi_station_disconnect(&provisioning->station);
        if (station_status.last_error[0] != '\0') {
            wifi_provisioning_set_last_error(provisioning, station_status.last_error);
        } else if (result != ESP_OK) {
            wifi_provisioning_set_last_error(provisioning, "Failed to start Wi-Fi validation with submitted credentials");
        } else {
            wifi_provisioning_set_last_error(provisioning, "Submitted Wi-Fi credentials could not connect");
        }
    }

    ESP_LOGW(TAG, "Provisioning validation failed; re-entering provisioning mode");
    wifi_provisioning_finish_connection_attempt(provisioning);
    wifi_provisioning_enter_mode(provisioning);
    free(attempt);
    vTaskDelete(NULL);
}

esp_err_t wifi_provisioning_init(wifi_provisioning_t *provisioning)
{
    if (provisioning == NULL) {
        return ESP_ERR_INVALID_ARG;
    }

    memset(provisioning, 0, sizeof(*provisioning));
    provisioning->mutex = xSemaphoreCreateMutex();
    ESP_RETURN_ON_FALSE(provisioning->mutex != NULL, ESP_ERR_NO_MEM, TAG, "Failed to create provisioning mutex");
    ESP_RETURN_ON_ERROR(wifi_station_init(&provisioning->station), TAG, "Failed to initialize Wi-Fi station");
    ESP_RETURN_ON_ERROR(
        serial_control_start(&provisioning->serial_control, provisioning, wifi_provisioning_handle_serial_command),
        TAG,
        "Failed to start serial control task");
    return ESP_OK;
}

esp_err_t wifi_provisioning_bootstrap(
    wifi_provisioning_t *provisioning,
    TickType_t station_timeout_ticks,
    bool *connected)
{
    wifi_credentials_t credentials = {0};
    wifi_station_status_t station_status = {0};
    esp_err_t result = ESP_OK;

    if (provisioning == NULL || connected == NULL) {
        return ESP_ERR_INVALID_ARG;
    }

    *connected = false;
    result = wifi_credentials_load(&credentials);
    if (result == ESP_OK && credentials.valid) {
        ESP_RETURN_ON_ERROR(
            wifi_station_connect(&provisioning->station, &credentials),
            TAG,
            "Failed to start station connection");
        if (wifi_station_wait_until_connected(
                &provisioning->station,
                station_timeout_ticks == 0 ? pdMS_TO_TICKS(WIFI_PROVISIONING_BOOT_CONNECT_TIMEOUT_MS) : station_timeout_ticks)) {
            *connected = true;
            wifi_provisioning_set_last_error(provisioning, NULL);
            return ESP_OK;
        }

        wifi_station_get_status(&provisioning->station, &station_status);
        wifi_station_disconnect(&provisioning->station);
        if (station_status.last_error[0] != '\0') {
            wifi_provisioning_set_last_error(provisioning, station_status.last_error);
        } else {
            wifi_provisioning_set_last_error(provisioning, "Saved Wi-Fi credentials could not connect");
        }
    } else {
        wifi_provisioning_set_last_error(provisioning, "No saved Wi-Fi credentials");
    }

    ESP_RETURN_ON_ERROR(wifi_provisioning_enter_mode(provisioning), TAG, "Failed to enter provisioning mode");
    return ESP_OK;
}

esp_err_t wifi_provisioning_get_status(wifi_provisioning_t *provisioning, wifi_provisioning_status_t *status)
{
    if (provisioning == NULL || status == NULL) {
        return ESP_ERR_INVALID_ARG;
    }

    memset(status, 0, sizeof(*status));
    wifi_station_get_status(&provisioning->station, &status->station_status);
    wifi_provisioning_lock(provisioning);
    status->provisioning_active = provisioning->provisioning_active;
    status->reboot_scheduled = provisioning->reboot_scheduled;
    snprintf(status->ap_ssid, sizeof(status->ap_ssid), "%s", provisioning->ap_ssid);
    snprintf(status->last_error, sizeof(status->last_error), "%s", provisioning->last_error);
    wifi_provisioning_unlock(provisioning);
    return ESP_OK;
}

esp_err_t wifi_provisioning_get_networks(
    wifi_provisioning_t *provisioning,
    wifi_station_network_t *networks,
    size_t max_networks,
    size_t *network_count)
{
    bool scan_needed = false;
    esp_err_t result = ESP_OK;

    if (provisioning == NULL || networks == NULL || max_networks == 0 || network_count == NULL) {
        return ESP_ERR_INVALID_ARG;
    }

    wifi_provisioning_lock(provisioning);
    scan_needed = provisioning->cached_network_count == 0 ||
        (xTaskGetTickCount() - provisioning->last_scan_ticks) > WIFI_PROVISIONING_SCAN_CACHE_TICKS;
    if (scan_needed) {
        result = wifi_station_scan_networks(
            &provisioning->station,
            provisioning->cached_networks,
            WIFI_PROVISIONING_MAX_NETWORKS,
            &provisioning->cached_network_count);
        if (result == ESP_OK) {
            provisioning->last_scan_ticks = xTaskGetTickCount();
        }
    }

    if (result == ESP_OK) {
        size_t count = provisioning->cached_network_count;

        if (count > max_networks) {
            count = max_networks;
        }

        memcpy(networks, provisioning->cached_networks, count * sizeof(*networks));
        *network_count = count;
    }
    wifi_provisioning_unlock(provisioning);
    return result;
}

esp_err_t wifi_provisioning_submit_credentials(
    wifi_provisioning_t *provisioning,
    const char *ssid,
    const char *password)
{
    wifi_credentials_t credentials = {0};
    wifi_provisioning_attempt_t *attempt = NULL;

    if (provisioning == NULL || ssid == NULL || password == NULL) {
        return ESP_ERR_INVALID_ARG;
    }

    if (ssid[0] == '\0' ||
        strnlen(ssid, sizeof(credentials.ssid) + 1U) > WIFI_CREDENTIALS_MAX_SSID_LEN ||
        strnlen(password, sizeof(credentials.password) + 1U) > WIFI_CREDENTIALS_MAX_PASSWORD_LEN) {
        wifi_provisioning_set_last_error(provisioning, "SSID or password length is invalid");
        return ESP_ERR_INVALID_ARG;
    }

    snprintf(credentials.ssid, sizeof(credentials.ssid), "%s", ssid);
    snprintf(credentials.password, sizeof(credentials.password), "%s", password);
    credentials.valid = true;

    wifi_provisioning_lock(provisioning);
    if (provisioning->connection_test_active) {
        wifi_provisioning_unlock(provisioning);
        wifi_provisioning_set_last_error(provisioning, "A Wi-Fi validation attempt is already in progress");
        return ESP_ERR_INVALID_STATE;
    }
    provisioning->connection_test_active = true;
    wifi_provisioning_unlock(provisioning);

    attempt = calloc(1, sizeof(*attempt));
    if (attempt == NULL) {
        wifi_provisioning_finish_connection_attempt(provisioning);
        return ESP_ERR_NO_MEM;
    }

    attempt->provisioning = provisioning;
    memcpy(&attempt->credentials, &credentials, sizeof(credentials));
    wifi_provisioning_set_last_error(
        provisioning,
        "Testing submitted Wi-Fi credentials. The setup network may disconnect temporarily.");
    if (xTaskCreate(wifi_provisioning_connect_task, "prov_connect", 6144, attempt, 4, NULL) != pdPASS) {
        free(attempt);
        wifi_provisioning_finish_connection_attempt(provisioning);
        return ESP_ERR_NO_MEM;
    }

    return ESP_OK;
}

esp_err_t wifi_provisioning_request_factory_reset(wifi_provisioning_t *provisioning)
{
    if (provisioning == NULL) {
        return ESP_ERR_INVALID_ARG;
    }

    ESP_RETURN_ON_ERROR(wifi_credentials_clear(), TAG, "Failed to clear Wi-Fi credentials");
    wifi_provisioning_set_last_error(provisioning, "Wi-Fi credentials cleared. Rebooting into provisioning mode.");
    ESP_LOGW(TAG, "Saved Wi-Fi credentials cleared; rebooting into provisioning mode");
    return wifi_provisioning_schedule_reboot(provisioning, 500);
}
