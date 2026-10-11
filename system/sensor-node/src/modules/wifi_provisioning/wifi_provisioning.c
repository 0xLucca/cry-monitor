#include "modules/wifi_provisioning/wifi_provisioning.h"

#include <stdio.h>
#include <string.h>

#include "esp_check.h"
#include "esp_log.h"
#include "esp_random.h"
#include "esp_system.h"

#include "modules/receiver_connection/receiver_connection.h"

static const char *TAG = "wifi_provisioning";

#define WIFI_PROVISIONING_AP_PASSWORD "sensornode-setup"
#define WIFI_PROVISIONING_WINDOW_MS (15 * 60 * 1000)
#define WIFI_PROVISIONING_BOOT_CONNECT_TIMEOUT_MS 30000
#define WIFI_PROVISIONING_CONFIGURE_TIMEOUT_MS 20000
#define WIFI_PROVISIONING_SCAN_CACHE_TICKS pdMS_TO_TICKS(15000)
#define WIFI_PROVISIONING_REBOOT_DELAY_MS 1500

typedef struct {
    wifi_provisioning_t *provisioning;
    wifi_credentials_t credentials;
    receiver_credentials_t receiver_credentials;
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

static void wifi_provisioning_expire_setup(void *arg)
{
    wifi_provisioning_t *provisioning = arg;
    vTaskDelay(pdMS_TO_TICKS(WIFI_PROVISIONING_WINDOW_MS));
    wifi_provisioning_lock(provisioning);
    provisioning->setup_expired = true;
    wifi_provisioning_unlock(provisioning);
    // Let an in-flight validation finish; successful setup schedules a reboot.
    while (true) {
        wifi_provisioning_lock(provisioning);
        bool busy = provisioning->connection_test_active;
        if (!busy) {
            provisioning->provisioning_active = false;
        }
        wifi_provisioning_unlock(provisioning);
        if (!busy) {
            break;
        }
        vTaskDelay(pdMS_TO_TICKS(100));
    }
    provisioning_http_stop(&provisioning->http_server);
    provisioning_dns_stop(&provisioning->dns_server);
    wifi_station_stop_driver(&provisioning->station);
    ESP_LOGW(TAG, "Setup window expired; reboot to retry. Stored credentials were preserved.");
    vTaskDelete(NULL);
}

static esp_err_t wifi_provisioning_enter_mode(wifi_provisioning_t *provisioning)
{
    esp_err_t result = ESP_OK;

    wifi_provisioning_lock(provisioning);
    if (provisioning->setup_expired) {
        wifi_provisioning_unlock(provisioning);
        return ESP_ERR_TIMEOUT;
    }
    if (provisioning->provisioning_active) {
        wifi_provisioning_unlock(provisioning);
        return ESP_OK;
    }
    wifi_provisioning_unlock(provisioning);

    ESP_RETURN_ON_ERROR(
        wifi_station_start_provisioning_ap(
            &provisioning->station,
            provisioning->setup_password,
            sizeof(provisioning->setup_password),
            provisioning->ap_ssid,
            sizeof(provisioning->ap_ssid)),
        TAG,
        "Failed to start provisioning SoftAP");

    uint8_t token_bytes[16];
    esp_fill_random(token_bytes, sizeof(token_bytes));
    for (size_t index = 0; index < sizeof(token_bytes); ++index) {
        snprintf(provisioning->setup_token + index * 2U, sizeof(provisioning->setup_token) - index * 2U, "%02x", token_bytes[index]);
    }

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
        "Provisioning active on SSID '%s' at http://192.168.4.1",
        provisioning->ap_ssid);
    if (!provisioning->setup_expiry_task_started) {
        ESP_RETURN_ON_FALSE(
            xTaskCreate(wifi_provisioning_expire_setup, "setup_expiry", 3072, provisioning, 2, NULL) == pdPASS,
            ESP_ERR_NO_MEM, TAG, "Failed to bound setup window");
        provisioning->setup_expiry_task_started = true;
    }
    return ESP_OK;
}

static void wifi_provisioning_handle_serial_command(void *context, const char *line)
{
    wifi_provisioning_t *provisioning = (wifi_provisioning_t *) context;

    if (strcmp(line, "wifi-reset") == 0) {
        ESP_LOGW(TAG, "Received serial wifi-reset command");
        wifi_provisioning_request_wifi_reset(provisioning);
        return;
    }
    if (strcmp(line, "factory-reset") == 0) {
        ESP_LOGW(TAG, "Received serial factory-reset command");
        wifi_provisioning_request_factory_reset(provisioning);
        return;
    }
    ESP_LOGW(TAG, "Ignoring unknown serial command: %s", line);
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
        char validation_error[96] = {0};

        wifi_provisioning_lock(provisioning);
        provisioning->receiver_validation_active = true;
        wifi_provisioning_unlock(provisioning);
        wifi_provisioning_set_last_error(provisioning, "Discovering and securely validating the receiver...");
        // The validated Wi-Fi connection must survive a power cut after the Pi
        // consumes the code. Receiver validation saves its own retry credential.
        result = wifi_credentials_save(&attempt->credentials);
        if (result == ESP_OK) {
            result = receiver_connection_validate(
                &attempt->receiver_credentials,
                validation_error,
                sizeof(validation_error));
        }
        wifi_provisioning_lock(provisioning);
        provisioning->receiver_validation_active = false;
        wifi_provisioning_unlock(provisioning);
        if (result == ESP_OK) {
            wifi_provisioning_lock(provisioning);
            memcpy(
                &provisioning->receiver_credentials,
                &attempt->receiver_credentials,
                sizeof(provisioning->receiver_credentials));
            wifi_provisioning_unlock(provisioning);
        }
        if (result == ESP_OK) {
            wifi_provisioning_set_last_error(provisioning, NULL);
            wifi_provisioning_finish_connection_attempt(provisioning);
            ESP_LOGI(TAG, "Provisioning succeeded for SSID '%s'; scheduling reboot", attempt->credentials.ssid);
            wifi_provisioning_schedule_reboot(provisioning, WIFI_PROVISIONING_REBOOT_DELAY_MS);
            free(attempt);
            vTaskDelete(NULL);
            return;
        }

        receiver_credentials_t saved_receiver = {0};
        if (receiver_credentials_load(&saved_receiver) == ESP_OK && saved_receiver.valid) {
            wifi_provisioning_lock(provisioning);
            provisioning->receiver_credentials = saved_receiver;
            wifi_provisioning_unlock(provisioning);
        }

        wifi_station_disconnect(&provisioning->station);
        wifi_provisioning_set_last_error(
            provisioning,
            validation_error[0] == '\0' ? "Connected, but failed to save provisioning state" : validation_error);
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
    ESP_RETURN_ON_ERROR(wifi_provisioning_init_state(provisioning), TAG, "Failed to initialize local state");
    return wifi_provisioning_start_services(provisioning);
}

esp_err_t wifi_provisioning_init_state(wifi_provisioning_t *provisioning)
{
    if (provisioning == NULL) {
        return ESP_ERR_INVALID_ARG;
    }

    memset(provisioning, 0, sizeof(*provisioning));
    snprintf(provisioning->setup_password, sizeof(provisioning->setup_password), "%s", WIFI_PROVISIONING_AP_PASSWORD);
    ESP_RETURN_ON_ERROR(
        receiver_credentials_run_golden_self_test(),
        TAG,
        "Pairing derivation self-test failed");
    provisioning->mutex = xSemaphoreCreateMutex();
    ESP_RETURN_ON_FALSE(provisioning->mutex != NULL, ESP_ERR_NO_MEM, TAG, "Failed to create provisioning mutex");
    return ESP_OK;
}

esp_err_t wifi_provisioning_start_services(wifi_provisioning_t *provisioning)
{
    if (provisioning == NULL || provisioning->mutex == NULL) {
        return ESP_ERR_INVALID_STATE;
    }
    ESP_RETURN_ON_ERROR(wifi_station_init(&provisioning->station), TAG, "Failed to initialize Wi-Fi station");
    ESP_RETURN_ON_ERROR(
        serial_control_start(&provisioning->serial_control, provisioning, wifi_provisioning_handle_serial_command),
        TAG,
        "Failed to start serial control task");
    return ESP_OK;
}

esp_err_t wifi_provisioning_load_saved(
    wifi_provisioning_t *provisioning,
    bool *configured)
{
    esp_err_t receiver_result = ESP_OK;
    esp_err_t wifi_result = ESP_OK;

    if (provisioning == NULL || configured == NULL) {
        return ESP_ERR_INVALID_ARG;
    }

    *configured = false;
    memset(&provisioning->saved_wifi_credentials, 0, sizeof(provisioning->saved_wifi_credentials));
    receiver_result = receiver_credentials_load(&provisioning->receiver_credentials);
    if (receiver_result != ESP_OK) {
        ESP_LOGW(TAG, "Stored receiver state is invalid: %s", esp_err_to_name(receiver_result));
        memset(&provisioning->receiver_credentials, 0, sizeof(provisioning->receiver_credentials));
    }

    wifi_result = wifi_credentials_load(&provisioning->saved_wifi_credentials);
    if (wifi_result == ESP_OK && provisioning->saved_wifi_credentials.valid &&
        provisioning->receiver_credentials.valid) {
        *configured = true;
        wifi_provisioning_set_last_error(provisioning, NULL);
        return ESP_OK;
    }

    if (!provisioning->receiver_credentials.valid) {
        wifi_provisioning_set_last_error(provisioning, "Receiver pairing is required");
    } else {
        wifi_provisioning_set_last_error(provisioning, "No saved Wi-Fi credentials; receiver pairing is preserved");
    }
    return ESP_OK;
}

esp_err_t wifi_provisioning_prepare(wifi_provisioning_t *provisioning, bool *configured)
{
    ESP_RETURN_ON_ERROR(wifi_provisioning_load_saved(provisioning, configured), TAG, "Failed to load saved configuration");
    if (!*configured) {
        ESP_RETURN_ON_ERROR(wifi_provisioning_enter_mode(provisioning), TAG, "Failed to enter provisioning mode");
    }
    return ESP_OK;
}

esp_err_t wifi_provisioning_connect_saved(wifi_provisioning_t *provisioning)
{
    if (provisioning == NULL || !provisioning->saved_wifi_credentials.valid ||
        !provisioning->receiver_credentials.valid) {
        return ESP_ERR_INVALID_STATE;
    }
    return wifi_station_connect(&provisioning->station, &provisioning->saved_wifi_credentials);
}

esp_err_t wifi_provisioning_bootstrap(
    wifi_provisioning_t *provisioning,
    TickType_t station_timeout_ticks,
    bool *connected)
{
    wifi_station_status_t station_status = {0};
    bool configured = false;

    if (provisioning == NULL || connected == NULL) {
        return ESP_ERR_INVALID_ARG;
    }

    *connected = false;
    ESP_RETURN_ON_ERROR(
        wifi_provisioning_prepare(provisioning, &configured),
        TAG,
        "Failed to prepare provisioning state");
    if (configured) {
        ESP_RETURN_ON_ERROR(wifi_provisioning_connect_saved(provisioning), TAG, "Failed to start station connection");
        if (wifi_station_wait_until_connected(
                &provisioning->station,
                station_timeout_ticks == 0 ? pdMS_TO_TICKS(WIFI_PROVISIONING_BOOT_CONNECT_TIMEOUT_MS) : station_timeout_ticks)) {
            *connected = true;
            wifi_provisioning_set_last_error(provisioning, NULL);
            return ESP_OK;
        }

        wifi_station_get_status(&provisioning->station, &station_status);
        if (station_status.last_error[0] != '\0') {
            wifi_provisioning_set_last_error(provisioning, station_status.last_error);
        } else {
            wifi_provisioning_set_last_error(provisioning, "Saved Wi-Fi credentials could not connect");
        }
        ESP_LOGW(TAG, "Keeping the configured device in station retry mode; physical reset is required to expose the portal");
        return ESP_OK;
    }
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
    status->paired = provisioning->receiver_credentials.valid;
    status->receiver_validation_active = provisioning->receiver_validation_active;
    snprintf(status->ap_ssid, sizeof(status->ap_ssid), "%s", provisioning->ap_ssid);
    snprintf(status->receiver_id, sizeof(status->receiver_id), "%s", provisioning->receiver_credentials.receiver_id);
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
    const char *password,
    const char *pairing_code)
{
    wifi_credentials_t credentials = {0};
    wifi_provisioning_attempt_t *attempt = NULL;

    receiver_credentials_t receiver_credentials = {0};

    if (provisioning == NULL || ssid == NULL || password == NULL || pairing_code == NULL) {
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
    memcpy(&receiver_credentials, &provisioning->receiver_credentials, sizeof(receiver_credentials));
    wifi_provisioning_unlock(provisioning);
    if (pairing_code[0] != '\0') {
        if (receiver_credentials.valid) {
            wifi_provisioning_set_last_error(provisioning, "Existing receiver pairing is preserved; leave the code blank");
            return ESP_ERR_INVALID_STATE;
        }
        esp_err_t derive_result = receiver_credentials_derive(pairing_code, &receiver_credentials, NULL, 0);
        if (derive_result != ESP_OK) {
            wifi_provisioning_set_last_error(provisioning, "Pairing code must contain 26 valid Crockford Base32 characters");
            return derive_result;
        }
    } else if (!receiver_credentials.valid) {
        wifi_provisioning_set_last_error(provisioning, "Pairing code is required for an unpaired device");
        return ESP_ERR_INVALID_ARG;
    }

    wifi_provisioning_lock(provisioning);
    if (provisioning->setup_expired || !provisioning->provisioning_active || provisioning->connection_test_active) {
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
    memcpy(&attempt->receiver_credentials, &receiver_credentials, sizeof(receiver_credentials));
    wifi_provisioning_set_last_error(
        provisioning,
        "Testing Wi-Fi and receiver pairing. The setup network may disconnect temporarily.");
    if (xTaskCreate(wifi_provisioning_connect_task, "prov_connect", 10240, attempt, 4, NULL) != pdPASS) {
        free(attempt);
        wifi_provisioning_finish_connection_attempt(provisioning);
        return ESP_ERR_NO_MEM;
    }

    return ESP_OK;
}

esp_err_t wifi_provisioning_get_receiver_credentials(
    wifi_provisioning_t *provisioning,
    receiver_credentials_t *credentials)
{
    if (provisioning == NULL || credentials == NULL) {
        return ESP_ERR_INVALID_ARG;
    }
    wifi_provisioning_lock(provisioning);
    memcpy(credentials, &provisioning->receiver_credentials, sizeof(*credentials));
    wifi_provisioning_unlock(provisioning);
    return credentials->valid ? ESP_OK : ESP_ERR_INVALID_STATE;
}

esp_err_t wifi_provisioning_request_wifi_reset(wifi_provisioning_t *provisioning)
{
    if (provisioning == NULL) {
        return ESP_ERR_INVALID_ARG;
    }

    ESP_RETURN_ON_ERROR(wifi_credentials_clear(), TAG, "Failed to clear Wi-Fi credentials");
    wifi_provisioning_set_last_error(provisioning, "Wi-Fi credentials cleared; receiver pairing was preserved. Rebooting.");
    ESP_LOGW(TAG, "Saved Wi-Fi credentials cleared; receiver pairing preserved");
    return wifi_provisioning_schedule_reboot(provisioning, 500);
}

esp_err_t wifi_provisioning_request_factory_reset(wifi_provisioning_t *provisioning)
{
    if (provisioning == NULL) {
        return ESP_ERR_INVALID_ARG;
    }
    ESP_RETURN_ON_ERROR(wifi_credentials_clear(), TAG, "Failed to clear Wi-Fi credentials");
    ESP_RETURN_ON_ERROR(receiver_credentials_clear(), TAG, "Failed to clear receiver pairing");
    wifi_provisioning_set_last_error(provisioning, "Wi-Fi and receiver pairing cleared. Rebooting.");
    ESP_LOGW(TAG, "Saved Wi-Fi credentials and receiver pairing cleared");
    return wifi_provisioning_schedule_reboot(provisioning, 500);
}
