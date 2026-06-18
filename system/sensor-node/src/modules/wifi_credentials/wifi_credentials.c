#include "modules/wifi_credentials/wifi_credentials.h"

#include <stdint.h>
#include <string.h>

#include "esp_check.h"
#include "esp_log.h"
#include "nvs.h"

static const char *TAG = "wifi_credentials";

static const char *WIFI_CREDENTIALS_NAMESPACE = "wifi_cfg";
static const char *WIFI_CREDENTIALS_VERSION_KEY = "version";
static const char *WIFI_CREDENTIALS_SSID_KEY = "ssid";
static const char *WIFI_CREDENTIALS_PASSWORD_KEY = "password";
static const uint8_t WIFI_CREDENTIALS_VERSION = 1;

static bool wifi_credentials_are_valid_strings(const wifi_credentials_t *credentials)
{
    size_t ssid_length = 0;
    size_t password_length = 0;

    if (credentials == NULL) {
        return false;
    }

    ssid_length = strnlen(credentials->ssid, sizeof(credentials->ssid));
    password_length = strnlen(credentials->password, sizeof(credentials->password));

    return ssid_length > 0 &&
        ssid_length <= WIFI_CREDENTIALS_MAX_SSID_LEN &&
        password_length <= WIFI_CREDENTIALS_MAX_PASSWORD_LEN;
}

esp_err_t wifi_credentials_load(wifi_credentials_t *credentials)
{
    nvs_handle_t handle = 0;
    uint8_t version = 0;
    size_t ssid_length = 0;
    size_t password_length = 0;
    esp_err_t ret = ESP_OK;

    if (credentials == NULL) {
        return ESP_ERR_INVALID_ARG;
    }

    memset(credentials, 0, sizeof(*credentials));

    ret = nvs_open(WIFI_CREDENTIALS_NAMESPACE, NVS_READONLY, &handle);
    if (ret == ESP_ERR_NVS_NOT_FOUND) {
        return ESP_OK;
    }
    ESP_RETURN_ON_ERROR(ret, TAG, "Failed to open Wi-Fi credentials namespace");

    ret = nvs_get_u8(handle, WIFI_CREDENTIALS_VERSION_KEY, &version);
    if (ret == ESP_ERR_NVS_NOT_FOUND) {
        nvs_close(handle);
        return ESP_OK;
    }
    ESP_GOTO_ON_ERROR(ret, cleanup, TAG, "Failed to read Wi-Fi credentials version");

    if (version != WIFI_CREDENTIALS_VERSION) {
        ret = ESP_ERR_INVALID_VERSION;
        goto cleanup;
    }

    ssid_length = sizeof(credentials->ssid);
    password_length = sizeof(credentials->password);
    ESP_GOTO_ON_ERROR(
        nvs_get_str(handle, WIFI_CREDENTIALS_SSID_KEY, credentials->ssid, &ssid_length),
        cleanup,
        TAG,
        "Failed to read Wi-Fi SSID");
    ESP_GOTO_ON_ERROR(
        nvs_get_str(handle, WIFI_CREDENTIALS_PASSWORD_KEY, credentials->password, &password_length),
        cleanup,
        TAG,
        "Failed to read Wi-Fi password");

    credentials->valid = wifi_credentials_are_valid_strings(credentials);
    ret = credentials->valid ? ESP_OK : ESP_ERR_INVALID_SIZE;

cleanup:
    nvs_close(handle);
    if (ret != ESP_OK) {
        memset(credentials, 0, sizeof(*credentials));
    }
    return ret;
}

esp_err_t wifi_credentials_save(const wifi_credentials_t *credentials)
{
    nvs_handle_t handle = 0;
    esp_err_t ret = ESP_OK;

    if (!wifi_credentials_are_valid_strings(credentials)) {
        return ESP_ERR_INVALID_ARG;
    }

    ESP_RETURN_ON_ERROR(
        nvs_open(WIFI_CREDENTIALS_NAMESPACE, NVS_READWRITE, &handle),
        TAG,
        "Failed to open Wi-Fi credentials namespace for writing");
    ESP_GOTO_ON_ERROR(
        nvs_set_u8(handle, WIFI_CREDENTIALS_VERSION_KEY, WIFI_CREDENTIALS_VERSION),
        cleanup,
        TAG,
        "Failed to write Wi-Fi credentials version");
    ESP_GOTO_ON_ERROR(
        nvs_set_str(handle, WIFI_CREDENTIALS_SSID_KEY, credentials->ssid),
        cleanup,
        TAG,
        "Failed to write Wi-Fi SSID");
    ESP_GOTO_ON_ERROR(
        nvs_set_str(handle, WIFI_CREDENTIALS_PASSWORD_KEY, credentials->password),
        cleanup,
        TAG,
        "Failed to write Wi-Fi password");
    ESP_GOTO_ON_ERROR(nvs_commit(handle), cleanup, TAG, "Failed to commit Wi-Fi credentials");

cleanup:
    nvs_close(handle);
    return ret;
}

esp_err_t wifi_credentials_clear(void)
{
    nvs_handle_t handle = 0;
    esp_err_t ret = ESP_OK;

    ret = nvs_open(WIFI_CREDENTIALS_NAMESPACE, NVS_READWRITE, &handle);
    if (ret == ESP_ERR_NVS_NOT_FOUND) {
        return ESP_OK;
    }
    ESP_RETURN_ON_ERROR(ret, TAG, "Failed to open Wi-Fi credentials namespace for clearing");
    ESP_GOTO_ON_ERROR(nvs_erase_all(handle), cleanup, TAG, "Failed to erase Wi-Fi credentials");
    ESP_GOTO_ON_ERROR(nvs_commit(handle), cleanup, TAG, "Failed to commit Wi-Fi credential erase");

cleanup:
    nvs_close(handle);
    return ret;
}
