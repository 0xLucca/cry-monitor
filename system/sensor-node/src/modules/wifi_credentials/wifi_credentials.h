#ifndef SENSOR_NODE_WIFI_CREDENTIALS_H
#define SENSOR_NODE_WIFI_CREDENTIALS_H

#include <stdbool.h>

#include "esp_err.h"

#define WIFI_CREDENTIALS_MAX_SSID_LEN 32
#define WIFI_CREDENTIALS_MAX_PASSWORD_LEN 63

typedef struct {
    char ssid[WIFI_CREDENTIALS_MAX_SSID_LEN + 1];
    char password[WIFI_CREDENTIALS_MAX_PASSWORD_LEN + 1];
    bool valid;
} wifi_credentials_t;

esp_err_t wifi_credentials_load(wifi_credentials_t *credentials);
esp_err_t wifi_credentials_save(const wifi_credentials_t *credentials);
esp_err_t wifi_credentials_clear(void);

#endif  /* SENSOR_NODE_WIFI_CREDENTIALS_H */
