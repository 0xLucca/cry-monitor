#ifndef SENSOR_NODE_RECEIVER_CREDENTIALS_H
#define SENSOR_NODE_RECEIVER_CREDENTIALS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "esp_err.h"

#define RECEIVER_PAIRING_CODE_LENGTH 26
#define RECEIVER_PSK_LENGTH 32
#define RECEIVER_IDENTITY_MAX_LENGTH 23
#define RECEIVER_UUID_MAX_LENGTH 36
#define RECEIVER_ADDRESS_MAX_LENGTH 64

typedef struct {
    bool valid;
    char identity[RECEIVER_IDENTITY_MAX_LENGTH + 1];
    uint8_t psk[RECEIVER_PSK_LENGTH];
    char receiver_id[RECEIVER_UUID_MAX_LENGTH + 1];
    char last_address[RECEIVER_ADDRESS_MAX_LENGTH + 1];
    uint16_t port;
    uint16_t pairing_port;
    bool pairing_pending;
    char pairing_identity[RECEIVER_IDENTITY_MAX_LENGTH + 1];
    uint8_t pairing_psk[RECEIVER_PSK_LENGTH];
} receiver_credentials_t;

esp_err_t receiver_credentials_derive(
    const char *formatted_code,
    receiver_credentials_t *credentials,
    char *normalized_code,
    size_t normalized_code_size);
esp_err_t receiver_credentials_run_golden_self_test(void);
esp_err_t receiver_credentials_begin_pairing(receiver_credentials_t *credentials);
esp_err_t receiver_credentials_load(receiver_credentials_t *credentials);
esp_err_t receiver_credentials_save(const receiver_credentials_t *credentials);
esp_err_t receiver_credentials_clear(void);

#endif  /* SENSOR_NODE_RECEIVER_CREDENTIALS_H */
