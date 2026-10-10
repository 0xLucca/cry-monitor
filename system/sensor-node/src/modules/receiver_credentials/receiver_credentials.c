#include "modules/receiver_credentials/receiver_credentials.h"

#include <ctype.h>
#include <stdio.h>
#include <string.h>

#include "esp_check.h"
#include "esp_log.h"
#include "esp_random.h"
#include "nvs.h"
#include "psa/crypto.h"

static const char *TAG = "receiver_credentials";
static const char *RECEIVER_NAMESPACE = "receiver_cfg";
static const uint8_t RECEIVER_VERSION = 1;
static const char CROCKFORD_ALPHABET[] = "0123456789ABCDEFGHJKMNPQRSTVWXYZ";
static const uint8_t HKDF_SALT[] = "cry-monitor-v1";
static const uint8_t HKDF_INFO[] = "tls-psk";
static const uint8_t IDENTITY_PREFIX[] = "cry-monitor-id-v1";

static int crockford_value(char character)
{
    character = (char) toupper((unsigned char) character);
    const char *match = strchr(CROCKFORD_ALPHABET, character);
    return match == NULL ? -1 : (int) (match - CROCKFORD_ALPHABET);
}

static esp_err_t decode_pairing_code(
    const char *formatted,
    uint8_t raw[16],
    char normalized[RECEIVER_PAIRING_CODE_LENGTH + 1])
{
    size_t count = 0;

    memset(raw, 0, 16);
    for (const char *cursor = formatted; cursor != NULL && *cursor != '\0'; ++cursor) {
        if (*cursor == '-' || isspace((unsigned char) *cursor)) {
            continue;
        }
        if (count >= RECEIVER_PAIRING_CODE_LENGTH) {
            return ESP_ERR_INVALID_SIZE;
        }
        int value = crockford_value(*cursor);
        if (value < 0) {
            return ESP_ERR_INVALID_ARG;
        }
        normalized[count++] = CROCKFORD_ALPHABET[value];
    }

    if (count != RECEIVER_PAIRING_CODE_LENGTH || crockford_value(normalized[0]) > 7) {
        return ESP_ERR_INVALID_SIZE;
    }
    normalized[count] = '\0';

    for (size_t character_index = 0; character_index < RECEIVER_PAIRING_CODE_LENGTH; ++character_index) {
        unsigned value = (unsigned) crockford_value(normalized[character_index]);
        for (unsigned bit = 0; bit < 5; ++bit) {
            size_t encoded_bit = character_index * 5U + bit;
            if (encoded_bit < 2U) {
                continue;
            }
            size_t raw_bit = encoded_bit - 2U;
            raw[raw_bit / 8U] |= (uint8_t) (((value >> (4U - bit)) & 1U) << (7U - (raw_bit % 8U)));
        }
    }
    return ESP_OK;
}

static esp_err_t hmac_sha256(
    const uint8_t *key,
    size_t key_length,
    const uint8_t *message,
    size_t message_length,
    uint8_t output[32])
{
    psa_key_attributes_t attributes = PSA_KEY_ATTRIBUTES_INIT;
    psa_key_id_t key_id = 0;
    size_t output_length = 0;

    psa_set_key_usage_flags(&attributes, PSA_KEY_USAGE_SIGN_MESSAGE);
    psa_set_key_algorithm(&attributes, PSA_ALG_HMAC(PSA_ALG_SHA_256));
    psa_set_key_type(&attributes, PSA_KEY_TYPE_HMAC);
    psa_set_key_bits(&attributes, key_length * 8U);
    if (psa_import_key(&attributes, key, key_length, &key_id) != PSA_SUCCESS) {
        return ESP_FAIL;
    }
    psa_status_t status = psa_mac_compute(
        key_id,
        PSA_ALG_HMAC(PSA_ALG_SHA_256),
        message,
        message_length,
        output,
        32,
        &output_length);
    psa_destroy_key(key_id);
    return status == PSA_SUCCESS && output_length == 32 ? ESP_OK : ESP_FAIL;
}

esp_err_t receiver_credentials_derive(
    const char *formatted_code,
    receiver_credentials_t *credentials,
    char *normalized_code,
    size_t normalized_code_size)
{
    uint8_t raw[16];
    uint8_t prk[32];
    uint8_t expand_input[sizeof(HKDF_INFO)];
    uint8_t identity_input[(sizeof(IDENTITY_PREFIX) - 1U) + RECEIVER_PSK_LENGTH];
    uint8_t identity_digest[32];
    char normalized[RECEIVER_PAIRING_CODE_LENGTH + 1];
    size_t digest_length = 0;

    if (formatted_code == NULL || credentials == NULL) {
        return ESP_ERR_INVALID_ARG;
    }
    memset(credentials, 0, sizeof(*credentials));
    ESP_RETURN_ON_ERROR(decode_pairing_code(formatted_code, raw, normalized), TAG, "Invalid pairing code");
    ESP_RETURN_ON_FALSE(psa_crypto_init() == PSA_SUCCESS, ESP_FAIL, TAG, "Failed to initialize crypto");

    ESP_RETURN_ON_ERROR(
        hmac_sha256(HKDF_SALT, sizeof(HKDF_SALT) - 1U, raw, sizeof(raw), prk),
        TAG,
        "HKDF extract failed");
    memcpy(expand_input, HKDF_INFO, sizeof(HKDF_INFO) - 1U);
    expand_input[sizeof(expand_input) - 1U] = 1;
    ESP_RETURN_ON_ERROR(
        hmac_sha256(prk, sizeof(prk), expand_input, sizeof(expand_input), credentials->psk),
        TAG,
        "HKDF expand failed");

    memcpy(identity_input, IDENTITY_PREFIX, sizeof(IDENTITY_PREFIX) - 1U);
    memcpy(identity_input + sizeof(IDENTITY_PREFIX) - 1U, credentials->psk, RECEIVER_PSK_LENGTH);
    ESP_RETURN_ON_FALSE(
        psa_hash_compute(
            PSA_ALG_SHA_256,
            identity_input,
            sizeof(identity_input),
            identity_digest,
            sizeof(identity_digest),
            &digest_length) == PSA_SUCCESS && digest_length == 32,
        ESP_FAIL,
        TAG,
        "Identity hash failed");

    snprintf(
        credentials->identity,
        sizeof(credentials->identity),
        "esp32-%02x%02x%02x%02x%02x%02x%02x%02x",
        identity_digest[0], identity_digest[1], identity_digest[2], identity_digest[3],
        identity_digest[4], identity_digest[5], identity_digest[6], identity_digest[7]);

    if (normalized_code != NULL && normalized_code_size > 0) {
        snprintf(normalized_code, normalized_code_size, "%s", normalized);
    }
    return ESP_OK;
}

esp_err_t receiver_credentials_run_golden_self_test(void)
{
    static const uint8_t expected_psk[RECEIVER_PSK_LENGTH] = {
        0x35, 0x8d, 0x1c, 0x5a, 0x63, 0xca, 0x35, 0x56,
        0x05, 0x16, 0x17, 0xbc, 0x0d, 0xee, 0xe8, 0x1b,
        0xe9, 0xdb, 0xed, 0xc7, 0x8c, 0x2c, 0x2c, 0xfd,
        0x95, 0x5e, 0x39, 0x6c, 0xfe, 0x8e, 0x4e, 0x99,
    };
    receiver_credentials_t credentials = {0};
    char normalized[RECEIVER_PAIRING_CODE_LENGTH + 1] = {0};
    esp_err_t result = receiver_credentials_derive(
        "0004-1061-050R-3GG2-8A1C-60T3-GF",
        &credentials,
        normalized,
        sizeof(normalized));

    if (result != ESP_OK || strcmp(normalized, "00041061050R3GG28A1C60T3GF") != 0 ||
        strcmp(credentials.identity, "esp32-ae8189ee543dc5ae") != 0 ||
        memcmp(credentials.psk, expected_psk, sizeof(expected_psk)) != 0) {
        ESP_LOGE(TAG, "Pairing derivation does not match the shared golden vector");
        return ESP_ERR_INVALID_CRC;
    }
    memset(&credentials, 0, sizeof(credentials));
    return ESP_OK;
}

static bool receiver_credentials_are_valid(const receiver_credentials_t *credentials)
{
    return credentials != NULL && credentials->valid &&
        strncmp(credentials->identity, "esp32-", 6) == 0 &&
        credentials->receiver_id[0] != '\0' && credentials->last_address[0] != '\0' &&
        credentials->port != 0 &&
        (!credentials->pairing_pending || (credentials->pairing_identity[0] != '\0' && credentials->pairing_port != 0));
}

esp_err_t receiver_credentials_begin_pairing(receiver_credentials_t *credentials)
{
    uint8_t input[(sizeof(IDENTITY_PREFIX) - 1U) + RECEIVER_PSK_LENGTH];
    uint8_t digest[32];
    size_t digest_length = 0;
    if (!receiver_credentials_are_valid(credentials) || credentials->pairing_pending) {
        return ESP_ERR_INVALID_STATE;
    }
    memcpy(credentials->pairing_identity, credentials->identity, sizeof(credentials->identity));
    memcpy(credentials->pairing_psk, credentials->psk, sizeof(credentials->psk));
    // Wi-Fi is running here, providing the hardware RNG's entropy source.
    esp_fill_random(credentials->psk, sizeof(credentials->psk));
    memcpy(input, IDENTITY_PREFIX, sizeof(IDENTITY_PREFIX) - 1U);
    memcpy(input + sizeof(IDENTITY_PREFIX) - 1U, credentials->psk, sizeof(credentials->psk));
    ESP_RETURN_ON_FALSE(psa_hash_compute(PSA_ALG_SHA_256, input, sizeof(input), digest,
        sizeof(digest), &digest_length) == PSA_SUCCESS && digest_length == sizeof(digest),
        ESP_FAIL, TAG, "Device identity generation failed");
    snprintf(credentials->identity, sizeof(credentials->identity),
        "esp32-%02x%02x%02x%02x%02x%02x%02x%02x",
        digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7]);
    credentials->pairing_pending = true;
    return ESP_OK;
}

esp_err_t receiver_credentials_load(receiver_credentials_t *credentials)
{
    nvs_handle_t handle = 0;
    uint8_t version = 0;
    size_t length = 0;
    esp_err_t ret;

    if (credentials == NULL) {
        return ESP_ERR_INVALID_ARG;
    }
    memset(credentials, 0, sizeof(*credentials));
    ret = nvs_open(RECEIVER_NAMESPACE, NVS_READONLY, &handle);
    if (ret == ESP_ERR_NVS_NOT_FOUND) {
        return ESP_OK;
    }
    ESP_RETURN_ON_ERROR(ret, TAG, "Failed to open receiver credentials");

    length = sizeof(*credentials);
    ret = nvs_get_blob(handle, "record_v2", credentials, &length);
    if (ret == ESP_OK) {
        if (length != sizeof(*credentials) ||
            memchr(credentials->identity, '\0', sizeof(credentials->identity)) == NULL ||
            memchr(credentials->receiver_id, '\0', sizeof(credentials->receiver_id)) == NULL ||
            memchr(credentials->last_address, '\0', sizeof(credentials->last_address)) == NULL ||
            memchr(credentials->pairing_identity, '\0', sizeof(credentials->pairing_identity)) == NULL ||
            !receiver_credentials_are_valid(credentials)) {
            ret = ESP_ERR_INVALID_STATE;
        }
        goto cleanup;
    }
    ESP_GOTO_ON_FALSE(ret == ESP_ERR_NVS_NOT_FOUND, ret, cleanup, TAG, "Failed to read receiver record");
    memset(credentials, 0, sizeof(*credentials));

    ret = nvs_get_u8(handle, "version", &version);
    if (ret == ESP_ERR_NVS_NOT_FOUND) {
        ret = ESP_OK;
        goto cleanup;
    }
    ESP_GOTO_ON_ERROR(ret, cleanup, TAG, "Failed to read receiver version");
    if (version != RECEIVER_VERSION) {
        ret = ESP_ERR_INVALID_VERSION;
        goto cleanup;
    }

    length = sizeof(credentials->identity);
    ESP_GOTO_ON_ERROR(nvs_get_str(handle, "identity", credentials->identity, &length), cleanup, TAG, "Failed to read identity");
    length = sizeof(credentials->psk);
    ESP_GOTO_ON_ERROR(nvs_get_blob(handle, "psk", credentials->psk, &length), cleanup, TAG, "Failed to read PSK");
    if (length != RECEIVER_PSK_LENGTH) {
        ret = ESP_ERR_INVALID_SIZE;
        goto cleanup;
    }
    length = sizeof(credentials->receiver_id);
    ESP_GOTO_ON_ERROR(nvs_get_str(handle, "receiver_id", credentials->receiver_id, &length), cleanup, TAG, "Failed to read receiver ID");
    length = sizeof(credentials->last_address);
    ESP_GOTO_ON_ERROR(nvs_get_str(handle, "address", credentials->last_address, &length), cleanup, TAG, "Failed to read receiver address");
    ESP_GOTO_ON_ERROR(nvs_get_u16(handle, "port", &credentials->port), cleanup, TAG, "Failed to read receiver port");
    credentials->valid = true;
    if (!receiver_credentials_are_valid(credentials)) {
        ret = ESP_ERR_INVALID_STATE;
    }

cleanup:
    nvs_close(handle);
    if (ret != ESP_OK) {
        memset(credentials, 0, sizeof(*credentials));
    }
    return ret;
}

esp_err_t receiver_credentials_save(const receiver_credentials_t *credentials)
{
    nvs_handle_t handle = 0;
    esp_err_t ret = ESP_OK;
    receiver_credentials_t existing = {0};

    if (!receiver_credentials_are_valid(credentials)) {
        return ESP_ERR_INVALID_ARG;
    }
    ESP_RETURN_ON_ERROR(receiver_credentials_load(&existing), TAG, "Failed to check existing receiver state");
    ESP_RETURN_ON_FALSE(!existing.valid || (strcmp(existing.identity, credentials->identity) == 0 &&
        memcmp(existing.psk, credentials->psk, sizeof(existing.psk)) == 0),
        ESP_ERR_INVALID_STATE, TAG, "Existing receiver credential cannot be replaced");
    ESP_RETURN_ON_ERROR(nvs_open(RECEIVER_NAMESPACE, NVS_READWRITE, &handle), TAG, "Failed to open receiver credentials for writing");
    // One blob atomically binds the new key to its retry state before enrollment.
    // Legacy NVS keys remain untouched and can still be read by older firmware.
    ESP_GOTO_ON_ERROR(nvs_set_blob(handle, "record_v2", credentials, sizeof(*credentials)), cleanup, TAG, "Failed to write receiver record");
    ESP_GOTO_ON_ERROR(nvs_commit(handle), cleanup, TAG, "Failed to commit receiver credentials");

cleanup:
    nvs_close(handle);
    return ret;
}

esp_err_t receiver_credentials_clear(void)
{
    nvs_handle_t handle = 0;
    esp_err_t ret = nvs_open(RECEIVER_NAMESPACE, NVS_READWRITE, &handle);
    if (ret == ESP_ERR_NVS_NOT_FOUND) {
        return ESP_OK;
    }
    ESP_RETURN_ON_ERROR(ret, TAG, "Failed to open receiver credentials for clearing");
    ESP_GOTO_ON_ERROR(nvs_erase_all(handle), cleanup, TAG, "Failed to erase receiver credentials");
    ESP_GOTO_ON_ERROR(nvs_commit(handle), cleanup, TAG, "Failed to commit receiver credential erase");
cleanup:
    nvs_close(handle);
    return ret;
}
