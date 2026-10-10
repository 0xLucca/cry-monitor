#include "modules/receiver_connection/receiver_connection.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "esp_check.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_tls.h"
#include "esp_tls_errors.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "lwip/inet.h"
#include "mbedtls/ssl.h"
#include "mbedtls/ssl_ciphersuites.h"
#include "mdns.h"

#if !CONFIG_MBEDTLS_SSL_PROTO_TLS1_3 || !CONFIG_MBEDTLS_SSL_TLS1_3_KEXM_PSK_EPHEMERAL || \
    CONFIG_MBEDTLS_SSL_TLS1_3_KEXM_PSK || CONFIG_MBEDTLS_SSL_EARLY_DATA
#error "Receiver transport requires TLS 1.3 PSK with ephemeral exchange and no early data"
#endif

static const char *TAG = "receiver_connection";
static const int RECEIVER_CIPHERSUITES[] = {
    MBEDTLS_TLS1_3_CHACHA20_POLY1305_SHA256,
    0,
};

#define RECEIVER_TLS_WRITE_CHUNK_BYTES 4096U
#define RECEIVER_TLS_TRANSIENT_RETRIES 100U

static const uint8_t RECEIVER_CLIP_ACK[] = {'C', 'M', 'O', '2'};

struct receiver_upload_session {
    esp_tls_t *tls;
    bool used;
    bool failed;
    bool finished;
    size_t expected_samples;
    size_t sent_samples;
};

typedef struct __attribute__((packed)) {
    char magic[4];
    uint32_t sample_rate;
    uint16_t channels;
    uint16_t bits_per_sample;
    uint32_t sample_count;
} pcm1_header_t;

typedef struct __attribute__((packed)) {
    char magic[4];
    uint32_t sample_rate;
    uint16_t channels;
    uint16_t bits_per_sample;
    uint32_t sample_count;
    uint32_t pre_trigger_samples;
    float trigger_score;
    float trigger_threshold;
    uint32_t inference_duration_us;
    uint32_t sequence;
} pcm2_header_t;

static void set_error(char *error, size_t error_size, const char *message)
{
    if (error != NULL && error_size > 0) {
        snprintf(error, error_size, "%s", message == NULL ? "" : message);
    }
}

static bool txt_equals(const mdns_result_t *result, const char *key, const char *expected)
{
    for (size_t index = 0; result != NULL && index < result->txt_count; ++index) {
        size_t value_length = result->txt_value_len == NULL ?
            (result->txt[index].value == NULL ? 0 : strlen(result->txt[index].value)) :
            result->txt_value_len[index];
        if (result->txt[index].key != NULL && strcmp(result->txt[index].key, key) == 0 &&
            result->txt[index].value != NULL && strlen(expected) == value_length &&
            memcmp(result->txt[index].value, expected, value_length) == 0) {
            return true;
        }
    }
    return false;
}

static bool txt_copy(const mdns_result_t *result, const char *key, char *output, size_t output_size)
{
    for (size_t index = 0; result != NULL && index < result->txt_count; ++index) {
        size_t value_length = result->txt_value_len == NULL ?
            (result->txt[index].value == NULL ? 0 : strlen(result->txt[index].value)) :
            result->txt_value_len[index];
        if (result->txt[index].key != NULL && strcmp(result->txt[index].key, key) == 0 &&
            result->txt[index].value != NULL && value_length > 0 && value_length < output_size) {
            memcpy(output, result->txt[index].value, value_length);
            output[value_length] = '\0';
            return true;
        }
    }
    return false;
}

static esp_tls_t *connect_tls(const receiver_credentials_t *credentials, const char *address, uint16_t port, bool pairing)
{
    if (pairing) {
        port = credentials->pairing_port;
        if (port == 0) {
            return NULL;
        }
    }
    psk_hint_key_t psk = {
        .key = credentials->psk,
        .key_size = sizeof(credentials->psk),
        .hint = credentials->identity,
    };
    esp_tls_cfg_t config = {
        .timeout_ms = 7000,
        .psk_hint_key = &psk,
        .ciphersuites_list = RECEIVER_CIPHERSUITES,
        .tls_version = ESP_TLS_VER_TLS_1_3,
    };

    ESP_LOGI(
        TAG,
        "Opening TLS connection to %s:%u; internal_free=%u internal_largest=%u spiram_free=%u",
        address,
        port,
        (unsigned) heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT),
        (unsigned) heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT),
        (unsigned) heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
    esp_tls_t *tls = esp_tls_init();

    if (tls == NULL) {
        return NULL;
    }
    if (esp_tls_conn_new_sync(address, strlen(address), port, &config, tls) != 1) {
        ESP_LOGE(
            TAG,
            "TLS connection failed; internal_free=%u internal_largest=%u spiram_free=%u",
            (unsigned) heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT),
            (unsigned) heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT),
            (unsigned) heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
        esp_tls_conn_destroy(tls);
        return NULL;
    }
    mbedtls_ssl_context *ssl = esp_tls_get_ssl_context(tls);
    ESP_LOGI(TAG, "TLS ready version=%s ciphersuite=%s",
        mbedtls_ssl_get_version(ssl), mbedtls_ssl_get_ciphersuite(ssl));
    return tls;
}

static bool tls_write_all(esp_tls_t *tls, const void *data, size_t length)
{
    const uint8_t *cursor = data;
    unsigned transient_retries = 0;
    while (length > 0) {
        const size_t chunk_length = length > RECEIVER_TLS_WRITE_CHUNK_BYTES ?
            RECEIVER_TLS_WRITE_CHUNK_BYTES : length;
        ssize_t written = esp_tls_conn_write(tls, cursor, chunk_length);
        if (written == ESP_TLS_ERR_SSL_WANT_READ ||
            written == ESP_TLS_ERR_SSL_WANT_WRITE) {
            if (++transient_retries > RECEIVER_TLS_TRANSIENT_RETRIES) {
                ESP_LOGE(TAG, "TLS write retry limit reached; remaining=%u", (unsigned) length);
                return false;
            }
            vTaskDelay(pdMS_TO_TICKS(10));
            continue;
        }
        if (written <= 0) {
            ESP_LOGE(
                TAG,
                "TLS write failed result=%d remaining=%u",
                (int) written,
                (unsigned) length);
            return false;
        }
        transient_retries = 0;
        cursor += written;
        length -= (size_t) written;
    }
    return true;
}

static bool tls_read_exact(esp_tls_t *tls, void *data, size_t length)
{
    uint8_t *cursor = data;
    unsigned transient_retries = 0;
    while (length > 0) {
        ssize_t received = esp_tls_conn_read(tls, cursor, length);
        if (received == ESP_TLS_ERR_SSL_WANT_READ ||
            received == ESP_TLS_ERR_SSL_WANT_WRITE) {
            if (++transient_retries > RECEIVER_TLS_TRANSIENT_RETRIES) {
                ESP_LOGE(TAG, "TLS read retry limit reached; remaining=%u", (unsigned) length);
                return false;
            }
            vTaskDelay(pdMS_TO_TICKS(10));
            continue;
        }
        if (received <= 0) {
            ESP_LOGE(
                TAG,
                "TLS read failed result=%d remaining=%u",
                (int) received,
                (unsigned) length);
            return false;
        }
        transient_retries = 0;
        cursor += received;
        length -= (size_t) received;
    }
    return true;
}

static esp_tls_t *connect_for_upload(
    receiver_credentials_t *credentials,
    char *error,
    size_t error_size)
{
    if (credentials->pairing_pending && receiver_connection_ping(credentials, error, error_size) != ESP_OK) {
        return NULL;
    }
    esp_tls_t *tls = connect_tls(credentials, credentials->last_address, credentials->port, false);
    if (tls != NULL) {
        return tls;
    }

    if (receiver_connection_ping(credentials, error, error_size) != ESP_OK) {
        return NULL;
    }
    return connect_tls(credentials, credentials->last_address, credentials->port, false);
}

static bool ping_address(const receiver_credentials_t *credentials, const char *address, uint16_t port, bool pairing)
{
    static const char request[] = "CMP1";
    char response[4];
    esp_tls_t *tls = connect_tls(credentials, address, port, pairing);
    if (tls == NULL) {
        return false;
    }
    bool valid = tls_write_all(tls, request, sizeof(request) - 1U) &&
        tls_read_exact(tls, response, sizeof(response)) && memcmp(response, "CMO1", 4) == 0;
    esp_tls_conn_destroy(tls);
    return valid;
}

static bool result_address(const mdns_result_t *result, char *address, size_t address_size)
{
    for (mdns_ip_addr_t *item = result == NULL ? NULL : result->addr; item != NULL; item = item->next) {
        if (item->addr.type == ESP_IPADDR_TYPE_V4) {
            snprintf(address, address_size, IPSTR, IP2STR(&item->addr.u_addr.ip4));
            return true;
        }
    }
    return false;
}

static esp_err_t discover_and_validate(receiver_credentials_t *credentials, char *error, size_t error_size, bool pairing)
{
    mdns_result_t *results = NULL;
    esp_err_t result = mdns_query_ptr("_cry-monitor", "_tcp", 4000, 8, &results);
    if (result != ESP_OK) {
        set_error(error, error_size, "mDNS receiver discovery failed");
        return result;
    }

    result = ESP_ERR_NOT_FOUND;
    for (mdns_result_t *candidate = results; candidate != NULL; candidate = candidate->next) {
        char receiver_id[RECEIVER_UUID_MAX_LENGTH + 1] = {0};
        char address[RECEIVER_ADDRESS_MAX_LENGTH + 1] = {0};
        char pairing_port_text[6] = {0};
        uint16_t pairing_port = 0;
        if (!txt_equals(candidate, "security", "tls-psk-v1") ||
            !txt_equals(candidate, "protocol", "cm1") ||
            !txt_equals(candidate, "version", "1") ||
            !txt_copy(candidate, "receiver_id", receiver_id, sizeof(receiver_id)) ||
            !result_address(candidate, address, sizeof(address)) || candidate->port == 0) {
            continue;
        }
        if (txt_copy(candidate, "pairing_port", pairing_port_text, sizeof(pairing_port_text))) {
            char *end = NULL;
            unsigned long value = strtoul(pairing_port_text, &end, 10);
            if (end != pairing_port_text && *end == '\0' && value > 0 && value <= UINT16_MAX) {
                pairing_port = (uint16_t) value;
            }
        }
        if (pairing && pairing_port == 0) {
            continue;
        }
        if (credentials->receiver_id[0] != '\0' && strcmp(credentials->receiver_id, receiver_id) != 0) {
            continue;
        }
        ESP_LOGI(TAG, "Validating receiver %s at %s:%u", receiver_id, address, candidate->port);
        receiver_credentials_t endpoint = *credentials;
        endpoint.pairing_port = pairing_port;
        if (!ping_address(&endpoint, address, candidate->port, pairing)) {
            continue;
        }
        snprintf(credentials->receiver_id, sizeof(credentials->receiver_id), "%s", receiver_id);
        snprintf(credentials->last_address, sizeof(credentials->last_address), "%s", address);
        credentials->port = candidate->port;
        credentials->pairing_port = pairing_port;
        credentials->valid = true;
        result = ESP_OK;
        break;
    }
    mdns_query_results_free(results);
    if (result != ESP_OK) {
        set_error(error, error_size, "No compatible receiver accepted the pairing code");
    }
    return result;
}

static esp_err_t ensure_mdns(void)
{
    static bool initialized = false;
    if (initialized) {
        return ESP_OK;
    }
    esp_err_t result = mdns_init();
    if (result == ESP_OK || result == ESP_ERR_INVALID_STATE) {
        initialized = true;
        return ESP_OK;
    }
    return result;
}

static esp_err_t finish_pairing(receiver_credentials_t *credentials, char *error, size_t error_size)
{
    // A lost enrollment response is recovered using the already durable device
    // key. Never generate another key or fall back to sending audio with the code.
    bool ready = ping_address(credentials, credentials->last_address, credentials->port, false);
    if (!ready) {
        ESP_RETURN_ON_ERROR(ensure_mdns(), TAG, "Failed to initialize mDNS");
        ready = discover_and_validate(credentials, error, error_size, false) == ESP_OK;
    }
    if (!ready) {
        receiver_credentials_t bootstrap = *credentials;
        memcpy(bootstrap.identity, credentials->pairing_identity, sizeof(bootstrap.identity));
        memcpy(bootstrap.psk, credentials->pairing_psk, sizeof(bootstrap.psk));
        if (!ping_address(&bootstrap, bootstrap.last_address, bootstrap.port, true) &&
            discover_and_validate(&bootstrap, error, error_size, true) != ESP_OK) {
            return ESP_ERR_NOT_FOUND;
        }
        memcpy(credentials->last_address, bootstrap.last_address, sizeof(credentials->last_address));
        credentials->port = bootstrap.port;
        credentials->pairing_port = bootstrap.pairing_port;
        ESP_RETURN_ON_ERROR(receiver_credentials_save(credentials), TAG, "Failed to save enrollment retry state");
        esp_tls_t *tls = connect_tls(&bootstrap, bootstrap.last_address, bootstrap.port, true);
        if (tls == NULL) {
            return ESP_FAIL;
        }
        uint8_t request[4U + RECEIVER_PSK_LENGTH + sizeof(credentials->identity) + RECEIVER_PSK_LENGTH] = {'C', 'M', 'E', '1'};
        char response[4];
        memcpy(request + 4U, bootstrap.psk, RECEIVER_PSK_LENGTH);
        memcpy(request + 4U + RECEIVER_PSK_LENGTH, credentials->identity, sizeof(credentials->identity));
        memcpy(request + 4U + RECEIVER_PSK_LENGTH + sizeof(credentials->identity), credentials->psk, RECEIVER_PSK_LENGTH);
        bool sent = tls_write_all(tls, request, sizeof(request));
        if (sent) {
            // The independent-key handshake below confirms enrollment even when
            // this response is lost during a reload or a network interruption.
            tls_read_exact(tls, response, sizeof(response));
        }
        esp_tls_conn_destroy(tls);
        memset(request, 0, sizeof(request));
        memset(&bootstrap, 0, sizeof(bootstrap));
        for (unsigned attempt = 0; attempt < 5U && !ready; ++attempt) {
            vTaskDelay(pdMS_TO_TICKS(200));
            ready = ping_address(credentials, credentials->last_address, credentials->port, false);
        }
    }
    if (!ready) {
        set_error(error, error_size, "Enrollment incomplete; saved credentials will be retried");
        return ESP_FAIL;
    }
    credentials->pairing_pending = false;
    memset(credentials->pairing_identity, 0, sizeof(credentials->pairing_identity));
    memset(credentials->pairing_psk, 0, sizeof(credentials->pairing_psk));
    ESP_RETURN_ON_ERROR(receiver_credentials_save(credentials), TAG, "Failed to confirm enrollment locally");
    set_error(error, error_size, NULL);
    return ESP_OK;
}

esp_err_t receiver_connection_validate(receiver_credentials_t *credentials, char *error, size_t error_size)
{
    if (credentials == NULL || credentials->identity[0] == '\0') {
        return ESP_ERR_INVALID_ARG;
    }
    if (credentials->valid) {
        return receiver_connection_ping(credentials, error, error_size);
    }
    set_error(error, error_size, NULL);
    ESP_LOGI(TAG, "Discovering a receiver for identity %s", credentials->identity);
    esp_err_t result = ensure_mdns();
    if (result != ESP_OK) {
        set_error(error, error_size, "Failed to initialize mDNS discovery");
        return result;
    }
    ESP_RETURN_ON_ERROR(discover_and_validate(credentials, error, error_size, true), TAG, "Enrollment receiver not found");
    ESP_RETURN_ON_ERROR(receiver_credentials_begin_pairing(credentials), TAG, "Device key generation failed");
    ESP_RETURN_ON_ERROR(receiver_credentials_save(credentials), TAG, "Device key must be durable before enrollment");
    return finish_pairing(credentials, error, error_size);
}

esp_err_t receiver_connection_ping(receiver_credentials_t *credentials, char *error, size_t error_size)
{
    if (credentials == NULL || !credentials->valid) {
        set_error(error, error_size, "Receiver pairing is missing");
        return ESP_ERR_INVALID_STATE;
    }
    set_error(error, error_size, NULL);
    if (credentials->pairing_pending) {
        return finish_pairing(credentials, error, error_size);
    }
    if (credentials->last_address[0] != '\0' && credentials->port != 0 &&
        ping_address(credentials, credentials->last_address, credentials->port, false)) {
        return ESP_OK;
    }
    ESP_RETURN_ON_ERROR(ensure_mdns(), TAG, "Failed to initialize mDNS");
    esp_err_t result = discover_and_validate(credentials, error, error_size, false);
    if (result == ESP_OK) {
        receiver_credentials_save(credentials);
    }
    return result;
}

esp_err_t receiver_connection_send_pcm1(
    receiver_credentials_t *credentials,
    uint32_t sample_rate,
    uint16_t channels,
    uint16_t bits_per_sample,
    const int16_t *first_segment,
    size_t first_segment_samples,
    const int16_t *second_segment,
    size_t second_segment_samples,
    char *error,
    size_t error_size)
{
    pcm1_header_t header = {
        .magic = {'P', 'C', 'M', '1'},
        .sample_rate = sample_rate,
        .channels = channels,
        .bits_per_sample = bits_per_sample,
        .sample_count = first_segment_samples + second_segment_samples,
    };
    if (credentials == NULL || !credentials->valid ||
        (first_segment_samples > 0 && first_segment == NULL) ||
        (second_segment_samples > 0 && second_segment == NULL)) {
        return ESP_ERR_INVALID_ARG;
    }

    esp_tls_t *tls = connect_for_upload(credentials, error, error_size);
    if (tls == NULL) {
        set_error(error, error_size, "TLS connection to receiver failed");
        return ESP_FAIL;
    }

    uint8_t acknowledgement[sizeof(RECEIVER_CLIP_ACK)] = {};
    bool sent = tls_write_all(tls, &header, sizeof(header)) &&
        tls_write_all(tls, first_segment, first_segment_samples * sizeof(*first_segment)) &&
        tls_write_all(tls, second_segment, second_segment_samples * sizeof(*second_segment)) &&
        tls_read_exact(tls, acknowledgement, sizeof(acknowledgement)) &&
        memcmp(acknowledgement, RECEIVER_CLIP_ACK, sizeof(acknowledgement)) == 0;
    esp_tls_conn_destroy(tls);
    if (!sent) {
        set_error(error, error_size, "TLS PCM upload failed");
        return ESP_FAIL;
    }
    set_error(error, error_size, NULL);
    return ESP_OK;
}


esp_err_t receiver_connection_send_pcm2(
    receiver_credentials_t *credentials,
    uint32_t sample_rate,
    uint16_t channels,
    uint16_t bits_per_sample,
    const int16_t *samples,
    size_t sample_count,
    uint32_t pre_trigger_samples,
    float trigger_score,
    float trigger_threshold,
    uint32_t inference_duration_us,
    uint32_t sequence,
    char *error,
    size_t error_size)
{
    if (credentials == NULL || !credentials->valid || samples == NULL || sample_count == 0 ||
        sample_count > UINT32_MAX || pre_trigger_samples > sample_count) {
        return ESP_ERR_INVALID_ARG;
    }

    receiver_upload_session_t *session = NULL;
    esp_err_t result = receiver_connection_open_upload(credentials, &session, error, error_size);
    if (result == ESP_OK) {
        result = receiver_connection_send_pcm2_prepared(
            session, sample_rate, channels, bits_per_sample, samples, sample_count,
            pre_trigger_samples, trigger_score, trigger_threshold, inference_duration_us,
            sequence, error, error_size);
    }
    receiver_connection_close_upload(&session);
    return result;
}

esp_err_t receiver_connection_open_upload(
    receiver_credentials_t *credentials,
    receiver_upload_session_t **session,
    char *error,
    size_t error_size)
{
    if (credentials == NULL || !credentials->valid || session == NULL || *session != NULL) {
        return ESP_ERR_INVALID_ARG;
    }
    esp_tls_t *tls = connect_for_upload(credentials, error, error_size);
    if (tls == NULL) {
        set_error(error, error_size, "TLS connection to receiver failed");
        return ESP_FAIL;
    }
    receiver_upload_session_t *opened = calloc(1, sizeof(*opened));
    if (opened == NULL) {
        esp_tls_conn_destroy(tls);
        set_error(error, error_size, "Failed to allocate upload session");
        return ESP_ERR_NO_MEM;
    }
    opened->tls = tls;
    *session = opened;
    set_error(error, error_size, NULL);
    return ESP_OK;
}

void receiver_connection_close_upload(receiver_upload_session_t **session)
{
    if (session != NULL && *session != NULL) {
        esp_tls_conn_destroy((*session)->tls);
        free(*session);
        *session = NULL;
    }
}

esp_err_t receiver_connection_send_pcm2_prepared(
    receiver_upload_session_t *session,
    uint32_t sample_rate,
    uint16_t channels,
    uint16_t bits_per_sample,
    const int16_t *samples,
    size_t sample_count,
    uint32_t pre_trigger_samples,
    float trigger_score,
    float trigger_threshold,
    uint32_t inference_duration_us,
    uint32_t sequence,
    char *error,
    size_t error_size)
{
    if (samples == NULL) {
        return ESP_ERR_INVALID_ARG;
    }
    ESP_RETURN_ON_ERROR(receiver_connection_begin_pcm2(
        session, sample_rate, channels, bits_per_sample, sample_count, pre_trigger_samples,
        trigger_score, trigger_threshold, inference_duration_us, sequence, error, error_size),
        TAG, "Failed to start PCM2 upload");
    ESP_RETURN_ON_ERROR(receiver_connection_write_pcm2(
        session, samples, sample_count, error, error_size), TAG, "Failed to write PCM2 upload");
    return receiver_connection_finish_pcm2(session, error, error_size);
}

esp_err_t receiver_connection_begin_pcm2(
    receiver_upload_session_t *session,
    uint32_t sample_rate, uint16_t channels, uint16_t bits_per_sample,
    size_t sample_count, uint32_t pre_trigger_samples,
    float trigger_score, float trigger_threshold,
    uint32_t inference_duration_us, uint32_t sequence,
    char *error, size_t error_size)
{
    if (session == NULL || session->tls == NULL || sample_count == 0 ||
        sample_count > SIZE_MAX / sizeof(int16_t) ||
        sample_count > UINT32_MAX || pre_trigger_samples > sample_count) {
        return ESP_ERR_INVALID_ARG;
    }
    if (session->used) {
        set_error(error, error_size, "Upload session already consumed");
        return ESP_ERR_INVALID_STATE;
    }
    // The receiver consumes one clip per connection. Any partial write or lost
    // acknowledgment requires a fresh connection with the same clip metadata.
    session->used = true;
    session->expected_samples = sample_count;
    pcm2_header_t header = {
        .magic = {'P', 'C', 'M', '2'},
        .sample_rate = sample_rate,
        .channels = channels,
        .bits_per_sample = bits_per_sample,
        .sample_count = (uint32_t) sample_count,
        .pre_trigger_samples = pre_trigger_samples,
        .trigger_score = trigger_score,
        .trigger_threshold = trigger_threshold,
        .inference_duration_us = inference_duration_us,
        .sequence = sequence,
    };

    if (!tls_write_all(session->tls, &header, sizeof(header))) {
        session->failed = true;
        set_error(error, error_size, "TLS PCM header upload failed");
        return ESP_FAIL;
    }
    set_error(error, error_size, NULL);
    return ESP_OK;
}

esp_err_t receiver_connection_write_pcm2(
    receiver_upload_session_t *session, const int16_t *samples, size_t sample_count,
    char *error, size_t error_size)
{
    if (session == NULL || session->tls == NULL || samples == NULL || sample_count == 0) {
        return ESP_ERR_INVALID_ARG;
    }
    if (!session->used || session->failed || session->finished) {
        return ESP_ERR_INVALID_STATE;
    }
    if (sample_count > session->expected_samples - session->sent_samples) {
        set_error(error, error_size, "PCM chunk exceeds the declared clip length");
        return ESP_ERR_INVALID_ARG;
    }
    if (!tls_write_all(session->tls, samples, sample_count * sizeof(*samples))) {
        session->failed = true;
        set_error(error, error_size, "TLS PCM chunk upload failed");
        return ESP_FAIL;
    }
    session->sent_samples += sample_count;
    set_error(error, error_size, NULL);
    return ESP_OK;
}

esp_err_t receiver_connection_finish_pcm2(
    receiver_upload_session_t *session, char *error, size_t error_size)
{
    if (session == NULL || session->tls == NULL) {
        return ESP_ERR_INVALID_ARG;
    }
    if (!session->used || session->failed || session->finished ||
        session->sent_samples != session->expected_samples) {
        set_error(error, error_size, "PCM upload is incomplete or already consumed");
        return ESP_ERR_INVALID_STATE;
    }
    session->finished = true;
    uint8_t acknowledgement[sizeof(RECEIVER_CLIP_ACK)] = {};
    bool sent = tls_read_exact(session->tls, acknowledgement, sizeof(acknowledgement)) &&
        memcmp(acknowledgement, RECEIVER_CLIP_ACK, sizeof(acknowledgement)) == 0;
    if (!sent) {
        set_error(error, error_size, "TLS PCM upload failed");
        return ESP_FAIL;
    }
    set_error(error, error_size, NULL);
    return ESP_OK;
}
