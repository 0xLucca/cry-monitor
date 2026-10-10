/* Fault-injection tests of the actual firmware enrollment and NVS functions.
 * Crypto/network boundaries are doubles; real TLS is covered by the gateway
 * integration suite, and the production firmware is built against ESP-IDF. */
#include <assert.h>
#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "modules/receiver_connection/receiver_connection.h"

static receiver_credentials_t durable, staged;
static bool has_record, legacy, corrupt, boot_active, registered;
static bool fail_save, fail_finalize, cut_local, cut_remote;
static uint8_t bootstrap_key[32], device_key[32];
static unsigned enrollments;
static jmp_buf reset_boundary;
static unsigned active_connections, connection_attempts;
static size_t write_limit, uploaded_bytes, fail_write_after;
static uint8_t uploaded[160036];
static unsigned ack_reads;
static const char *pcm2_fixture_path;
static bool bad_clip_ack;

int nvs_open(const char *name, int mode, nvs_handle_t *handle)
{ (void) name; *handle = 1; return mode == NVS_READONLY && !has_record && !legacy ? ESP_ERR_NVS_NOT_FOUND : ESP_OK; }
int nvs_get_blob(nvs_handle_t handle, const char *name, void *value, size_t *length)
{
    (void) handle;
    if (strcmp(name, "record_v2") == 0 && has_record) {
        assert(*length >= sizeof(durable));
        memcpy(value, &durable, sizeof(durable));
        *length = sizeof(durable) - (corrupt ? 1 : 0);
        return ESP_OK;
    }
    if (strcmp(name, "psk") == 0 && legacy) {
        memcpy(value, device_key, 32); *length = 32; return ESP_OK;
    }
    return ESP_ERR_NVS_NOT_FOUND;
}
int nvs_get_u8(nvs_handle_t handle, const char *name, uint8_t *value)
{ (void) handle; (void) name; *value = 1; return legacy ? ESP_OK : ESP_ERR_NVS_NOT_FOUND; }
int nvs_get_str(nvs_handle_t handle, const char *name, char *value, size_t *length)
{
    (void) handle;
    const char *text = strcmp(name, "identity") == 0 ? "esp32-0011223344556677" :
        strcmp(name, "address") == 0 ? "127.0.0.1" : "receiver-test";
    assert(*length > strlen(text)); strcpy(value, text); *length = strlen(text) + 1; return ESP_OK;
}
int nvs_get_u16(nvs_handle_t handle, const char *name, uint16_t *value)
{ (void) handle; (void) name; *value = 3333; return ESP_OK; }
int nvs_set_blob(nvs_handle_t handle, const char *name, const void *value, size_t length)
{ (void) handle; assert(strcmp(name, "record_v2") == 0); assert(length == sizeof(staged)); staged = *(const receiver_credentials_t *) value; return ESP_OK; }
int nvs_commit(nvs_handle_t handle)
{
    (void) handle;
    if (fail_save || (fail_finalize && !staged.pairing_pending)) return ESP_FAIL;
    durable = staged; has_record = true;
    if (cut_local) { cut_local = false; longjmp(reset_boundary, 1); }
    return ESP_OK;
}
void nvs_close(nvs_handle_t handle) { (void) handle; }
int nvs_erase_all(nvs_handle_t handle) { (void) handle; assert(!"Persistent credentials must never be erased"); return ESP_FAIL; }

int psa_crypto_init(void) { return PSA_SUCCESS; }
int psa_import_key(const psa_key_attributes_t *a, const uint8_t *k, size_t n, psa_key_id_t *id)
{ (void) a; (void) k; (void) n; *id = 1; return PSA_SUCCESS; }
int psa_mac_compute(psa_key_id_t id, int a, const uint8_t *m, size_t n, uint8_t *out, size_t size, size_t *length)
{ (void) id; (void) a; (void) m; (void) n; assert(size == 32); memset(out, 7, size); *length = size; return PSA_SUCCESS; }
int psa_destroy_key(psa_key_id_t id) { (void) id; return PSA_SUCCESS; }
int psa_hash_compute(int a, const uint8_t *input, size_t n, uint8_t *out, size_t size, size_t *length)
{ (void) a; (void) input; (void) n; assert(size == 32); for (size_t i = 0; i < size; ++i) out[i] = (uint8_t) i; *length = size; return PSA_SUCCESS; }
void esp_fill_random(void *out, size_t size) { memset(out, 0xa5, size); }

esp_tls_t *esp_tls_init(void) { ++active_connections; return calloc(1, sizeof(esp_tls_t)); }
int esp_tls_conn_new_sync(const char *address, size_t length, int port, const esp_tls_cfg_t *config, esp_tls_t *tls)
{
    (void) address; (void) length;
    ++connection_attempts;
    assert(config->tls_version == ESP_TLS_VER_TLS_1_3);
    assert(config->ciphersuites_list[0] == MBEDTLS_TLS1_3_CHACHA20_POLY1305_SHA256);
    assert(config->psk_hint_key->key_size == 32);
    tls->pairing = port == 3334;
    return tls->pairing ? boot_active && memcmp(config->psk_hint_key->key, bootstrap_key, 32) == 0 :
        registered && memcmp(config->psk_hint_key->key, device_key, 32) == 0;
}
void esp_tls_conn_destroy(esp_tls_t *tls) { assert(active_connections > 0); --active_connections; free(tls); }
ssize_t esp_tls_conn_write(esp_tls_t *tls, const void *value, size_t length)
{
    const uint8_t *data = value;
    if (tls->pcm_upload || (length >= 4 && memcmp(data, "PCM2", 4) == 0)) {
        assert(!tls->pairing);
        tls->pcm_upload = true;
        if (fail_write_after && uploaded_bytes >= fail_write_after) return -1;
        if (write_limit && length > write_limit) length = write_limit;
        assert(uploaded_bytes + length <= sizeof(uploaded));
        memcpy(uploaded + uploaded_bytes, data, length);
        uploaded_bytes += length;
        memcpy(tls->response, bad_clip_ack ? "FAIL" : "CMO2", 4);
    } else if (length == 4 && memcmp(data, "CMP1", 4) == 0) {
        memcpy(tls->response, "CMO1", 4);
    } else {
        assert(tls->pairing && boot_active);
        assert(length == 92 && memcmp(data, "CME1", 4) == 0);
        assert(memcmp(data + 4, bootstrap_key, 32) == 0);
        // The Pi must never consume a code before the ESP can recover its key.
        assert(has_record && durable.pairing_pending);
        assert(memcmp(durable.psk, data + 60, 32) == 0);
        assert(memcmp(durable.identity, data + 36, 24) == 0);
        assert(memcmp(data + 4, data + 60, 32) != 0);
        memcpy(device_key, data + 60, 32);
        registered = true; boot_active = false; ++enrollments;
        if (cut_remote) { cut_remote = false; esp_tls_conn_destroy(tls); longjmp(reset_boundary, 1); }
        memcpy(tls->response, "CMA1", 4);
    }
    return (ssize_t) length;
}
ssize_t esp_tls_conn_read(esp_tls_t *tls, void *value, size_t length)
{ assert(length == 4); if (tls->pcm_upload) ++ack_reads; memcpy(value, tls->response, length); return (ssize_t) length; }
mbedtls_ssl_context *esp_tls_get_ssl_context(esp_tls_t *tls) { return tls; }
const char *mbedtls_ssl_get_version(mbedtls_ssl_context *tls) { (void) tls; return "TLSv1.3"; }
const char *mbedtls_ssl_get_ciphersuite(mbedtls_ssl_context *tls) { (void) tls; return "CHACHA20"; }
size_t heap_caps_get_free_size(int caps) { (void) caps; return 1000000; }
size_t heap_caps_get_largest_free_block(int caps) { return heap_caps_get_free_size(caps); }
void vTaskDelay(unsigned ticks) { (void) ticks; }

int mdns_init(void) { return ESP_OK; }
int mdns_query_ptr(const char *service, const char *protocol, unsigned timeout, unsigned count, mdns_result_t **result)
{
    (void) service; (void) protocol; (void) timeout; (void) count;
    static mdns_txt_item_t txt[] = {{"security", "tls-psk-v1"}, {"protocol", "cm1"},
        {"version", "1"}, {"receiver_id", "receiver-test"}, {"pairing_port", "3334"}};
    static mdns_ip_addr_t ip = {.addr.type = ESP_IPADDR_TYPE_V4};
    static mdns_result_t candidate = {.txt_count = 5, .txt = txt, .addr = &ip, .port = 3333};
    *result = &candidate; return ESP_OK;
}
void mdns_query_results_free(mdns_result_t *result) { (void) result; }

static receiver_credentials_t fresh(void)
{
    has_record = legacy = corrupt = registered = false;
    fail_save = fail_finalize = cut_local = cut_remote = false;
    boot_active = true; enrollments = 0;
    write_limit = uploaded_bytes = fail_write_after = 0;
    bad_clip_ack = false;
    memset(&durable, 0, sizeof(durable));
    memset(bootstrap_key, 7, 32);
    receiver_credentials_t credentials = {0};
    strcpy(credentials.identity, "esp32-0011223344556677");
    memcpy(credentials.psk, bootstrap_key, 32);
    return credentials;
}

static void recovered(void)
{
    receiver_credentials_t credentials;
    assert(receiver_credentials_load(&credentials) == ESP_OK && credentials.pairing_pending);
    assert(receiver_connection_ping(&credentials, NULL, 0) == ESP_OK);
    assert(!durable.pairing_pending && registered && !boot_active && enrollments == 1);
    uint8_t zero[32] = {0};
    assert(memcmp(durable.pairing_psk, zero, 32) == 0);
}

static void test_progressive_upload(receiver_credentials_t *credentials)
{
    static int16_t samples[80000];
    static uint8_t reference[sizeof(uploaded)];
    for (size_t i = 0; i < 80000; ++i) samples[i] = (int16_t) ((i * 7919U) ^ (i >> 2));
    uploaded_bytes = 0; write_limit = 0;
    assert(receiver_connection_send_pcm2(credentials, 16000, 1, 16, samples, 80000,
        20224, 0.9f, 0.475f, 76000, 17, NULL, 0) == ESP_OK);
    assert(uploaded_bytes == sizeof(reference));
    memcpy(reference, uploaded, sizeof(reference));
    if (pcm2_fixture_path != NULL) {
        FILE *fixture = fopen(pcm2_fixture_path, "wb");
        assert(fixture != NULL);
        assert(fwrite(reference, 1, sizeof(reference), fixture) == sizeof(reference));
        assert(fclose(fixture) == 0);
    }

    receiver_upload_session_t *session = NULL;
    uploaded_bytes = 0; write_limit = 37;
    unsigned reads_before = ack_reads;
    assert(receiver_connection_open_upload(credentials, &session, NULL, 0) == ESP_OK);
    assert(receiver_connection_write_pcm2(session, samples, 1, NULL, 0) == ESP_ERR_INVALID_STATE);
    assert(receiver_connection_finish_pcm2(session, NULL, 0) == ESP_ERR_INVALID_STATE);
    assert(receiver_connection_begin_pcm2(session, 16000, 1, 16, 80000,
        20224, 0.9f, 0.475f, 76000, 17, NULL, 0) == ESP_OK);
    assert(uploaded_bytes == 36 && ack_reads == reads_before);
    const size_t chunks[] = {1, 511, 2048, 97, 4096, 512};
    for (size_t sent = 0, index = 0; sent < 80000; ++index) {
        size_t count = chunks[index % (sizeof(chunks) / sizeof(chunks[0]))];
        if (count > 80000 - sent) count = 80000 - sent;
        assert(receiver_connection_finish_pcm2(session, NULL, 0) == ESP_ERR_INVALID_STATE);
        assert(receiver_connection_write_pcm2(session, samples + sent, count, NULL, 0) == ESP_OK);
        sent += count;
        assert(uploaded_bytes == 36 + sent * sizeof(int16_t));
        assert(memcmp(uploaded, reference, uploaded_bytes) == 0);
        vTaskDelay(5); // New audio may arrive between writes; no ACK may be read yet.
    }
    assert(ack_reads == reads_before);
    assert(receiver_connection_write_pcm2(session, samples, 1, NULL, 0) == ESP_ERR_INVALID_ARG);
    assert(receiver_connection_finish_pcm2(session, NULL, 0) == ESP_OK);
    assert(ack_reads == reads_before + 1);
    assert(memcmp(uploaded, reference, sizeof(reference)) == 0);
    assert(receiver_connection_finish_pcm2(session, NULL, 0) == ESP_ERR_INVALID_STATE);
    assert(receiver_connection_write_pcm2(session, samples, 1, NULL, 0) == ESP_ERR_INVALID_STATE);
    receiver_connection_close_upload(&session);

    uploaded_bytes = 0; fail_write_after = 50;
    assert(receiver_connection_open_upload(credentials, &session, NULL, 0) == ESP_OK);
    assert(receiver_connection_begin_pcm2(session, 16000, 1, 16, 80000,
        20224, 0.9f, 0.475f, 76000, 17, NULL, 0) == ESP_OK);
    assert(receiver_connection_write_pcm2(session, samples, 512, NULL, 0) == ESP_FAIL);
    fail_write_after = 0;
    assert(receiver_connection_write_pcm2(session, samples, 512, NULL, 0) == ESP_ERR_INVALID_STATE);
    assert(receiver_connection_finish_pcm2(session, NULL, 0) == ESP_ERR_INVALID_STATE);
    receiver_connection_close_upload(&session);

    // A fresh session restarts at sample zero with identical metadata and bytes.
    uploaded_bytes = 0; write_limit = 0;
    assert(receiver_connection_send_pcm2(credentials, 16000, 1, 16, samples, 80000,
        20224, 0.9f, 0.475f, 76000, 17, NULL, 0) == ESP_OK);
    assert(uploaded_bytes == sizeof(reference));
    assert(memcmp(uploaded, reference, sizeof(reference)) == 0);
    assert(active_connections == 0);
    puts("Progressive PCM2: all 80000 samples and 36 header bytes match buffered upload exactly; partial writes, bounds, completion and retry passed");
}

int main(int argc, char **argv)
{
    pcm2_fixture_path = argc > 1 ? argv[1] : NULL;
    receiver_credentials_t credentials = fresh();
    assert(receiver_connection_validate(&credentials, NULL, 0) == ESP_OK);
    assert(enrollments == 1 && !boot_active && !durable.pairing_pending);
    credentials.psk[0] ^= 1;
    assert(receiver_credentials_save(&credentials) == ESP_ERR_INVALID_STATE);

    credentials = fresh(); fail_save = true;
    assert(receiver_connection_validate(&credentials, NULL, 0) != ESP_OK);
    assert(!has_record && boot_active && enrollments == 0);

    credentials = fresh(); cut_local = true;
    if (setjmp(reset_boundary) == 0) {
        receiver_connection_validate(&credentials, NULL, 0);
        assert(!"Expected reset after local persistence");
    }
    recovered();

    credentials = fresh(); cut_remote = true;
    if (setjmp(reset_boundary) == 0) {
        receiver_connection_validate(&credentials, NULL, 0);
        assert(!"Expected reset after Pi consumption, before acknowledgment");
    }
    recovered();

    credentials = fresh(); fail_finalize = true;
    assert(receiver_connection_validate(&credentials, NULL, 0) != ESP_OK);
    fail_finalize = false; recovered();

    credentials = fresh(); legacy = registered = true; boot_active = false;
    memcpy(device_key, bootstrap_key, 32);
    assert(receiver_credentials_load(&credentials) == ESP_OK && credentials.valid);
    assert(receiver_connection_validate(&credentials, NULL, 0) == ESP_OK);
    assert(!has_record && enrollments == 0);
    durable = credentials; has_record = corrupt = true;
    assert(receiver_credentials_load(&credentials) == ESP_ERR_INVALID_STATE);

    puts("7 firmware enrollment/persistence fault scenarios passed");

    credentials = fresh();
    assert(receiver_connection_validate(&credentials, NULL, 0) == ESP_OK);
    assert(active_connections == 0);
    static int16_t samples[6000];
    for (size_t index = 0; index < 6000; ++index) samples[index] = (int16_t) index;
    receiver_upload_session_t *session = NULL;
    unsigned attempts_before = connection_attempts;
    assert(receiver_connection_open_upload(&credentials, &session, NULL, 0) == ESP_OK);
    assert(session != NULL && active_connections == 1);
    assert(connection_attempts == attempts_before + 1 && uploaded_bytes == 0);
    // An open connection sends no header or samples while recording continues.
    vTaskDelay(3500);
    assert(uploaded_bytes == 0);
    write_limit = 7; // Force partial header writes and multiple PCM chunks.
    assert(receiver_connection_send_pcm2_prepared(session, 16000, 1, 16, samples, 6000,
        2000, 0.9f, 0.5f, 1234, 42, NULL, 0) == ESP_OK);
    assert(connection_attempts == attempts_before + 1);
    assert(uploaded_bytes == 36 + sizeof(samples));
    assert(memcmp(uploaded, "PCM2", 4) == 0);
    uint32_t field;
    memcpy(&field, uploaded + 12, 4); assert(field == 6000);
    memcpy(&field, uploaded + 16, 4); assert(field == 2000);
    memcpy(&field, uploaded + 32, 4); assert(field == 42);
    assert(memcmp(uploaded + 36, samples, sizeof(samples)) == 0);
    assert(receiver_connection_send_pcm2_prepared(session, 16000, 1, 16, samples, 6000,
        2000, 0.9f, 0.5f, 1234, 42, NULL, 0) == ESP_ERR_INVALID_STATE);
    receiver_connection_close_upload(&session);
    receiver_connection_close_upload(&session);
    assert(session == NULL && active_connections == 0);

    uploaded_bytes = 0;
    assert(receiver_connection_open_upload(&credentials, &session, NULL, 0) == ESP_OK);
    receiver_connection_close_upload(&session); // Cancelled capture.
    assert(active_connections == 0 && uploaded_bytes == 0);

    assert(receiver_connection_open_upload(&credentials, &session, NULL, 0) == ESP_OK);
    assert(receiver_connection_send_pcm2_prepared(session, 16000, 1, 16, samples, 6000,
        6001, 0.9f, 0.5f, 1234, 42, NULL, 0) == ESP_ERR_INVALID_ARG);
    assert(uploaded_bytes == 0);
    receiver_connection_close_upload(&session);

    bad_clip_ack = true;
    assert(receiver_connection_send_pcm2(&credentials, 16000, 1, 16, samples, 6000,
        2000, 0.9f, 0.5f, 1234, 42, NULL, 0) == ESP_FAIL);
    assert(active_connections == 0);
    bad_clip_ack = false; uploaded_bytes = 0; fail_write_after = 50;
    assert(receiver_connection_send_pcm2(&credentials, 16000, 1, 16, samples, 6000,
        2000, 0.9f, 0.5f, 1234, 42, NULL, 0) == ESP_FAIL);
    assert(active_connections == 0 && uploaded_bytes < 36 + sizeof(samples));
    fail_write_after = 0; uploaded_bytes = 0;
    assert(receiver_connection_send_pcm2(&credentials, 16000, 1, 16, samples, 6000,
        2000, 0.9f, 0.5f, 1234, 42, NULL, 0) == ESP_OK);
    assert(active_connections == 0 && uploaded_bytes == 36 + sizeof(samples));

    test_progressive_upload(&credentials);
    credentials.psk[0] ^= 1;
    assert(receiver_connection_open_upload(&credentials, &session, NULL, 0) != ESP_OK);
    assert(session == NULL && active_connections == 0);
    puts("Prepared upload checks passed: one handshake, deferred audio, partial writes, cancellation, single use, invalid metadata, bad ACK, failed write, retry, failed connection");
    return 0;
}
