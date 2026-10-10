/* SDK boundary doubles for exercising the production pairing code on a host. */
#ifndef RECEIVER_PAIRING_TEST_H
#define RECEIVER_PAIRING_TEST_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/types.h>

typedef int esp_err_t;
#define ESP_OK 0
#define ESP_FAIL -1
#define ESP_ERR_INVALID_ARG -2
#define ESP_ERR_INVALID_SIZE -3
#define ESP_ERR_INVALID_STATE -4
#define ESP_ERR_INVALID_VERSION -5
#define ESP_ERR_INVALID_CRC -6
#define ESP_ERR_NOT_FOUND -7
#define ESP_ERR_NVS_NOT_FOUND -8
#define ESP_ERR_TIMEOUT -9
#define ESP_ERR_NO_MEM -12
#define ESP_LOGI(...) ((void) 0)
#define ESP_LOGW(...) ((void) 0)
#define ESP_LOGE(...) ((void) 0)
#define ESP_RETURN_ON_ERROR(expr, ...) do { int result_ = (expr); if (result_ != ESP_OK) return result_; } while (0)
#define ESP_RETURN_ON_FALSE(expr, error, ...) do { if (!(expr)) return (error); } while (0)
#define ESP_GOTO_ON_ERROR(expr, label, ...) do { ret = (expr); if (ret != ESP_OK) goto label; } while (0)
#define ESP_GOTO_ON_FALSE(expr, error, label, ...) do { if (!(expr)) { ret = (error); goto label; } } while (0)

typedef int nvs_handle_t;
#define NVS_READONLY 0
#define NVS_READWRITE 1
int nvs_open(const char *, int, nvs_handle_t *);
int nvs_get_blob(nvs_handle_t, const char *, void *, size_t *);
int nvs_get_u8(nvs_handle_t, const char *, uint8_t *);
int nvs_get_str(nvs_handle_t, const char *, char *, size_t *);
int nvs_get_u16(nvs_handle_t, const char *, uint16_t *);
int nvs_set_blob(nvs_handle_t, const char *, const void *, size_t);
int nvs_commit(nvs_handle_t);
int nvs_erase_all(nvs_handle_t);
void nvs_close(nvs_handle_t);

typedef int psa_key_attributes_t;
typedef int psa_key_id_t;
typedef int psa_status_t;
#define PSA_KEY_ATTRIBUTES_INIT 0
#define PSA_SUCCESS 0
#define PSA_KEY_USAGE_SIGN_MESSAGE 1
#define PSA_ALG_SHA_256 1
#define PSA_ALG_HMAC(x) (x)
#define PSA_KEY_TYPE_HMAC 1
#define psa_set_key_usage_flags(...) ((void) 0)
#define psa_set_key_algorithm(...) ((void) 0)
#define psa_set_key_type(...) ((void) 0)
#define psa_set_key_bits(...) ((void) 0)
int psa_crypto_init(void);
int psa_import_key(const psa_key_attributes_t *, const uint8_t *, size_t, psa_key_id_t *);
int psa_mac_compute(psa_key_id_t, int, const uint8_t *, size_t, uint8_t *, size_t, size_t *);
int psa_destroy_key(psa_key_id_t);
int psa_hash_compute(int, const uint8_t *, size_t, uint8_t *, size_t, size_t *);
void esp_fill_random(void *, size_t);

#define CONFIG_MBEDTLS_SSL_PROTO_TLS1_3 1
#define CONFIG_MBEDTLS_SSL_TLS1_3_KEXM_PSK_EPHEMERAL 1
#define CONFIG_MBEDTLS_SSL_TLS1_3_KEXM_PSK 0
#define CONFIG_MBEDTLS_SSL_EARLY_DATA 0
#define MBEDTLS_TLS1_3_CHACHA20_POLY1305_SHA256 0x1303
#define ESP_TLS_VER_TLS_1_3 13
#define ESP_TLS_ERR_SSL_WANT_READ -10
#define ESP_TLS_ERR_SSL_WANT_WRITE -11
#define MALLOC_CAP_INTERNAL 1
#define MALLOC_CAP_8BIT 2
#define MALLOC_CAP_SPIRAM 4
typedef struct { const uint8_t *key; size_t key_size; const char *hint; } psk_hint_key_t;
typedef struct { int timeout_ms; psk_hint_key_t *psk_hint_key; const int *ciphersuites_list; int tls_version; } esp_tls_cfg_t;
typedef struct { bool pairing; bool pcm_upload; uint8_t response[4]; } esp_tls_t;
typedef esp_tls_t mbedtls_ssl_context;
esp_tls_t *esp_tls_init(void);
int esp_tls_conn_new_sync(const char *, size_t, int, const esp_tls_cfg_t *, esp_tls_t *);
void esp_tls_conn_destroy(esp_tls_t *);
ssize_t esp_tls_conn_write(esp_tls_t *, const void *, size_t);
ssize_t esp_tls_conn_read(esp_tls_t *, void *, size_t);
mbedtls_ssl_context *esp_tls_get_ssl_context(esp_tls_t *);
const char *mbedtls_ssl_get_version(mbedtls_ssl_context *);
const char *mbedtls_ssl_get_ciphersuite(mbedtls_ssl_context *);
size_t heap_caps_get_free_size(int);
size_t heap_caps_get_largest_free_block(int);
#define pdMS_TO_TICKS(x) (x)
void vTaskDelay(unsigned);

#define ESP_IPADDR_TYPE_V4 4
#define IPSTR "%u.%u.%u.%u"
#define IP2STR(x) 127U, 0U, 0U, 1U
typedef struct mdns_ip_addr { struct { int type; union { uint32_t ip4; } u_addr; } addr; struct mdns_ip_addr *next; } mdns_ip_addr_t;
typedef struct { const char *key; const char *value; } mdns_txt_item_t;
typedef struct mdns_result { size_t txt_count; mdns_txt_item_t *txt; size_t *txt_value_len; mdns_ip_addr_t *addr; uint16_t port; struct mdns_result *next; } mdns_result_t;
int mdns_init(void);
int mdns_query_ptr(const char *, const char *, unsigned, unsigned, mdns_result_t **);
void mdns_query_results_free(mdns_result_t *);
#endif
