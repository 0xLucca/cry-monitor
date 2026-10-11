#include "modules/wifi_station/wifi_station.h"

#include <assert.h>
#include <stdio.h>
#include <string.h>

static esp_event_handler_t s_handler;
static void *s_handler_arg;
static wifi_config_t s_config;
static wifi_config_t s_setup_config;
static unsigned s_random_calls;
static wifi_ap_record_t s_ap;
static bool s_ap_available;
static bool s_radio_started;
static unsigned s_connect_calls;
static unsigned s_config_calls;
static esp_err_t s_get_config_error;
static esp_err_t s_set_config_error;
static esp_err_t s_connect_error;
static wifi_credentials_t s_credentials = {
    .ssid = "test-network", .password = "test-password", .valid = true,
};
static const uint8_t s_first_bssid[6] = {0x02, 0x11, 0x22, 0x33, 0x44, 0x55};
static const uint8_t s_second_bssid[6] = {0x02, 0x66, 0x77, 0x88, 0x99, 0xaa};

void test_log(const char *tag, const char *format, ...) { (void) tag; (void) format; }
const char *esp_err_to_name(esp_err_t error) { (void) error; return "injected error"; }
EventGroupHandle_t xEventGroupCreate(void)
{
    static EventBits_t groups[32];
    static size_t count;
    assert(count < 32);
    return &groups[count++];
}
EventBits_t xEventGroupSetBits(EventGroupHandle_t group, EventBits_t bits) { return *group |= bits; }
EventBits_t xEventGroupClearBits(EventGroupHandle_t group, EventBits_t bits) { return *group &= ~bits; }
EventBits_t xEventGroupWaitBits(EventGroupHandle_t group, EventBits_t bits, int clear, int all, TickType_t timeout)
{ (void) bits; (void) clear; (void) all; (void) timeout; return *group; }
SemaphoreHandle_t xSemaphoreCreateMutex(void)
{
    static bool mutexes[32];
    static size_t count;
    assert(count < 32);
    return &mutexes[count++];
}
int xSemaphoreTake(SemaphoreHandle_t mutex, TickType_t timeout)
{ (void) timeout; assert(!*mutex); *mutex = true; return 1; }
int xSemaphoreGive(SemaphoreHandle_t mutex) { assert(*mutex); *mutex = false; return 1; }
esp_err_t esp_event_loop_create_default(void) { return ESP_OK; }
esp_err_t esp_event_handler_instance_register(esp_event_base_t base, int32_t id, esp_event_handler_t handler,
                                             void *arg, esp_event_handler_instance_t *instance)
{ (void) base; (void) id; (void) instance; s_handler = handler; s_handler_arg = arg; return ESP_OK; }
esp_err_t esp_netif_init(void) { return ESP_OK; }
esp_netif_t *esp_netif_create_default_wifi_sta(void) { static esp_netif_t netif; return &netif; }
esp_netif_t *esp_netif_create_default_wifi_ap(void) { static esp_netif_t netif; return &netif; }
esp_err_t esp_wifi_init(const wifi_init_config_t *config) { (void) config; s_radio_started = false; return ESP_OK; }
esp_err_t esp_wifi_set_storage(wifi_storage_t storage) { assert(storage == WIFI_STORAGE_RAM); return ESP_OK; }
esp_err_t esp_wifi_set_mode(wifi_mode_t mode) { (void) mode; return ESP_OK; }
esp_err_t esp_wifi_start(void) { s_radio_started = true; return ESP_OK; }
esp_err_t esp_wifi_stop(void) { s_radio_started = false; return ESP_OK; }
esp_err_t esp_wifi_disconnect(void) { return ESP_OK; }
esp_err_t esp_wifi_connect(void) { assert(s_radio_started); ++s_connect_calls; return s_connect_error; }
esp_err_t esp_wifi_set_config(wifi_interface_t interface, wifi_config_t *config)
{
    if (interface == WIFI_IF_AP) {
        s_setup_config = *config;
        return ESP_OK;
    }
    assert(interface == WIFI_IF_STA);
    ++s_config_calls;
    if (s_set_config_error != ESP_OK) { return s_set_config_error; }
    s_config = *config;
    return ESP_OK;
}
esp_err_t esp_wifi_get_config(wifi_interface_t interface, wifi_config_t *config)
{
    assert(interface == WIFI_IF_STA);
    if (s_get_config_error != ESP_OK) { return s_get_config_error; }
    *config = s_config;
    return ESP_OK;
}
esp_err_t esp_wifi_sta_get_ap_info(wifi_ap_record_t *record)
{ *record = s_ap; return s_ap_available ? ESP_OK : ESP_FAIL; }
esp_err_t esp_wifi_scan_start(const void *config, bool block) { (void) config; (void) block; return ESP_OK; }
esp_err_t esp_wifi_scan_get_ap_num(uint16_t *count) { *count = 0; return ESP_OK; }
esp_err_t esp_wifi_scan_get_ap_records(uint16_t *count, wifi_ap_record_t *records)
{ (void) records; *count = 0; return ESP_OK; }
esp_err_t esp_read_mac(uint8_t *mac, int interface)
{ (void) interface; memcpy(mac, s_first_bssid, 6); return ESP_OK; }
void esp_fill_random(void *buffer, size_t size) { ++s_random_calls; memset(buffer, 0xab, size); }

static void disconnected(wifi_err_reason_t reason)
{
    wifi_event_sta_disconnected_t event = {.reason = reason};
    s_handler(s_handler_arg, WIFI_EVENT, WIFI_EVENT_STA_DISCONNECTED, &event);
}

static void got_ip(const uint8_t *bssid, uint8_t channel)
{
    memset(&s_ap, 0, sizeof(s_ap));
    memcpy(s_ap.ssid, s_config.sta.ssid, sizeof(s_config.sta.ssid));
    memcpy(s_ap.bssid, bssid, 6);
    s_ap.primary = channel;
    ip_event_got_ip_t event = {.ip_info = {.ip = 1}};
    s_handler(s_handler_arg, IP_EVENT, IP_EVENT_STA_GOT_IP, &event);
}

static void connect_new_station(wifi_station_t *station)
{
    assert(wifi_station_init(station) == ESP_OK);
    assert(wifi_station_connect(station, &s_credentials) == ESP_OK);
    assert(s_config.sta.scan_method == WIFI_FAST_SCAN);
    assert(memcmp(s_config.sta.ssid, s_credentials.ssid, strlen(s_credentials.ssid)) == 0);
    assert(strcmp((const char *) s_config.sta.password, s_credentials.password) == 0);
    assert(!wifi_station_wait_until_connected(station, 0));
}

static void learn_ap(wifi_station_t *station)
{
    connect_new_station(station);
    s_ap_available = true;
    got_ip(s_first_bssid, 7);
    assert(wifi_station_wait_until_connected(station, 0));
    wifi_station_stop_driver(station);
}

static void assert_hint(const uint8_t *bssid, uint8_t channel)
{
    assert(s_config.sta.bssid_set);
    assert(s_config.sta.channel == channel);
    assert(memcmp(s_config.sta.bssid, bssid, 6) == 0);
}

static void assert_no_hint(void)
{
    const uint8_t empty[6] = {0};
    assert(!s_config.sta.bssid_set);
    assert(s_config.sta.channel == 0);
    assert(memcmp(s_config.sta.bssid, empty, 6) == 0);
}

int main(int argc, char **argv)
{
    assert(argc == 2);
    wifi_station_t station;
    if (strcmp(argv[1], "deep-sleep") == 0) {
        connect_new_station(&station);
        assert_no_hint();
        s_ap_available = true;
        got_ip(s_first_bssid, 7);
        wifi_station_stop_driver(&station);
        // Recreate all ordinary station state, as the app does after deep sleep.
        connect_new_station(&station);
        assert_hint(s_first_bssid, 7);
        got_ip(s_first_bssid, 11);
        wifi_station_stop_driver(&station);
        connect_new_station(&station);
        assert_hint(s_first_bssid, 11);
    } else if (strcmp(argv[1], "fallback") == 0) {
        learn_ap(&station);
        connect_new_station(&station);
        assert_hint(s_first_bssid, 7);
        unsigned calls = s_connect_calls;
        disconnected(WIFI_REASON_NO_AP_FOUND);
        assert(s_connect_calls == calls + 1);
        assert_no_hint();
        assert(s_config.sta.scan_method == WIFI_FAST_SCAN);
        assert(strcmp((const char *) s_config.sta.password, s_credentials.password) == 0);
        unsigned configurations = s_config_calls;
        disconnected(WIFI_REASON_AUTH_FAIL);
        assert(s_config_calls == configurations);
        got_ip(s_second_bssid, 3);
        assert(wifi_station_wait_until_connected(&station, 0));
        wifi_station_stop_driver(&station);
        connect_new_station(&station);
        assert_hint(s_second_bssid, 3);
    } else if (strcmp(argv[1], "fallback-errors") == 0) {
        for (int failure = 0; failure < 3; ++failure) {
            learn_ap(&station);
            connect_new_station(&station);
            if (failure == 0) { s_get_config_error = ESP_FAIL; }
            if (failure == 1) { s_set_config_error = ESP_FAIL; }
            if (failure == 2) { s_connect_error = ESP_FAIL; }
            disconnected(WIFI_REASON_NO_AP_FOUND);
            assert(station.status.state == WIFI_STATION_STATE_FAILED);
            assert(!station.auto_reconnect);
            unsigned calls = s_connect_calls;
            disconnected(WIFI_REASON_NO_AP_FOUND);
            assert(s_connect_calls == calls);
            s_get_config_error = s_set_config_error = s_connect_error = ESP_OK;
            wifi_station_stop_driver(&station);
            connect_new_station(&station);
            assert_no_hint();
            wifi_station_stop_driver(&station);
        }
    } else if (strcmp(argv[1], "changed-network") == 0) {
        learn_ap(&station);
        strcpy(s_credentials.ssid, "different-network");
        connect_new_station(&station);
        assert_no_hint();
        got_ip(s_second_bssid, 6);
        wifi_station_stop_driver(&station);
        connect_new_station(&station);
        assert_hint(s_second_bssid, 6);
    } else if (strcmp(argv[1], "maximum-ssid") == 0) {
        memset(s_credentials.ssid, 's', 32);
        memset(s_credentials.password, 'p', 63);
        learn_ap(&station);
        connect_new_station(&station);
        assert_hint(s_first_bssid, 7);
    } else if (strcmp(argv[1], "stop") == 0) {
        learn_ap(&station);
        connect_new_station(&station);
        wifi_station_disconnect(&station);
        unsigned calls = s_connect_calls;
        disconnected(WIFI_REASON_ASSOC_LEAVE);
        got_ip(s_second_bssid, 2); // A late DHCP event must not resurrect a stopped connection.
        assert(s_connect_calls == calls);
        assert(!wifi_station_wait_until_connected(&station, 0));
        wifi_station_stop_driver(&station);
        disconnected(WIFI_REASON_ASSOC_LEAVE);
        assert(s_connect_calls == calls);
        connect_new_station(&station);
        assert_hint(s_first_bssid, 7); // Intentional shutdown preserves the useful hint.
    } else if (strcmp(argv[1], "fixed-setup-password") == 0) {
        char password[17] = "sensornode-setup";
        char ssid[33] = {0};
        assert(wifi_station_init(&station) == ESP_OK);
        assert(wifi_station_start_provisioning_ap(&station, password, sizeof(password), ssid, sizeof(ssid)) == ESP_OK);
        assert(strcmp((const char *) s_setup_config.ap.password, "sensornode-setup") == 0);
        assert(strcmp((const char *) s_setup_config.ap.ssid, ssid) == 0);
        assert(s_setup_config.ap.authmode == WIFI_AUTH_WPA2_PSK);
        assert(station.status.provisioning_ap_active);
        assert(s_random_calls == 0);
        wifi_station_stop_driver(&station);
        assert(wifi_station_start_provisioning_ap(&station, password, sizeof(password), ssid, sizeof(ssid)) == ESP_OK);
        assert(strcmp((const char *) s_setup_config.ap.password, "sensornode-setup") == 0);
        assert(s_random_calls == 0);
    } else if (strcmp(argv[1], "invalid-input") == 0) {
        assert(wifi_station_init(&station) == ESP_OK);
        assert(wifi_station_connect(NULL, &s_credentials) == ESP_ERR_INVALID_ARG);
        assert(wifi_station_connect(&station, NULL) == ESP_ERR_INVALID_ARG);
        s_credentials.valid = false;
        assert(wifi_station_connect(&station, &s_credentials) == ESP_ERR_INVALID_ARG);
        s_credentials.valid = true;
        memset(s_credentials.ssid, 's', sizeof(s_credentials.ssid));
        assert(wifi_station_connect(&station, &s_credentials) == ESP_ERR_INVALID_ARG);
        s_credentials.ssid[32] = '\0';
        memset(s_credentials.password, 'p', sizeof(s_credentials.password));
        assert(wifi_station_connect(&station, &s_credentials) == ESP_ERR_INVALID_ARG);
        assert(s_connect_calls == 0);
    } else if (strcmp(argv[1], "unsuccessful-ap") == 0) {
        connect_new_station(&station);
        disconnected(WIFI_REASON_AUTH_FAIL);
        wifi_station_stop_driver(&station);
        connect_new_station(&station);
        assert_no_hint();
        s_ap_available = false;
        got_ip(s_first_bssid, 7);
        wifi_station_stop_driver(&station);
        connect_new_station(&station);
        assert_no_hint();
        s_ap_available = true;
        got_ip(s_first_bssid, 0); // Invalid driver data must not become a channel hint.
        wifi_station_stop_driver(&station);
        connect_new_station(&station);
        assert_no_hint();
    } else {
        assert(!"Unknown scenario");
    }
    printf("PASS Wi-Fi station: %s\n", argv[1]);
    return 0;
}
