#include <errno.h>
#include <inttypes.h>
#include <netdb.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>

#include "driver/gpio.h"
#include "driver/i2s_std.h"
#include "esp_check.h"
#include "esp_event.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_netif.h"
#include "esp_wifi.h"
#include "freertos/FreeRTOS.h"
#include "freertos/event_groups.h"
#include "freertos/task.h"
#include "led_strip.h"
#include "nvs_flash.h"

#include "board_config.h"

static const char *TAG = "audio_wifi_capture";

#define SAMPLE_RATE_HZ 16000
#define BITS_PER_SAMPLE 16
#define CHANNEL_COUNT 1
#define CAPTURE_DELAY_MS 10000
#define RECORD_DURATION_SECONDS 3
#define TOTAL_PCM_SAMPLES (SAMPLE_RATE_HZ * RECORD_DURATION_SECONDS)
#define DMA_FRAME_COUNT 256
#define RGB_LED_GPIO 48
#define RGB_LED_COUNT 1
#define RECORDING_LED_BRIGHTNESS 24
#ifndef WIFI_SSID
#define WIFI_SSID ""
#endif
#ifndef WIFI_PASSWORD
#define WIFI_PASSWORD ""
#endif
#ifndef SERVER_HOST
#define SERVER_HOST "127.0.0.1"
#endif
#define SERVER_PORT 3333
#define TRANSMIT_RETRY_COUNT 30
#define TRANSMIT_RETRY_DELAY_MS 1000

#define WIFI_CONNECTED_BIT BIT0

typedef struct __attribute__((packed)) {
    char magic[4];
    uint32_t sample_rate;
    uint16_t channels;
    uint16_t bits_per_sample;
    uint32_t sample_count;
} pcm_clip_header_t;

static EventGroupHandle_t wifi_event_group;
static i2s_chan_handle_t rx_handle;
static led_strip_handle_t rgb_led;

static void print_status(const char *status)
{
    printf("STATUS:%s\n", status);
}

static void set_led(int on)
{
    uint8_t brightness = on ? RECORDING_LED_BRIGHTNESS : 0;

    ESP_ERROR_CHECK(led_strip_set_pixel(rgb_led, 0, brightness, brightness, brightness));
    ESP_ERROR_CHECK(led_strip_refresh(rgb_led));
}

static void init_led(void)
{
    led_strip_config_t strip_config = {
        .strip_gpio_num = RGB_LED_GPIO,
        .max_leds = RGB_LED_COUNT,
    };
    led_strip_rmt_config_t rmt_config = {
        .resolution_hz = 10 * 1000 * 1000,
        .flags.with_dma = false,
    };

    ESP_LOGI(TAG, "Using onboard RGB LED on GPIO %d as recording indicator", RGB_LED_GPIO);
    ESP_ERROR_CHECK(led_strip_new_rmt_device(&strip_config, &rmt_config, &rgb_led));
    set_led(0);
}

static void wifi_event_handler(
    void *arg,
    esp_event_base_t event_base,
    int32_t event_id,
    void *event_data)
{
    (void) arg;
    (void) event_data;

    if (event_base == WIFI_EVENT && event_id == WIFI_EVENT_STA_START) {
        print_status("WIFI_CONNECTING");
        ESP_LOGI(TAG, "Wi-Fi started, attempting connection");
        esp_wifi_connect();
        return;
    }

    if (event_base == WIFI_EVENT && event_id == WIFI_EVENT_STA_DISCONNECTED) {
        xEventGroupClearBits(wifi_event_group, WIFI_CONNECTED_BIT);
        print_status("WIFI_DISCONNECTED");
        ESP_LOGW(TAG, "Wi-Fi disconnected, reconnecting");
        esp_wifi_connect();
        return;
    }

    if (event_base == IP_EVENT && event_id == IP_EVENT_STA_GOT_IP) {
        ip_event_got_ip_t *event = (ip_event_got_ip_t *) event_data;
        print_status("WIFI_CONNECTED");
        ESP_LOGI(TAG, "Wi-Fi connected, IP=" IPSTR, IP2STR(&event->ip_info.ip));
        xEventGroupSetBits(wifi_event_group, WIFI_CONNECTED_BIT);
    }
}

static void init_wifi(void)
{
    wifi_init_config_t wifi_init_cfg = WIFI_INIT_CONFIG_DEFAULT();
    wifi_config_t wifi_cfg = {
        .sta = {
            .scan_method = WIFI_ALL_CHANNEL_SCAN,
            .failure_retry_cnt = 5,
        },
    };

    memcpy(wifi_cfg.sta.ssid, WIFI_SSID, sizeof(WIFI_SSID));
    memcpy(wifi_cfg.sta.password, WIFI_PASSWORD, sizeof(WIFI_PASSWORD));

    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    esp_netif_create_default_wifi_sta();

    wifi_event_group = xEventGroupCreate();
    ESP_ERROR_CHECK(wifi_event_group ? ESP_OK : ESP_ERR_NO_MEM);

    ESP_ERROR_CHECK(esp_wifi_init(&wifi_init_cfg));
    ESP_ERROR_CHECK(esp_event_handler_instance_register(
        WIFI_EVENT, ESP_EVENT_ANY_ID, &wifi_event_handler, NULL, NULL));
    ESP_ERROR_CHECK(esp_event_handler_instance_register(
        IP_EVENT, IP_EVENT_STA_GOT_IP, &wifi_event_handler, NULL, NULL));
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_STA, &wifi_cfg));
    ESP_ERROR_CHECK(esp_wifi_start());
}

static void init_microphone(void)
{
    i2s_chan_config_t chan_cfg = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_0, I2S_ROLE_MASTER);
    i2s_std_config_t std_cfg = {
        .clk_cfg = I2S_STD_CLK_DEFAULT_CONFIG(SAMPLE_RATE_HZ),
        .slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_STEREO),
        .gpio_cfg = {
            .mclk = I2S_GPIO_UNUSED,
            .bclk = sensor_node_i2s_bclk_gpio(),
            .ws = sensor_node_i2s_ws_gpio(),
            .dout = I2S_GPIO_UNUSED,
            .din = sensor_node_i2s_data_in_gpio(),
            .invert_flags = {
                .mclk_inv = false,
                .bclk_inv = false,
                .ws_inv = false,
            },
        },
    };

    std_cfg.clk_cfg.mclk_multiple = I2S_MCLK_MULTIPLE_384;

    ESP_ERROR_CHECK(i2s_new_channel(&chan_cfg, NULL, &rx_handle));
    ESP_ERROR_CHECK(i2s_channel_init_std_mode(rx_handle, &std_cfg));
    ESP_ERROR_CHECK(i2s_channel_enable(rx_handle));
}

static int16_t sample_24_to_pcm16(int32_t sample_24)
{
    int32_t sample_16 = sample_24 >> 8;

    if (sample_16 > INT16_MAX) {
        return INT16_MAX;
    }
    if (sample_16 < INT16_MIN) {
        return INT16_MIN;
    }

    return (int16_t) sample_16;
}

static void capture_pcm_clip(int16_t *pcm_buffer, size_t sample_count)
{
    int32_t raw_frames[DMA_FRAME_COUNT * 2];
    size_t captured = 0;

    while (captured < sample_count) {
        size_t bytes_read = 0;
        size_t frame_count = 0;

        ESP_ERROR_CHECK(i2s_channel_read(rx_handle, raw_frames, sizeof(raw_frames), &bytes_read, portMAX_DELAY));
        frame_count = bytes_read / (sizeof(int32_t) * 2);

        for (size_t i = 0; i < frame_count && captured < sample_count; ++i) {
            int32_t left_sample_24 = raw_frames[i * 2] >> 8;
            pcm_buffer[captured++] = sample_24_to_pcm16(left_sample_24);
        }
    }
}

static bool wait_for_wifi_connection(TickType_t timeout_ticks)
{
    EventBits_t bits = xEventGroupWaitBits(
        wifi_event_group,
        WIFI_CONNECTED_BIT,
        pdFALSE,
        pdFALSE,
        timeout_ticks);

    return (bits & WIFI_CONNECTED_BIT) != 0;
}

static bool send_all(int sock, const void *data, size_t length)
{
    const uint8_t *cursor = (const uint8_t *) data;
    size_t total_sent = 0;

    while (total_sent < length) {
        ssize_t sent = send(sock, cursor + total_sent, length - total_sent, 0);
        if (sent < 0) {
            ESP_LOGE(TAG, "Socket send failed: errno=%d", errno);
            return false;
        }

        total_sent += (size_t) sent;
    }

    return true;
}

static bool transmit_pcm_clip(const int16_t *pcm_buffer, uint32_t sample_count)
{
    pcm_clip_header_t header = {
        .magic = {'P', 'C', 'M', '1'},
        .sample_rate = SAMPLE_RATE_HZ,
        .channels = CHANNEL_COUNT,
        .bits_per_sample = BITS_PER_SAMPLE,
        .sample_count = sample_count,
    };
    struct addrinfo hints = {
        .ai_family = AF_UNSPEC,
        .ai_socktype = SOCK_STREAM,
    };
    struct addrinfo *address_info = NULL;
    char port_string[8];
    bool success = false;

    snprintf(port_string, sizeof(port_string), "%d", SERVER_PORT);

    if (getaddrinfo(SERVER_HOST, port_string, &hints, &address_info) != 0 || address_info == NULL) {
        ESP_LOGE(TAG, "Failed to resolve server address %s:%d", SERVER_HOST, SERVER_PORT);
        return false;
    }

    for (struct addrinfo *address = address_info; address != NULL; address = address->ai_next) {
        int sock = socket(address->ai_family, address->ai_socktype, address->ai_protocol);
        if (sock < 0) {
            continue;
        }

        if (connect(sock, address->ai_addr, address->ai_addrlen) == 0) {
            size_t payload_size = sample_count * sizeof(int16_t);

            success = send_all(sock, &header, sizeof(header)) &&
                send_all(sock, pcm_buffer, payload_size);
            close(sock);
            break;
        }

        ESP_LOGW(TAG, "TCP connect failed: errno=%d", errno);
        close(sock);
    }

    freeaddrinfo(address_info);
    return success;
}

static void transmit_with_retries(const int16_t *pcm_buffer, uint32_t sample_count)
{
    for (int attempt = 1; attempt <= TRANSMIT_RETRY_COUNT; ++attempt) {
        print_status("WAITING_FOR_WIFI");
        ESP_LOGI(TAG, "Waiting for Wi-Fi before upload, attempt %d/%d", attempt, TRANSMIT_RETRY_COUNT);

        if (!wait_for_wifi_connection(pdMS_TO_TICKS(TRANSMIT_RETRY_DELAY_MS))) {
            continue;
        }

        print_status("SENDING");
        ESP_LOGI(TAG, "Uploading PCM clip to %s:%d, attempt %d/%d", SERVER_HOST, SERVER_PORT, attempt, TRANSMIT_RETRY_COUNT);
        if (transmit_pcm_clip(pcm_buffer, sample_count)) {
            print_status("SEND_OK");
            ESP_LOGI(TAG, "PCM clip upload complete");
            return;
        }

        print_status("SEND_RETRY");
        vTaskDelay(pdMS_TO_TICKS(TRANSMIT_RETRY_DELAY_MS));
    }

    print_status("SEND_FAILED");
    ESP_LOGE(TAG, "Failed to upload PCM clip after %d attempts", TRANSMIT_RETRY_COUNT);
}

void app_main(void)
{
    int16_t *pcm_buffer = NULL;
    esp_err_t nvs_result;

    setvbuf(stdout, NULL, _IONBF, 0);
    print_status("STARTING");

    init_led();

    nvs_result = nvs_flash_init();
    if (nvs_result == ESP_ERR_NVS_NO_FREE_PAGES || nvs_result == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        nvs_result = nvs_flash_init();
    }
    ESP_ERROR_CHECK(nvs_result);

    ESP_LOGI(TAG, "Starting one-shot PCM Wi-Fi capture prototype");
    ESP_LOGI(TAG, "Recording starts %d ms after reset for %d seconds", CAPTURE_DELAY_MS, RECORD_DURATION_SECONDS);
    ESP_LOGI(TAG, "Audio format: %d Hz, %d-bit, mono", SAMPLE_RATE_HZ, BITS_PER_SAMPLE);
    ESP_LOGI(TAG, "Upload target: %s:%d", SERVER_HOST, SERVER_PORT);

    init_microphone();
    init_wifi();

    pcm_buffer = heap_caps_malloc(TOTAL_PCM_SAMPLES * sizeof(int16_t), MALLOC_CAP_8BIT);
    ESP_ERROR_CHECK(pcm_buffer ? ESP_OK : ESP_ERR_NO_MEM);

    print_status("WAITING_TO_RECORD");
    vTaskDelay(pdMS_TO_TICKS(CAPTURE_DELAY_MS));

    print_status("RECORDING");
    ESP_LOGI(TAG, "Starting PCM capture");
    set_led(1);
    capture_pcm_clip(pcm_buffer, TOTAL_PCM_SAMPLES);
    set_led(0);
    print_status("RECORDING_DONE");
    ESP_LOGI(TAG, "PCM capture complete, %u samples buffered", (unsigned) TOTAL_PCM_SAMPLES);

    transmit_with_retries(pcm_buffer, TOTAL_PCM_SAMPLES);

    free(pcm_buffer);
    print_status("IDLE");
    ESP_LOGI(TAG, "Prototype finished, entering idle state");

    while (1) {
        vTaskDelay(pdMS_TO_TICKS(1000));
    }
}
