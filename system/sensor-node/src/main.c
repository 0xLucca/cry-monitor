#include <errno.h>
#include <inttypes.h>
#include <netdb.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

#include "esp_check.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "nvs_flash.h"

#include "modules/audio_capture/audio_capture.h"
#include "modules/pcm_ring_buffer/pcm_ring_buffer.h"
#include "modules/rgb_led/rgb_led.h"
#include "modules/wifi_provisioning/wifi_provisioning.h"

static const char *TAG = "sensor_node";

#define SAMPLE_RATE_HZ 16000
#define BITS_PER_SAMPLE 16
#define CHANNEL_COUNT 1
#define CAPTURE_DELAY_MS 10000
#define RECORD_DURATION_SECONDS 3
#define TOTAL_PCM_SAMPLES (SAMPLE_RATE_HZ * RECORD_DURATION_SECONDS)
#define DMA_FRAME_COUNT 256
#define PCM_RING_DURATION_SECONDS 5
#define RGB_LED_GPIO 48
#define RGB_LED_COUNT 1
#define RECORDING_LED_BRIGHTNESS 24
#ifndef SERVER_HOST
#define SERVER_HOST "127.0.0.1"
#endif
#define SERVER_PORT 3333
#define TRANSMIT_RETRY_COUNT 30
#define TRANSMIT_RETRY_DELAY_MS 1000

typedef struct __attribute__((packed)) {
    char magic[4];
    uint32_t sample_rate;
    uint16_t channels;
    uint16_t bits_per_sample;
    uint32_t sample_count;
} pcm_clip_header_t;

typedef struct {
    const int16_t *first_segment;
    size_t first_segment_samples;
    const int16_t *second_segment;
    size_t second_segment_samples;
    size_t total_samples;
} pcm_snapshot_view_t;

static wifi_provisioning_t wifi_provisioning;

static void print_status(const char *status)
{
    printf("STATUS:%s\n", status);
}

static void set_led(int on)
{
    uint8_t brightness = on ? RECORDING_LED_BRIGHTNESS : 0;

    rgb_led_set_pixel(0, brightness, brightness, brightness);
}

static void init_led(void)
{
    ESP_LOGI(TAG, "Using onboard RGB LED on GPIO %d as recording indicator", RGB_LED_GPIO);
    rgb_led_init(RGB_LED_GPIO, RGB_LED_COUNT);
    set_led(0);
}

static void init_audio_capture(audio_capture_t *capture)
{
    audio_capture_config_t config = {
        .sample_rate_hz = SAMPLE_RATE_HZ,
        .dma_frame_count = DMA_FRAME_COUNT,
    };

    ESP_ERROR_CHECK(audio_capture_init(capture, &config));
}

static bool build_latest_snapshot_view(
    const pcm_ring_buffer_t *ring_buffer,
    size_t sample_count,
    pcm_snapshot_view_t *view)
{
    size_t latest_count = 0;
    size_t read_index = 0;
    size_t first_count = 0;

    if (ring_buffer == NULL || view == NULL || sample_count == 0) {
        return false;
    }

    memset(view, 0, sizeof(*view));

    latest_count = sample_count < ring_buffer->size ? sample_count : ring_buffer->size;
    if (latest_count != sample_count) {
        return false;
    }

    read_index = (ring_buffer->write_index + ring_buffer->capacity - latest_count) % ring_buffer->capacity;
    first_count = ring_buffer->capacity - read_index;
    if (first_count > latest_count) {
        first_count = latest_count;
    }

    view->first_segment = &ring_buffer->storage[read_index];
    view->first_segment_samples = first_count;
    view->second_segment = ring_buffer->storage;
    view->second_segment_samples = latest_count - first_count;
    view->total_samples = latest_count;
    return true;
}

static bool fill_audio_ring_for_duration(
    audio_capture_t *capture,
    pcm_ring_buffer_t *ring_buffer,
    int16_t *chunk_buffer,
    size_t chunk_capacity_samples,
    TickType_t duration_ticks,
    uint64_t *total_samples_captured)
{
    TickType_t start_ticks = xTaskGetTickCount();
    TickType_t last_log_ticks = start_ticks;
    uint64_t total_captured = 0;

    while ((xTaskGetTickCount() - start_ticks) < duration_ticks ||
           pcm_ring_buffer_size(ring_buffer) < TOTAL_PCM_SAMPLES) {
        size_t samples_read = 0;

        ESP_ERROR_CHECK(audio_capture_read(
            capture,
            chunk_buffer,
            chunk_capacity_samples,
            &samples_read,
            portMAX_DELAY));

        if (samples_read == 0) {
            continue;
        }

        pcm_ring_buffer_write(ring_buffer, chunk_buffer, samples_read);
        total_captured += samples_read;

        if ((xTaskGetTickCount() - last_log_ticks) >= pdMS_TO_TICKS(1000)) {
            ESP_LOGI(
                TAG,
                "Warming audio ring: available=%u target=%u total_captured=%" PRIu64,
                (unsigned) pcm_ring_buffer_size(ring_buffer),
                (unsigned) TOTAL_PCM_SAMPLES,
                total_captured);
            last_log_ticks = xTaskGetTickCount();
        }
    }

    if (total_samples_captured != NULL) {
        *total_samples_captured = total_captured;
    }

    return pcm_ring_buffer_size(ring_buffer) >= TOTAL_PCM_SAMPLES;
}

static bool wait_for_wifi_connection(TickType_t timeout_ticks)
{
    return wifi_station_wait_until_connected(&wifi_provisioning.station, timeout_ticks);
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

static bool send_pcm_payload_segments(
    int sock,
    const int16_t *first_segment,
    size_t first_segment_samples,
    const int16_t *second_segment,
    size_t second_segment_samples)
{
    if (first_segment_samples > 0 &&
        !send_all(sock, first_segment, first_segment_samples * sizeof(int16_t))) {
        return false;
    }

    if (second_segment_samples > 0 &&
        !send_all(sock, second_segment, second_segment_samples * sizeof(int16_t))) {
        return false;
    }

    return true;
}

static bool transmit_pcm_clip(
    const pcm_snapshot_view_t *snapshot_view,
    uint32_t sample_count)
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

    if (snapshot_view == NULL || snapshot_view->total_samples != sample_count) {
        return false;
    }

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
            success = send_all(sock, &header, sizeof(header)) &&
                send_pcm_payload_segments(
                    sock,
                    snapshot_view->first_segment,
                    snapshot_view->first_segment_samples,
                    snapshot_view->second_segment,
                    snapshot_view->second_segment_samples);
            close(sock);
            break;
        }

        ESP_LOGW(TAG, "TCP connect failed: errno=%d", errno);
        close(sock);
    }

    freeaddrinfo(address_info);
    return success;
}

static void transmit_with_retries(
    const pcm_snapshot_view_t *snapshot_view,
    uint32_t sample_count)
{
    for (int attempt = 1; attempt <= TRANSMIT_RETRY_COUNT; ++attempt) {
        print_status("WAITING_FOR_WIFI");
        ESP_LOGI(TAG, "Waiting for Wi-Fi before upload, attempt %d/%d", attempt, TRANSMIT_RETRY_COUNT);

        if (!wait_for_wifi_connection(pdMS_TO_TICKS(TRANSMIT_RETRY_DELAY_MS))) {
            continue;
        }

        print_status("SENDING");
        ESP_LOGI(
            TAG,
            "Uploading PCM clip to %s:%d, attempt %d/%d",
            SERVER_HOST,
            SERVER_PORT,
            attempt,
            TRANSMIT_RETRY_COUNT);
        if (transmit_pcm_clip(snapshot_view, sample_count)) {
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
    audio_capture_t audio_capture = {0};
    pcm_ring_buffer_t pcm_ring_buffer = {0};
    pcm_snapshot_view_t snapshot_view = {0};
    int16_t *ring_storage = NULL;
    int16_t *chunk_buffer = NULL;
    esp_err_t nvs_result;
    bool wifi_ready = false;
    uint64_t total_samples_captured = 0;

    setvbuf(stdout, NULL, _IONBF, 0);
    print_status("STARTING");

    init_led();

    nvs_result = nvs_flash_init();
    if (nvs_result == ESP_ERR_NVS_NO_FREE_PAGES || nvs_result == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        nvs_result = nvs_flash_init();
    }
    ESP_ERROR_CHECK(nvs_result);

    ESP_LOGI(TAG, "Starting rolling-ring PCM Wi-Fi capture app");
    ESP_LOGI(TAG, "Snapshot will be taken %d ms after reset", CAPTURE_DELAY_MS);
    ESP_LOGI(TAG, "Audio format: %d Hz, %d-bit, mono", SAMPLE_RATE_HZ, BITS_PER_SAMPLE);
    ESP_LOGI(TAG, "Upload target: %s:%d", SERVER_HOST, SERVER_PORT);
    ESP_LOGI(TAG, "Rolling ring length: %d seconds", PCM_RING_DURATION_SECONDS);
    ESP_LOGI(TAG, "Provisioned Wi-Fi credentials are stored in NVS");

    ESP_ERROR_CHECK(wifi_provisioning_init(&wifi_provisioning));
    ESP_ERROR_CHECK(wifi_provisioning_bootstrap(&wifi_provisioning, pdMS_TO_TICKS(30000), &wifi_ready));
    if (!wifi_ready) {
        print_status("PROVISIONING");
        ESP_LOGI(TAG, "Waiting in provisioning mode until Wi-Fi credentials are submitted");
        while (1) {
            vTaskDelay(pdMS_TO_TICKS(1000));
        }
    }

    print_status("WIFI_CONNECTED");
    ring_storage = heap_caps_malloc(
        SAMPLE_RATE_HZ * PCM_RING_DURATION_SECONDS * sizeof(int16_t),
        MALLOC_CAP_8BIT);
    chunk_buffer = heap_caps_malloc(DMA_FRAME_COUNT * sizeof(int16_t), MALLOC_CAP_8BIT);
    ESP_ERROR_CHECK(ring_storage != NULL ? ESP_OK : ESP_ERR_NO_MEM);
    ESP_ERROR_CHECK(chunk_buffer != NULL ? ESP_OK : ESP_ERR_NO_MEM);
    ESP_ERROR_CHECK(pcm_ring_buffer_init(
        &pcm_ring_buffer,
        ring_storage,
        SAMPLE_RATE_HZ * PCM_RING_DURATION_SECONDS));
    init_audio_capture(&audio_capture);

    print_status("WARMING_AUDIO_RING");
    ESP_ERROR_CHECK(
        fill_audio_ring_for_duration(
            &audio_capture,
            &pcm_ring_buffer,
            chunk_buffer,
            DMA_FRAME_COUNT,
            pdMS_TO_TICKS(CAPTURE_DELAY_MS),
            &total_samples_captured) ? ESP_OK : ESP_ERR_TIMEOUT);

    print_status("SNAPSHOTTING_RING");
    ESP_LOGI(TAG, "Preparing the latest %u PCM samples from the rolling ring", (unsigned) TOTAL_PCM_SAMPLES);
    set_led(1);
    ESP_ERROR_CHECK(build_latest_snapshot_view(&pcm_ring_buffer, TOTAL_PCM_SAMPLES, &snapshot_view) ? ESP_OK : ESP_ERR_INVALID_SIZE);
    set_led(0);
    ESP_ERROR_CHECK(snapshot_view.total_samples == TOTAL_PCM_SAMPLES ? ESP_OK : ESP_ERR_INVALID_SIZE);
    print_status("SNAPSHOT_READY");
    ESP_LOGI(
        TAG,
        "Snapshot ready, ring holds %u samples and has captured %" PRIu64 " total samples",
        (unsigned) pcm_ring_buffer_size(&pcm_ring_buffer),
        total_samples_captured);

    transmit_with_retries(&snapshot_view, TOTAL_PCM_SAMPLES);

    audio_capture_deinit(&audio_capture);
    free(chunk_buffer);
    free(ring_storage);
    print_status("IDLE");
    ESP_LOGI(TAG, "App finished, entering idle state");

    while (1) {
        vTaskDelay(pdMS_TO_TICKS(1000));
    }
}
