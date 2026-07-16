#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <netdb.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

#include "esp_check.h"
#include "esp_event.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_netif.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include "freertos/FreeRTOS.h"
#include "freertos/event_groups.h"
#include "freertos/task.h"
#include "nvs_flash.h"

#include "feature_quantizer.h"
#include "model_runner.h"
#include "modules/audio_capture/audio_capture.h"

namespace {

constexpr const char *TAG = "audio_ml_live_wifi";

constexpr uint32_t kSampleRateHz = FEATURE_QUANTIZER_SAMPLE_RATE_HZ;
constexpr uint16_t kBitsPerSample = 16;
constexpr uint16_t kChannelCount = 1;
constexpr size_t kInferenceWindowSamples = FEATURE_QUANTIZER_INPUT_SAMPLES;
constexpr size_t kInferenceHopSamples = 4000;
constexpr size_t kPostTriggerSamples = 16000;
constexpr size_t kClipSampleCount = kInferenceWindowSamples + kPostTriggerSamples;
constexpr size_t kCaptureReadBufferSamples = 512;
constexpr size_t kDmaFrameCount = 256;
constexpr size_t kCaptureTaskStackBytes = 4096;
constexpr size_t kInferenceTaskStackBytes = 12288;

constexpr TickType_t kAudioReadTimeoutTicks = pdMS_TO_TICKS(1000);
constexpr int kTriggerConnectAttempts = 5;
constexpr int kTriggerConnectRetryDelayMs = 250;
constexpr int kRefractoryPeriodMs = 4000;
constexpr float kTriggerThreshold = MODEL_RUNNER_RECOMMENDED_THRESHOLD;
constexpr float kMinimumWindowRms = 0.0002f;
constexpr int kTriggerConsecutiveWindows = 2;
constexpr const char *kModelVersion = "fixed_v3_hard_negative_finetune";

constexpr const char *kWifiSsid = "";
constexpr const char *kWifiPassword = "";
constexpr const char *kServerHost = "192.0.2.1";
constexpr int kServerPort = 3333;

constexpr EventBits_t kWifiConnectedBit = BIT0;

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
} trigger_clip_header_t;

static EventGroupHandle_t s_wifi_event_group = NULL;
static TaskHandle_t s_inference_task_handle = NULL;
static audio_capture_t s_capture = {};
static int16_t s_inference_window[kInferenceWindowSamples];
static int16_t *s_processing_window = nullptr;
static int16_t *s_snapshot_windows[2] = {nullptr, nullptr};
static int16_t *s_trigger_clip = nullptr;
static int16_t s_capture_read_buffer[kCaptureReadBufferSamples];
static int8_t s_quantized_input[MODEL_RUNNER_INPUT_ROWS][MODEL_RUNNER_INPUT_COLS];
static size_t s_window_filled = 0;
static size_t s_samples_since_inference = 0;
static uint32_t s_trigger_sequence = 0;
static int64_t s_last_trigger_time_us = 0;
static int s_positive_streak = 0;
static volatile int s_active_snapshot_index = -1;

static void *allocate_buffer(size_t size_bytes, uint32_t caps, const char *name)
{
    void *buffer = heap_caps_malloc(size_bytes, caps);
    ESP_LOGI(
        TAG,
        "allocate_buffer name=%s size=%u caps=0x%08x ptr=%p internal_free=%u spiram_free=%u",
        name,
        (unsigned) size_bytes,
        (unsigned) caps,
        buffer,
        (unsigned) heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT),
        (unsigned) heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
    return buffer;
}

static esp_err_t allocate_runtime_buffers(void)
{
    s_processing_window = (int16_t *) allocate_buffer(
        kInferenceWindowSamples * sizeof(int16_t),
        MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT,
        "processing_window");
    s_snapshot_windows[0] = (int16_t *) allocate_buffer(
        kInferenceWindowSamples * sizeof(int16_t),
        MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT,
        "snapshot_window_0");
    s_snapshot_windows[1] = (int16_t *) allocate_buffer(
        kInferenceWindowSamples * sizeof(int16_t),
        MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT,
        "snapshot_window_1");
    s_trigger_clip = (int16_t *) allocate_buffer(
        kClipSampleCount * sizeof(int16_t),
        MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT,
        "trigger_clip");

    if (s_processing_window == nullptr || s_snapshot_windows[0] == nullptr ||
        s_snapshot_windows[1] == nullptr || s_trigger_clip == nullptr) {
        return ESP_ERR_NO_MEM;
    }

    return ESP_OK;
}

static void print_status(const char *status)
{
    printf("STATUS:%s\n", status);
}

static void wifi_event_handler(
    void *arg,
    esp_event_base_t event_base,
    int32_t event_id,
    void *event_data)
{
    (void) arg;

    if (event_base == WIFI_EVENT && event_id == WIFI_EVENT_STA_START) {
        print_status("WIFI_CONNECTING");
        ESP_LOGI(TAG, "Wi-Fi started, attempting connection");
        esp_wifi_connect();
        return;
    }

    if (event_base == WIFI_EVENT && event_id == WIFI_EVENT_STA_DISCONNECTED) {
        xEventGroupClearBits(s_wifi_event_group, kWifiConnectedBit);
        print_status("WIFI_DISCONNECTED");
        ESP_LOGW(TAG, "Wi-Fi disconnected, reconnecting");
        esp_wifi_connect();
        return;
    }

    if (event_base == IP_EVENT && event_id == IP_EVENT_STA_GOT_IP) {
        ip_event_got_ip_t *event = (ip_event_got_ip_t *) event_data;
        print_status("WIFI_CONNECTED");
        ESP_LOGI(TAG, "Wi-Fi connected, IP=" IPSTR, IP2STR(&event->ip_info.ip));
        xEventGroupSetBits(s_wifi_event_group, kWifiConnectedBit);
    }
}

static void init_wifi(void)
{
    wifi_init_config_t wifi_init_cfg = WIFI_INIT_CONFIG_DEFAULT();
    wifi_config_t wifi_cfg = {};

    wifi_cfg.sta.scan_method = WIFI_ALL_CHANNEL_SCAN;
    wifi_cfg.sta.failure_retry_cnt = 5;

    memcpy(wifi_cfg.sta.ssid, kWifiSsid, strlen(kWifiSsid) + 1);
    memcpy(wifi_cfg.sta.password, kWifiPassword, strlen(kWifiPassword) + 1);

    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    esp_netif_create_default_wifi_sta();

    s_wifi_event_group = xEventGroupCreate();
    ESP_ERROR_CHECK(s_wifi_event_group != NULL ? ESP_OK : ESP_ERR_NO_MEM);

    ESP_ERROR_CHECK(esp_wifi_init(&wifi_init_cfg));
    ESP_ERROR_CHECK(esp_event_handler_instance_register(
        WIFI_EVENT, ESP_EVENT_ANY_ID, &wifi_event_handler, NULL, NULL));
    ESP_ERROR_CHECK(esp_event_handler_instance_register(
        IP_EVENT, IP_EVENT_STA_GOT_IP, &wifi_event_handler, NULL, NULL));
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_STA, &wifi_cfg));
    ESP_ERROR_CHECK(esp_wifi_start());
}

static bool wait_for_wifi_connection(TickType_t timeout_ticks)
{
    EventBits_t bits = xEventGroupWaitBits(
        s_wifi_event_group,
        kWifiConnectedBit,
        pdFALSE,
        pdFALSE,
        timeout_ticks);

    return (bits & kWifiConnectedBit) != 0;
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

static void slide_window_append(const int16_t *samples, size_t sample_count)
{
    if (sample_count == 0) {
        return;
    }

    if (sample_count >= kInferenceWindowSamples) {
        memcpy(
            s_inference_window,
            samples + (sample_count - kInferenceWindowSamples),
            kInferenceWindowSamples * sizeof(int16_t));
        s_window_filled = kInferenceWindowSamples;
        return;
    }

    if (s_window_filled < kInferenceWindowSamples) {
        size_t space_remaining = kInferenceWindowSamples - s_window_filled;
        size_t copied = sample_count < space_remaining ? sample_count : space_remaining;

        memcpy(&s_inference_window[s_window_filled], samples, copied * sizeof(int16_t));
        s_window_filled += copied;
        if (copied == sample_count) {
            return;
        }

        samples += copied;
        sample_count -= copied;
    }

    memmove(
        s_inference_window,
        &s_inference_window[sample_count],
        (kInferenceWindowSamples - sample_count) * sizeof(int16_t));
    memcpy(
        &s_inference_window[kInferenceWindowSamples - sample_count],
        samples,
        sample_count * sizeof(int16_t));
    s_window_filled = kInferenceWindowSamples;
}

static void capture_task(void *arg)
{
    (void) arg;

    while (true) {
        size_t samples_read = 0;
        bool should_notify_inference = false;

        ESP_ERROR_CHECK(
            audio_capture_read(
                &s_capture,
                s_capture_read_buffer,
                kCaptureReadBufferSamples,
                &samples_read,
                kAudioReadTimeoutTicks));

        if (samples_read == 0) {
            continue;
        }

        slide_window_append(s_capture_read_buffer, samples_read);
        s_samples_since_inference += samples_read;
        should_notify_inference =
            s_window_filled >= kInferenceWindowSamples &&
            s_samples_since_inference >= kInferenceHopSamples;
        if (should_notify_inference) {
            int next_snapshot_index = s_active_snapshot_index == 0 ? 1 : 0;
            memcpy(
                s_snapshot_windows[next_snapshot_index],
                s_inference_window,
                kInferenceWindowSamples * sizeof(int16_t));
            __sync_synchronize();
            s_active_snapshot_index = next_snapshot_index;
            s_samples_since_inference %= kInferenceHopSamples;
        }

        if (should_notify_inference && s_inference_task_handle != NULL) {
            xTaskNotifyGive(s_inference_task_handle);
        }

    }
}

static int connect_to_receiver(void)
{
    struct addrinfo hints = {};
    struct addrinfo *address_info = NULL;
    char port_string[8];
    int sock = -1;

    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    snprintf(port_string, sizeof(port_string), "%d", kServerPort);

    if (getaddrinfo(kServerHost, port_string, &hints, &address_info) != 0 || address_info == NULL) {
        ESP_LOGE(TAG, "Failed to resolve receiver %s:%s", kServerHost, port_string);
        return -1;
    }

    for (struct addrinfo *candidate = address_info; candidate != NULL; candidate = candidate->ai_next) {
        sock = socket(candidate->ai_family, candidate->ai_socktype, candidate->ai_protocol);
        if (sock < 0) {
            continue;
        }

        if (connect(sock, candidate->ai_addr, candidate->ai_addrlen) == 0) {
            freeaddrinfo(address_info);
            return sock;
        }

        ESP_LOGW(TAG, "Receiver connect failed: errno=%d", errno);
        close(sock);
        sock = -1;
    }

    freeaddrinfo(address_info);
    return -1;
}

static bool transmit_triggered_clip(uint32_t sequence, const model_runner_result_t *result)
{
    trigger_clip_header_t header = {
        .magic = {'P', 'C', 'M', '2'},
        .sample_rate = kSampleRateHz,
        .channels = kChannelCount,
        .bits_per_sample = kBitsPerSample,
        .sample_count = kClipSampleCount,
        .pre_trigger_samples = kInferenceWindowSamples,
        .trigger_score = result->output_score,
        .trigger_threshold = kTriggerThreshold,
        .inference_duration_us = (uint32_t) result->duration_us,
        .sequence = sequence,
    };

    for (int attempt = 1; attempt <= kTriggerConnectAttempts; ++attempt) {
        int sock = -1;

        if (!wait_for_wifi_connection(pdMS_TO_TICKS(1000))) {
            ESP_LOGW(TAG, "Trigger %lu waiting for Wi-Fi before upload attempt %d", (unsigned long) sequence, attempt);
            vTaskDelay(pdMS_TO_TICKS(kTriggerConnectRetryDelayMs));
            continue;
        }

        sock = connect_to_receiver();
        if (sock < 0) {
            vTaskDelay(pdMS_TO_TICKS(kTriggerConnectRetryDelayMs));
            continue;
        }

        ESP_LOGI(
            TAG,
            "Uploading trigger clip %lu score=%.6f threshold=%.3f",
            (unsigned long) sequence,
            result->output_score,
            kTriggerThreshold);

        if (!send_all(sock, &header, sizeof(header)) ||
            !send_all(sock, s_trigger_clip, kClipSampleCount * sizeof(int16_t))) {
            ESP_LOGE(TAG, "Trigger clip upload failed for sequence %lu", (unsigned long) sequence);
            close(sock);
            vTaskDelay(pdMS_TO_TICKS(kTriggerConnectRetryDelayMs));
            continue;
        }

        close(sock);
        return true;
    }

    return false;
}

static float compute_pcm_rms(const int16_t *samples, size_t sample_count)
{
    if (samples == nullptr || sample_count == 0) {
        return 0.0f;
    }

    double squared_sum = 0.0;
    for (size_t index = 0; index < sample_count; ++index) {
        double sample = (double) samples[index] / 32768.0;
        squared_sum += sample * sample;
    }
    return (float) sqrt(squared_sum / (double) sample_count);
}

static esp_err_t run_inference_window(model_runner_result_t *result, feature_quantizer_stats_t *stats)
{
    model_runner_quantization_t input_quant = model_runner_input_quantization();

    ESP_RETURN_ON_ERROR(
        feature_quantizer_run(
            s_processing_window,
            kInferenceWindowSamples,
            input_quant.scale,
            input_quant.zero_point,
            s_quantized_input,
            stats),
        TAG,
        "Frontend execution failed");

    return model_runner_run(&s_quantized_input[0][0], MODEL_RUNNER_INPUT_ELEMENT_COUNT, result);
}

static bool snapshot_latest_window(void)
{
    int snapshot_index = s_active_snapshot_index;
    if (snapshot_index < 0) {
        return false;
    }
    __sync_synchronize();
    memcpy(
        s_processing_window,
        s_snapshot_windows[snapshot_index],
        kInferenceWindowSamples * sizeof(int16_t));
    return true;
}

static bool arm_post_trigger_capture(void)
{
    // The inference snapshot is immutable until this task returns to the main
    // loop, so it is safe to preserve it without blocking the capture task.
    memcpy(s_trigger_clip, s_processing_window, kInferenceWindowSamples * sizeof(int16_t));
    return true;
}

static bool wait_for_post_trigger_capture(void)
{
    // Capture continues independently. After one second, the live inference
    // ring contains the one-second interval following the trigger.
    vTaskDelay(pdMS_TO_TICKS((kPostTriggerSamples * 1000U) / kSampleRateHz));

    int snapshot_index = s_active_snapshot_index;
    if (snapshot_index < 0) {
        return false;
    }
    __sync_synchronize();
    memcpy(
        &s_trigger_clip[kInferenceWindowSamples],
        s_snapshot_windows[snapshot_index],
        kPostTriggerSamples * sizeof(int16_t));
    return true;
}

static void inference_task(void *arg)
{
    (void) arg;
    feature_quantizer_stats_t stats = {};
    model_runner_result_t result = {};

    ESP_LOGI(
        TAG,
        "Live trigger ready: model=%s model_bytes=%u tensor_arena=%u threshold=%.3f "
        "consecutive_windows=%d min_window_rms=%.6f refractory_ms=%d host=%s:%d",
        kModelVersion,
        (unsigned) model_runner_model_size(),
        (unsigned) model_runner_tensor_arena_size(),
        kTriggerThreshold,
        kTriggerConsecutiveWindows,
        kMinimumWindowRms,
        kRefractoryPeriodMs,
        kServerHost,
        kServerPort);
    print_status("LISTENING");

    while (true) {
        ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
        if (!snapshot_latest_window()) {
            vTaskDelay(1);
            continue;
        }

        float window_rms = compute_pcm_rms(s_processing_window, kInferenceWindowSamples);
        if (window_rms < kMinimumWindowRms) {
            s_positive_streak = 0;
            ESP_LOGI(
                TAG,
                "Inference gated min_window_rms=%.6f input_rms=%.6f streak=0",
                kMinimumWindowRms,
                window_rms);
            vTaskDelay(1);
            continue;
        }

        ESP_ERROR_CHECK(run_inference_window(&result, &stats));
        bool score_above_threshold = result.output_score >= kTriggerThreshold;
        if (score_above_threshold) {
            if (s_positive_streak < kTriggerConsecutiveWindows) {
                s_positive_streak += 1;
            }
        } else {
            s_positive_streak = 0;
        }
        ESP_LOGI(
            TAG,
            "Inference score=%.6f threshold=%.3f above=%d streak=%d model_ms=%.3f frontend_ms=%.3f "
            "pcm_mean=%.6f frontend_mean=%.6f frontend_std=%.6f input_rms=%.6f",
            result.output_score,
            kTriggerThreshold,
            score_above_threshold ? 1 : 0,
            s_positive_streak,
            (float) result.duration_us / 1000.0f,
            (float) stats.duration_us / 1000.0f,
            stats.pcm_mean,
            stats.mean,
            stats.std,
            window_rms);

        if (!score_above_threshold) {
            vTaskDelay(1);
            continue;
        }

        if (s_positive_streak < kTriggerConsecutiveWindows) {
            vTaskDelay(1);
            continue;
        }

        if ((esp_timer_get_time() - s_last_trigger_time_us) < (int64_t) kRefractoryPeriodMs * 1000LL) {
            ESP_LOGW(TAG, "Trigger suppressed by refractory window");
            vTaskDelay(1);
            continue;
        }

        s_trigger_sequence += 1;
        s_last_trigger_time_us = esp_timer_get_time();
        s_positive_streak = 0;
        print_status("TRIGGERED");
        ESP_LOGI(TAG, "Arming post-trigger capture for sequence %lu", (unsigned long) s_trigger_sequence);
        if (!arm_post_trigger_capture()) {
            ESP_LOGW(TAG, "Post-trigger capture already active, suppressing trigger");
            print_status("CLIP_SEND_FAILED");
            vTaskDelay(1);
            continue;
        }
        ESP_LOGI(TAG, "Post-trigger capture armed for sequence %lu", (unsigned long) s_trigger_sequence);
        if (!wait_for_post_trigger_capture()) {
            ESP_LOGE(TAG, "Timed out waiting for post-trigger capture");
            print_status("CLIP_SEND_FAILED");
            vTaskDelay(1);
            continue;
        }
        if (transmit_triggered_clip(s_trigger_sequence, &result)) {
            ESP_LOGI(TAG, "Trigger clip %lu sent successfully", (unsigned long) s_trigger_sequence);
            print_status("CLIP_SENT");
        } else {
            ESP_LOGE(TAG, "Trigger clip %lu failed to upload", (unsigned long) s_trigger_sequence);
            print_status("CLIP_SEND_FAILED");
        }
        vTaskDelay(1);
    }
}

}  // namespace

extern "C" void app_main(void)
{
    audio_capture_config_t capture_config = {
        .sample_rate_hz = kSampleRateHz,
        .dma_frame_count = kDmaFrameCount,
    };

    ESP_ERROR_CHECK(allocate_runtime_buffers());
    ESP_ERROR_CHECK(nvs_flash_init());
    init_wifi();
    ESP_ERROR_CHECK(audio_capture_init(&s_capture, &capture_config));
    ESP_ERROR_CHECK(model_runner_init());
    ESP_ERROR_CHECK(
        xTaskCreatePinnedToCore(
            capture_task,
            "audio_capture",
            kCaptureTaskStackBytes,
            NULL,
            tskIDLE_PRIORITY + 2,
            NULL,
            0) == pdPASS
            ? ESP_OK
            : ESP_FAIL);
    ESP_ERROR_CHECK(
        xTaskCreatePinnedToCore(
            inference_task,
            "audio_inference",
            kInferenceTaskStackBytes,
            NULL,
            tskIDLE_PRIORITY + 1,
            &s_inference_task_handle,
            1) == pdPASS
            ? ESP_OK
            : ESP_FAIL);
    vTaskDelete(NULL);
}
