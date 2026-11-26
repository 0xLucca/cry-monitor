#include "lab_wifi_config.h"

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <math.h>
#include <netdb.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include "driver/gpio.h"
#include "esp_check.h"
#include "esp_event.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_netif.h"
#include "esp_rom_crc.h"
#include "esp_sleep.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include "freertos/FreeRTOS.h"
#include "freertos/event_groups.h"
#include "freertos/queue.h"
#include "freertos/task.h"
#include "nvs_flash.h"

#include "feature_quantizer.h"
#include "model_runner.h"
#include "modules/audio_capture/audio_capture.h"

#ifndef SENSOR_NODE_LOW_POWER_TRIGGER
#define SENSOR_NODE_LOW_POWER_TRIGGER 0
#endif

#ifndef SENSOR_NODE_SECURE_CONNECTIVITY
#define SENSOR_NODE_SECURE_CONNECTIVITY 0
#endif

#if SENSOR_NODE_LOW_POWER_TRIGGER
#include "power_sleep_gate.h"
#endif

#if SENSOR_NODE_SECURE_CONNECTIVITY
extern "C" {
#include "modules/provisioning_reset_button/provisioning_reset_button.h"
#include "modules/receiver_connection/receiver_connection.h"
#include "modules/rgb_led/rgb_led.h"
#include "modules/wifi_provisioning/wifi_provisioning.h"
}
#endif

namespace {

constexpr const char *TAG = "audio_ml_live_wifi";

constexpr uint32_t kSampleRateHz = FEATURE_QUANTIZER_SAMPLE_RATE_HZ;
constexpr uint16_t kBitsPerSample = 16;
constexpr uint16_t kChannelCount = 1;
constexpr size_t kInferenceWindowSamples = FEATURE_QUANTIZER_INPUT_SAMPLES;
constexpr size_t kInferenceHopSamples = 4000;
constexpr size_t kPreTriggerSamples = 2 * kSampleRateHz;
constexpr size_t kPostTriggerSamples = 3 * kSampleRateHz;
constexpr size_t kClipSampleCount = kPreTriggerSamples + kPostTriggerSamples;
// Keep one extra second so the inference task can finish before it snapshots
// the complete pre/post-trigger interval without losing the oldest samples.
constexpr size_t kHistoryBufferSamples = kClipSampleCount + kSampleRateHz;
constexpr size_t kCaptureReadBufferSamples = 512;
constexpr size_t kDmaFrameCount = 256;
constexpr size_t kCaptureTaskStackBytes = 4096;
constexpr size_t kInferenceTaskStackBytes = 12288;

constexpr TickType_t kAudioReadTimeoutTicks = pdMS_TO_TICKS(1000);
constexpr int kTriggerConnectAttempts = 5;
constexpr int kTriggerConnectRetryDelayMs = 250;
constexpr int kWifiDhcpTimeoutMs = 15000;
#if !SENSOR_NODE_SECURE_CONNECTIVITY
constexpr int kTriggerSocketTimeoutSeconds = 5;
constexpr int kTriggerConnectTimeoutSeconds = 3;
#endif
constexpr int kRefractoryPeriodMs = 4000;
constexpr float kTriggerThreshold = MODEL_RUNNER_RECOMMENDED_THRESHOLD;
constexpr float kMinimumWindowRms = 0.0002f;
constexpr int kTriggerConsecutiveWindows = 2;
constexpr const char *kModelVersion = "fixed_v3_hard_negative_finetune";

#if SENSOR_NODE_LOW_POWER_TRIGGER
constexpr gpio_num_t kSoundTriggerGpio = GPIO_NUM_8;
constexpr int kQuietTimeoutMs = 10000;
constexpr int kPowerStatusIntervalMs = 1000;
constexpr size_t kPowerTaskStackBytes = 4096;
#endif

#if !SENSOR_NODE_SECURE_CONNECTIVITY
constexpr const char *kWifiSsid = SENSOR_NODE_LAB_WIFI_SSID;
constexpr const char *kWifiPassword = SENSOR_NODE_LAB_WIFI_PASSWORD;
constexpr const char *kServerHost = SENSOR_NODE_LAB_RECEIVER_HOST;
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
#else
constexpr gpio_num_t kStatusLedGpio = GPIO_NUM_48;
static wifi_provisioning_t s_wifi_provisioning = {};
static receiver_credentials_t s_receiver_credentials = {};
#endif
static TaskHandle_t s_inference_task_handle = NULL;
static audio_capture_t s_capture = {};
static int16_t *s_inference_window = nullptr;
static int16_t *s_processing_window = nullptr;
static int16_t *s_snapshot_windows[2] = {nullptr, nullptr};
static uint64_t s_snapshot_end_samples[2] = {0, 0};
static int16_t *s_trigger_clip = nullptr;
static int16_t *s_history_ring = nullptr;
static int16_t s_capture_read_buffer[kCaptureReadBufferSamples];
static int8_t s_quantized_input[MODEL_RUNNER_INPUT_ROWS][MODEL_RUNNER_INPUT_COLS];
static size_t s_window_filled = 0;
static size_t s_samples_since_inference = 0;
static uint64_t s_total_samples_captured = 0;
static uint64_t s_processing_window_end_sample = 0;
static uint32_t s_trigger_sequence = 0;
static int64_t s_last_trigger_time_us = 0;
static int s_positive_streak = 0;
static volatile int s_active_snapshot_index = -1;
static portMUX_TYPE s_history_mux = portMUX_INITIALIZER_UNLOCKED;

#if SENSOR_NODE_LOW_POWER_TRIGGER
static TaskHandle_t s_power_task_handle = NULL;
static portMUX_TYPE s_sound_trigger_mux = portMUX_INITIALIZER_UNLOCKED;
static volatile uint32_t s_pending_sound_pulses = 0;
static PowerSleepGate s_power_sleep_gate;
static size_t s_trigger_pre_samples = 0;
#if SENSOR_NODE_SECURE_CONNECTIVITY
struct UploadRequest {
    uint32_t sequence;
    model_runner_result_t result;
    uint32_t pre_trigger_samples;
    int64_t capture_deadline_us;
};
constexpr size_t kStreamChunkSamples = 2048;
static size_t s_clip_samples_ready = 0;
static portMUX_TYPE s_clip_progress_mux = portMUX_INITIALIZER_UNLOCKED;

static size_t clip_samples_ready(void)
{
    portENTER_CRITICAL(&s_clip_progress_mux);
    const size_t count = s_clip_samples_ready;
    portEXIT_CRITICAL(&s_clip_progress_mux);
    return count;
}

static void publish_clip_samples(size_t count)
{
    portENTER_CRITICAL(&s_clip_progress_mux);
    s_clip_samples_ready = count;
    portEXIT_CRITICAL(&s_clip_progress_mux);
}
constexpr size_t kNetworkTaskStackBytes = 8192;
constexpr EventBits_t kNetworkInitialized = BIT0;
constexpr EventBits_t kClipReady = BIT1;
constexpr EventBits_t kClipCancelled = BIT2;
constexpr EventBits_t kUploadFinished = BIT3;
constexpr EventBits_t kUploadSucceeded = BIT4;
constexpr EventBits_t kUploadCycleBits =
    kClipReady | kClipCancelled | kUploadFinished | kUploadSucceeded;
static QueueHandle_t s_upload_requests = NULL;
static EventGroupHandle_t s_upload_events = NULL;
#endif
#if !SENSOR_NODE_SECURE_CONNECTIVITY
static bool s_wifi_should_run = false;
#endif
#endif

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
    s_inference_window = (int16_t *) allocate_buffer(
        kInferenceWindowSamples * sizeof(int16_t),
        MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT,
        "inference_window");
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
    s_history_ring = (int16_t *) allocate_buffer(
        kHistoryBufferSamples * sizeof(int16_t),
        MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT,
        "history_ring");

    if (s_inference_window == nullptr || s_processing_window == nullptr ||
        s_snapshot_windows[0] == nullptr || s_snapshot_windows[1] == nullptr ||
        s_trigger_clip == nullptr || s_history_ring == nullptr) {
        return ESP_ERR_NO_MEM;
    }

    memset(s_inference_window, 0, kInferenceWindowSamples * sizeof(int16_t));

    return ESP_OK;
}

static void print_status(const char *status)
{
    printf("STATUS:%s\n", status);
}

#if SENSOR_NODE_LOW_POWER_TRIGGER
static void trace_stage(const char *stage, uint32_t sequence = 0)
{
    printf("TRACE:STAGE=%s SEQUENCE=%" PRIu32 " DEVICE_US=%" PRId64 "\n",
           stage, sequence, esp_timer_get_time());
}

static bool pipeline_is_busy(void)
{
    return s_power_sleep_gate.pipeline_is_busy();
}

static uint32_t take_pending_sound_pulses(void)
{
    uint32_t pulses = 0;

    portENTER_CRITICAL(&s_sound_trigger_mux);
    pulses = s_pending_sound_pulses;
    s_pending_sound_pulses = 0;
    portEXIT_CRITICAL(&s_sound_trigger_mux);
    return pulses;
}

static void IRAM_ATTR sound_trigger_falling_edge_isr(void *argument)
{
    (void) argument;

    portENTER_CRITICAL_ISR(&s_sound_trigger_mux);
    s_pending_sound_pulses += 1;
    portEXIT_CRITICAL_ISR(&s_sound_trigger_mux);

    if (s_power_task_handle != NULL) {
        BaseType_t higher_priority_task_woken = pdFALSE;
        vTaskNotifyGiveFromISR(s_power_task_handle, &higher_priority_task_woken);
        portYIELD_FROM_ISR(higher_priority_task_woken);
    }
}

static esp_err_t configure_sound_trigger(void)
{
    const gpio_config_t config = {
        .pin_bit_mask = 1ULL << kSoundTriggerGpio,
        .mode = GPIO_MODE_INPUT,
        .pull_up_en = GPIO_PULLUP_ENABLE,
        .pull_down_en = GPIO_PULLDOWN_DISABLE,
        .intr_type = GPIO_INTR_NEGEDGE,
    };

    ESP_RETURN_ON_ERROR(gpio_config(&config), TAG, "Failed to configure sound-trigger GPIO");

    esp_err_t result = gpio_install_isr_service(0);
    if (result != ESP_OK && result != ESP_ERR_INVALID_STATE) {
        return result;
    }
    return gpio_isr_handler_add(kSoundTriggerGpio, sound_trigger_falling_edge_isr, NULL);
}

static void print_low_power_boot_reason(void)
{
    const uint32_t wake_causes = esp_sleep_get_wakeup_causes();
    const uint32_t ext1_mask = 1UL << ESP_SLEEP_WAKEUP_EXT1;

    if ((wake_causes & ext1_mask) != 0) {
        const uint64_t wake_gpio_mask = esp_sleep_get_ext1_wakeup_status();
        const bool sound_trigger_woke =
            (wake_gpio_mask & (1ULL << kSoundTriggerGpio)) != 0;
#if SENSOR_NODE_SECURE_CONNECTIVITY
        const bool reset_button_woke =
            (wake_gpio_mask & (1ULL << SENSOR_NODE_RESET_BUTTON_GPIO)) != 0;
        const char *source = sound_trigger_woke && reset_button_woke
            ? "SOUND_TRIGGER_AND_RESET_BUTTON"
            : sound_trigger_woke
                ? "SOUND_TRIGGER"
                : reset_button_woke ? "RESET_BUTTON" : "UNKNOWN_EXT1_GPIO";
#else
        const char *source = sound_trigger_woke
            ? "SOUND_TRIGGER"
            : "UNKNOWN_EXT1_GPIO";
#endif
        printf(
            "STATUS:WAKE SOURCE:%s WAKE_GPIO_MASK:0x%016" PRIx64 "\n",
            source,
            wake_gpio_mask);
    } else {
        printf(
            "STATUS:BOOT SOURCE:POWER_ON_OR_RESET GPIO:%d WAKE_CAUSES:0x%08" PRIx32 "\n",
            (int) kSoundTriggerGpio,
            wake_causes);
    }
}

static bool sleep_was_interrupted(void)
{
    const uint32_t pulses = take_pending_sound_pulses();
    const bool output_high = gpio_get_level(kSoundTriggerGpio) != 0;
    const bool busy = pipeline_is_busy();
#if SENSOR_NODE_SECURE_CONNECTIVITY
    const bool reset_button_released =
        gpio_get_level((gpio_num_t) SENSOR_NODE_RESET_BUTTON_GPIO) != 0;
#else
    const bool reset_button_released = true;
#endif

    if (pulses == 0 && output_high && reset_button_released && !busy) {
        return false;
    }

    printf(
        "STATUS:SLEEP_CANCELLED REASON:NEW_ACTIVITY PULSES:%" PRIu32
        " OUTPUT:%s RESET_BUTTON_RELEASED:%s PIPELINE_BUSY:%s\n",
        pulses,
        output_high ? "true" : "false",
        reset_button_released ? "true" : "false",
        busy ? "true" : "false");
    return true;
}

enum class SleepAttemptResult { PipelineBusy, NewActivity, Sleeping };

static SleepAttemptResult cancel_sleep_preparation(void)
{
    s_power_sleep_gate.cancel_sleep_preparation();
    // Capture keeps updating the history while sleep is being prepared. On a
    // new sound, process its latest window even if its notification was already
    // consumed while the sleep reservation prevented inference from starting.
    xTaskNotifyGive(s_inference_task_handle);
    return SleepAttemptResult::NewActivity;
}

static SleepAttemptResult try_enter_deep_sleep(void)
{
    if (!s_power_sleep_gate.try_prepare_sleep()) {
        return SleepAttemptResult::PipelineBusy;
    }

    uint64_t wake_mask = 1ULL << kSoundTriggerGpio;
#if SENSOR_NODE_SECURE_CONNECTIVITY && SENSOR_NODE_RESET_BUTTON_DEEP_SLEEP_WAKE
    wake_mask |= 1ULL << SENSOR_NODE_RESET_BUTTON_GPIO;
#endif
    ESP_ERROR_CHECK(esp_sleep_enable_ext1_wakeup_io(
        wake_mask,
        ESP_EXT1_WAKEUP_ANY_LOW));

#if SENSOR_NODE_SECURE_CONNECTIVITY && SENSOR_NODE_RESET_BUTTON_DEEP_SLEEP_WAKE
    printf(
        "STATUS:PREPARING_SLEEP REASON:NO_ACTIVITY_FOR_%d_MS WAKE_ON:GPIO%d_OR_GPIO%d_LOW\n",
        kQuietTimeoutMs,
        (int) kSoundTriggerGpio,
        SENSOR_NODE_RESET_BUTTON_GPIO);
#else
    printf(
        "STATUS:PREPARING_SLEEP REASON:NO_ACTIVITY_FOR_%d_MS WAKE_ON:GPIO%d_LOW\n",
        kQuietTimeoutMs,
        (int) kSoundTriggerGpio);
#endif
    fflush(stdout);
    vTaskDelay(pdMS_TO_TICKS(100));

    if (sleep_was_interrupted()) {
        return cancel_sleep_preparation();
    }

#if SENSOR_NODE_SECURE_CONNECTIVITY && SENSOR_NODE_RESET_BUTTON_DEEP_SLEEP_WAKE
    printf(
        "STATUS:SLEEP REASON:NO_ACTIVITY_FOR_%d_MS WAKE_ON:GPIO%d_OR_GPIO%d_LOW\n",
        kQuietTimeoutMs,
        (int) kSoundTriggerGpio,
        SENSOR_NODE_RESET_BUTTON_GPIO);
#else
    printf(
        "STATUS:SLEEP REASON:NO_ACTIVITY_FOR_%d_MS WAKE_ON:GPIO%d_LOW\n",
        kQuietTimeoutMs,
        (int) kSoundTriggerGpio);
#endif
    fflush(stdout);
    vTaskDelay(pdMS_TO_TICKS(20));

    if (sleep_was_interrupted()) {
        return cancel_sleep_preparation();
    }

    esp_deep_sleep_start();
    return SleepAttemptResult::Sleeping;
}

static void power_monitor_task(void *argument)
{
    (void) argument;
    int64_t last_activity_us = esp_timer_get_time();
    int64_t last_status_us = last_activity_us;
    uint32_t pulses_since_status = 0;

    printf(
        "STATUS:AWAKE QUIET_TIMEOUT_MS:%d GPIO:%d ACTIVE_LEVEL:LOW\n",
        kQuietTimeoutMs,
        (int) kSoundTriggerGpio);

    while (true) {
        (void) ulTaskNotifyTake(pdTRUE, pdMS_TO_TICKS(100));

        const int64_t now_us = esp_timer_get_time();
        const uint32_t pulses = take_pending_sound_pulses();
        const bool output_high = gpio_get_level(kSoundTriggerGpio) != 0;
#if SENSOR_NODE_SECURE_CONNECTIVITY
        const bool reset_button_released =
            gpio_get_level((gpio_num_t) SENSOR_NODE_RESET_BUTTON_GPIO) != 0;
#else
        const bool reset_button_released = true;
#endif

        if (pulses > 0 || !output_high) {
            last_activity_us = now_us;
        }
        if (pulses > 0) {
            pulses_since_status += pulses;
        }

        const int64_t quiet_us = now_us - last_activity_us;
        if ((now_us - last_status_us) >= (int64_t) kPowerStatusIntervalMs * 1000LL) {
            const int64_t sleep_in_us =
                (int64_t) kQuietTimeoutMs * 1000LL - quiet_us;
            printf(
                "STATUS:AWAKE OUTPUT:%s PULSES:%" PRIu32
                " QUIET_MS:%lld SLEEP_IN_MS:%lld PIPELINE_BUSY:%s\n",
                output_high ? "true" : "false",
                pulses_since_status,
                (long long) (quiet_us / 1000LL),
                (long long) (sleep_in_us > 0 ? sleep_in_us / 1000LL : 0),
                pipeline_is_busy() ? "true" : "false");
            pulses_since_status = 0;
            last_status_us = now_us;
        }

        if (output_high && reset_button_released &&
            quiet_us >= (int64_t) kQuietTimeoutMs * 1000LL) {
            if (try_enter_deep_sleep() == SleepAttemptResult::NewActivity) {
                last_activity_us = esp_timer_get_time();
                last_status_us = last_activity_us;
            }
        }
    }
}
#endif

#if !SENSOR_NODE_SECURE_CONNECTIVITY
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
#if SENSOR_NODE_LOW_POWER_TRIGGER
        if (!s_wifi_should_run) {
            return;
        }
#endif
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
#if SENSOR_NODE_LOW_POWER_TRIGGER
    print_status("WIFI_RADIO_OFF");
#else
    ESP_ERROR_CHECK(esp_wifi_start());
#endif
}

#if SENSOR_NODE_LOW_POWER_TRIGGER
static bool start_wifi_for_upload(void)
{
    s_wifi_should_run = true;
    print_status("WIFI_RADIO_STARTING");
    ESP_ERROR_CHECK(esp_wifi_start());
    return true;
}

static void stop_wifi_after_upload(void)
{
    s_wifi_should_run = false;
    xEventGroupClearBits(s_wifi_event_group, kWifiConnectedBit);

    esp_err_t result = esp_wifi_stop();
    if (result != ESP_OK && result != ESP_ERR_WIFI_NOT_STARTED) {
        ESP_ERROR_CHECK(result);
    }
    print_status("WIFI_RADIO_OFF");
}
#endif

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

#else

#if SENSOR_NODE_LOW_POWER_TRIGGER
static bool start_wifi_for_upload(void)
{
    print_status("WIFI_RADIO_STARTING");
    esp_err_t result = wifi_provisioning_connect_saved(&s_wifi_provisioning);
    if (result != ESP_OK) {
        ESP_LOGE(TAG, "Failed to start provisioned Wi-Fi: %s", esp_err_to_name(result));
        return false;
    }
    return true;
}

static void stop_wifi_after_upload(void)
{
    wifi_station_stop_driver(&s_wifi_provisioning.station);
    print_status("WIFI_RADIO_OFF");
}
#endif

static bool wait_for_wifi_connection(TickType_t timeout_ticks)
{
    return wifi_station_wait_until_connected(&s_wifi_provisioning.station, timeout_ticks);
}

#endif

#if !SENSOR_NODE_SECURE_CONNECTIVITY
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
#endif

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

static uint64_t history_append(const int16_t *samples, size_t sample_count)
{
    portENTER_CRITICAL(&s_history_mux);

    size_t write_index = (size_t) (s_total_samples_captured % kHistoryBufferSamples);
    size_t first_count = sample_count;
    size_t space_to_end = kHistoryBufferSamples - write_index;
    if (first_count > space_to_end) {
        first_count = space_to_end;
    }

    memcpy(&s_history_ring[write_index], samples, first_count * sizeof(int16_t));
    if (first_count < sample_count) {
        memcpy(
            s_history_ring,
            &samples[first_count],
            (sample_count - first_count) * sizeof(int16_t));
    }
    s_total_samples_captured += sample_count;
    uint64_t total_samples = s_total_samples_captured;

    portEXIT_CRITICAL(&s_history_mux);
    return total_samples;
}

static uint64_t history_total_samples(void)
{
    portENTER_CRITICAL(&s_history_mux);
    uint64_t total_samples = s_total_samples_captured;
    portEXIT_CRITICAL(&s_history_mux);
    return total_samples;
}

static bool history_copy_range(uint64_t start_sample, size_t sample_count, int16_t *destination)
{
    constexpr size_t kCopyChunkSamples = 512;
    size_t copied_samples = 0;

    while (copied_samples < sample_count) {
        size_t chunk_samples = sample_count - copied_samples;
        if (chunk_samples > kCopyChunkSamples) {
            chunk_samples = kCopyChunkSamples;
        }

        uint64_t chunk_start = start_sample + copied_samples;
        bool chunk_available = false;

        portENTER_CRITICAL(&s_history_mux);
        uint64_t oldest_sample =
            s_total_samples_captured > kHistoryBufferSamples
                ? s_total_samples_captured - kHistoryBufferSamples
                : 0;
        uint64_t chunk_end = chunk_start + chunk_samples;
        if (chunk_start >= oldest_sample && chunk_end <= s_total_samples_captured) {
            size_t read_index = (size_t) (chunk_start % kHistoryBufferSamples);
            size_t contiguous_samples = kHistoryBufferSamples - read_index;
            if (chunk_samples > contiguous_samples) {
                chunk_samples = contiguous_samples;
            }
            memcpy(
                &destination[copied_samples],
                &s_history_ring[read_index],
                chunk_samples * sizeof(int16_t));
            chunk_available = true;
        }
        portEXIT_CRITICAL(&s_history_mux);

        if (!chunk_available) {
            return false;
        }
        copied_samples += chunk_samples;
        taskYIELD();
    }

    return true;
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
        uint64_t captured_total = history_append(s_capture_read_buffer, samples_read);
#if SENSOR_NODE_LOW_POWER_TRIGGER
        if (captured_total == samples_read) {
            trace_stage("FIRST_AUDIO_READ");
        }
#endif
        s_samples_since_inference += samples_read;
#if SENSOR_NODE_LOW_POWER_TRIGGER
        should_notify_inference =
            s_samples_since_inference >= kInferenceHopSamples;
#else
        should_notify_inference =
            s_window_filled >= kInferenceWindowSamples &&
            captured_total >= kPreTriggerSamples &&
            s_samples_since_inference >= kInferenceHopSamples;
#endif
        if (should_notify_inference) {
            int next_snapshot_index = s_active_snapshot_index == 0 ? 1 : 0;
            memcpy(
                s_snapshot_windows[next_snapshot_index],
                s_inference_window,
                kInferenceWindowSamples * sizeof(int16_t));
            s_snapshot_end_samples[next_snapshot_index] = captured_total;
            __sync_synchronize();
            s_active_snapshot_index = next_snapshot_index;
            s_samples_since_inference %= kInferenceHopSamples;
        }

        if (should_notify_inference && s_inference_task_handle != NULL) {
            xTaskNotifyGive(s_inference_task_handle);
        }

    }
}

#if !SENSOR_NODE_SECURE_CONNECTIVITY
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

        int original_flags = fcntl(sock, F_GETFL, 0);
        if (original_flags < 0 || fcntl(sock, F_SETFL, original_flags | O_NONBLOCK) < 0) {
            ESP_LOGW(TAG, "Failed to configure nonblocking connect: errno=%d", errno);
            close(sock);
            sock = -1;
            continue;
        }

        int connect_result = connect(sock, candidate->ai_addr, candidate->ai_addrlen);
        if (connect_result < 0 && errno == EINPROGRESS) {
            fd_set write_fds;
            FD_ZERO(&write_fds);
            FD_SET(sock, &write_fds);
            struct timeval timeout = {
                .tv_sec = kTriggerConnectTimeoutSeconds,
                .tv_usec = 0,
            };
            connect_result = select(sock + 1, NULL, &write_fds, NULL, &timeout);
            if (connect_result > 0) {
                int socket_error = 0;
                socklen_t error_length = sizeof(socket_error);
                if (getsockopt(
                        sock,
                        SOL_SOCKET,
                        SO_ERROR,
                        &socket_error,
                        &error_length) != 0 ||
                    socket_error != 0) {
                    errno = socket_error != 0 ? socket_error : errno;
                    connect_result = -1;
                } else {
                    connect_result = 0;
                }
            } else {
                errno = connect_result == 0 ? ETIMEDOUT : errno;
                connect_result = -1;
            }
        }

        if (connect_result == 0) {
            fcntl(sock, F_SETFL, original_flags);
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
#endif

#if !(SENSOR_NODE_LOW_POWER_TRIGGER && SENSOR_NODE_SECURE_CONNECTIVITY)
static bool transmit_triggered_clip(uint32_t sequence, const model_runner_result_t *result)
{
#if !SENSOR_NODE_SECURE_CONNECTIVITY
    trigger_clip_header_t header = {
        .magic = {'P', 'C', 'M', '2'},
        .sample_rate = kSampleRateHz,
        .channels = kChannelCount,
        .bits_per_sample = kBitsPerSample,
        .sample_count = kClipSampleCount,
#if SENSOR_NODE_LOW_POWER_TRIGGER
        .pre_trigger_samples = s_trigger_pre_samples,
#else
        .pre_trigger_samples = kPreTriggerSamples,
#endif
        .trigger_score = result->output_score,
        .trigger_threshold = kTriggerThreshold,
        .inference_duration_us = (uint32_t) result->duration_us,
        .sequence = sequence,
    };
#endif
    bool sent_successfully = false;

#if SENSOR_NODE_LOW_POWER_TRIGGER
    if (!start_wifi_for_upload()) {
        return false;
    }

    // Starting the radio, associating with the AP, and obtaining a DHCP lease
    // are a separate phase from connecting to the receiver. Do not consume the
    // receiver retry budget while the station is still waiting for an IP.
    if (!wait_for_wifi_connection(pdMS_TO_TICKS(kWifiDhcpTimeoutMs))) {
        ESP_LOGE(
            TAG,
            "Trigger %lu did not obtain a Wi-Fi address within %d ms",
            (unsigned long) sequence,
            kWifiDhcpTimeoutMs);
        stop_wifi_after_upload();
        return false;
    }
#endif

    for (int attempt = 1; attempt <= kTriggerConnectAttempts; ++attempt) {
#if !SENSOR_NODE_LOW_POWER_TRIGGER
        if (!wait_for_wifi_connection(pdMS_TO_TICKS(1000))) {
            ESP_LOGW(TAG, "Trigger %lu waiting for Wi-Fi before upload attempt %d", (unsigned long) sequence, attempt);
            vTaskDelay(pdMS_TO_TICKS(kTriggerConnectRetryDelayMs));
            continue;
        }
#endif

#if SENSOR_NODE_SECURE_CONNECTIVITY
        char error[128] = {};
        esp_err_t send_result = receiver_connection_send_pcm2(
            &s_receiver_credentials,
            kSampleRateHz,
            kChannelCount,
            kBitsPerSample,
            s_trigger_clip,
            kClipSampleCount,
#if SENSOR_NODE_LOW_POWER_TRIGGER
            s_trigger_pre_samples,
#else
            kPreTriggerSamples,
#endif
            result->output_score,
            kTriggerThreshold,
            (uint32_t) result->duration_us,
            sequence,
            error,
            sizeof(error));
        if (send_result == ESP_OK) {
            sent_successfully = true;
            break;
        }
        ESP_LOGW(
            TAG,
            "Secure trigger upload attempt %d failed: %s",
            attempt,
            error[0] == '\0' ? esp_err_to_name(send_result) : error);
        vTaskDelay(pdMS_TO_TICKS(kTriggerConnectRetryDelayMs));
#else
        int sock = -1;
        sock = connect_to_receiver();
        if (sock < 0) {
            vTaskDelay(pdMS_TO_TICKS(kTriggerConnectRetryDelayMs));
            continue;
        }

        struct timeval socket_timeout = {
            .tv_sec = kTriggerSocketTimeoutSeconds,
            .tv_usec = 0,
        };
        if (setsockopt(
                sock,
                SOL_SOCKET,
                SO_SNDTIMEO,
                &socket_timeout,
                sizeof(socket_timeout)) != 0) {
            ESP_LOGW(TAG, "Failed to configure upload timeout: errno=%d", errno);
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
        sent_successfully = true;
        break;
#endif
    }

#if SENSOR_NODE_LOW_POWER_TRIGGER
    stop_wifi_after_upload();
#endif
    return sent_successfully;
}
#else

static esp_err_t send_progressive_clip(
    receiver_upload_session_t *session, const UploadRequest &request,
    char *error, size_t error_size)
{
    trace_stage("UPLOAD_BEGIN", request.sequence);
    ESP_RETURN_ON_ERROR(receiver_connection_begin_pcm2(
        session, kSampleRateHz, kChannelCount, kBitsPerSample, kClipSampleCount,
        request.pre_trigger_samples, request.result.output_score, kTriggerThreshold,
        (uint32_t) request.result.duration_us, request.sequence, error, error_size),
        TAG, "Failed to begin progressive clip");

    size_t sent_samples = 0;
    while (sent_samples < kClipSampleCount) {
        if ((xEventGroupGetBits(s_upload_events) & kClipCancelled) != 0) {
            snprintf(error, error_size, "Capture cancelled during upload");
            return ESP_FAIL;
        }
        // The short progress critical section provides the cross-core memory
        // barrier after copying. Published samples remain immutable until this
        // upload and any retry have ended; no network I/O holds the lock.
        const size_t available = clip_samples_ready();
        if (available == sent_samples) {
            if (esp_timer_get_time() >= request.capture_deadline_us) {
                snprintf(error, error_size, "Capture timed out during upload");
                return ESP_ERR_TIMEOUT;
            }
            vTaskDelay(pdMS_TO_TICKS(5));
            continue;
        }
        const size_t remaining = available - sent_samples;
        const size_t count = remaining < kStreamChunkSamples ? remaining : kStreamChunkSamples;
        ESP_RETURN_ON_ERROR(receiver_connection_write_pcm2(
            session, &s_trigger_clip[sent_samples], count, error, error_size),
            TAG, "Failed to send progressive clip chunk");
        sent_samples += count;
    }
    trace_stage("UPLOAD_PAYLOAD_DONE", request.sequence);
    return receiver_connection_finish_pcm2(session, error, error_size);
}

static bool connect_and_send_pending_clip(const UploadRequest &request)
{
    trace_stage("WIFI_CONNECT_BEGIN", request.sequence);
    if (!start_wifi_for_upload() ||
        !wait_for_wifi_connection(pdMS_TO_TICKS(kWifiDhcpTimeoutMs))) {
        ESP_LOGE(TAG, "Trigger %lu failed to obtain a Wi-Fi address", (unsigned long) request.sequence);
        return false;
    }
    trace_stage("WIFI_IP_READY", request.sequence);

    for (int attempt = 1; attempt <= kTriggerConnectAttempts; ++attempt) {
        if ((xEventGroupGetBits(s_upload_events) & kClipCancelled) != 0) {
            return false;
        }
        char error[128] = {};
        receiver_upload_session_t *session = NULL;
        trace_stage("TLS_CONNECT_BEGIN", request.sequence);
        esp_err_t result = receiver_connection_open_upload(
            &s_receiver_credentials, &session, error, sizeof(error));
        if (result == ESP_OK) {
            trace_stage("TLS_READY", request.sequence);
            result = send_progressive_clip(session, request, error, sizeof(error));
        }
        receiver_connection_close_upload(&session);
        if (result == ESP_OK) {
            return true;
        }
        ESP_LOGW(TAG, "Trigger %lu upload attempt %d failed: %s",
                 (unsigned long) request.sequence, attempt,
                 error[0] == '\0' ? esp_err_to_name(result) : error);
        vTaskDelay(pdMS_TO_TICKS(kTriggerConnectRetryDelayMs));
    }
    return false;
}

static void network_task(void *argument)
{
    (void) argument;
    trace_stage("NETWORK_INIT_BEGIN");
    rgb_led_init(kStatusLedGpio, 1);
    ESP_ERROR_CHECK(wifi_provisioning_start_services(&s_wifi_provisioning));
    ESP_ERROR_CHECK(provisioning_reset_button_start(&s_wifi_provisioning));
    print_status("WIFI_RADIO_OFF");
    trace_stage("NETWORK_INIT_READY");
    xEventGroupSetBits(s_upload_events, kNetworkInitialized);

    UploadRequest request = {};
    while (true) {
        if (xQueueReceive(s_upload_requests, &request, portMAX_DELAY) != pdTRUE) {
            continue;
        }
        const bool sent = connect_and_send_pending_clip(request);
        // The inference task retains the sleep gate until this cleanup and
        // completion signal, including every timeout and cancelled capture.
        stop_wifi_after_upload();
        trace_stage(sent ? "UPLOAD_DONE" : "UPLOAD_FAILED", request.sequence);
        ESP_LOGI(TAG, "Network task stack remaining=%u bytes",
                 (unsigned) uxTaskGetStackHighWaterMark(NULL));
        xEventGroupSetBits(s_upload_events,
                          kUploadFinished | (sent ? kUploadSucceeded : 0));
    }
}
#endif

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
    s_processing_window_end_sample = s_snapshot_end_samples[snapshot_index];
    return true;
}

static bool capture_trigger_interval(uint64_t inference_window_end_sample)
{
#if SENSOR_NODE_LOW_POWER_TRIGGER
    const size_t pre_trigger_samples =
        inference_window_end_sample < kPreTriggerSamples
            ? (size_t) inference_window_end_sample
            : kPreTriggerSamples;
    const size_t post_trigger_samples = kClipSampleCount - pre_trigger_samples;
    s_trigger_pre_samples = pre_trigger_samples;
#else
    if (inference_window_end_sample < kPreTriggerSamples) {
        return false;
    }
    const size_t pre_trigger_samples = kPreTriggerSamples;
    const size_t post_trigger_samples = kPostTriggerSamples;
#endif

    int64_t deadline_us = esp_timer_get_time() +
        ((int64_t) post_trigger_samples * 1000000LL / kSampleRateHz) + 1000000LL;

#if SENSOR_NODE_LOW_POWER_TRIGGER && SENSOR_NODE_SECURE_CONNECTIVITY
    const uint64_t first_sample = inference_window_end_sample - pre_trigger_samples;
    size_t copied_samples = 0;
    while (copied_samples < kClipSampleCount) {
        const uint64_t captured = history_total_samples();
        const size_t available = captured > first_sample
            ? (size_t) ((captured - first_sample) < kClipSampleCount
                ? (captured - first_sample) : kClipSampleCount) : 0;
        if (available == copied_samples) {
            if (esp_timer_get_time() >= deadline_us) {
                return false;
            }
            vTaskDelay(pdMS_TO_TICKS(5));
            continue;
        }
        const size_t remaining = available - copied_samples;
        const size_t count = remaining < kStreamChunkSamples ? remaining : kStreamChunkSamples;
        if (!history_copy_range(first_sample + copied_samples, count, &s_trigger_clip[copied_samples])) {
            return false;
        }
        copied_samples += count;
        publish_clip_samples(copied_samples);
    }
    return true;
#else
    const uint64_t required_end_sample = inference_window_end_sample + post_trigger_samples;
    while (history_total_samples() < required_end_sample) {
        if (esp_timer_get_time() >= deadline_us) {
            return false;
        }
        vTaskDelay(pdMS_TO_TICKS(10));
    }

    return history_copy_range(
        inference_window_end_sample - pre_trigger_samples,
        kClipSampleCount,
        s_trigger_clip);
#endif
}

static void inference_task(void *arg)
{
    (void) arg;
    feature_quantizer_stats_t stats = {};
    model_runner_result_t result = {};

#if SENSOR_NODE_SECURE_CONNECTIVITY
    ESP_LOGI(
        TAG,
        "Live trigger ready: model=%s model_bytes=%u tensor_arena=%u threshold=%.3f "
        "consecutive_windows=%d min_window_rms=%.6f refractory_ms=%d receiver_id=%s security=tls-psk-v1",
        kModelVersion,
        (unsigned) model_runner_model_size(),
        (unsigned) model_runner_tensor_arena_size(),
        kTriggerThreshold,
        kTriggerConsecutiveWindows,
        kMinimumWindowRms,
        kRefractoryPeriodMs,
        s_receiver_credentials.receiver_id);
#else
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
#endif
    print_status("LISTENING");
#if SENSOR_NODE_LOW_POWER_TRIGGER
    trace_stage("INFERENCE_READY");
#endif

    while (true) {
        ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
#if SENSOR_NODE_LOW_POWER_TRIGGER
        if (!s_power_sleep_gate.try_start_pipeline()) {
            vTaskDelay(1);
            continue;
        }
#endif
        if (!snapshot_latest_window()) {
#if SENSOR_NODE_LOW_POWER_TRIGGER
            s_power_sleep_gate.finish_pipeline();
#endif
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
#if SENSOR_NODE_LOW_POWER_TRIGGER
            s_power_sleep_gate.finish_pipeline();
#endif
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
#if SENSOR_NODE_LOW_POWER_TRIGGER
            s_power_sleep_gate.finish_pipeline();
#endif
            vTaskDelay(1);
            continue;
        }

        if (s_positive_streak < kTriggerConsecutiveWindows) {
#if SENSOR_NODE_LOW_POWER_TRIGGER
            s_power_sleep_gate.finish_pipeline();
#endif
            vTaskDelay(1);
            continue;
        }

#if SENSOR_NODE_LOW_POWER_TRIGGER
        const bool trigger_is_refractory =
            s_last_trigger_time_us > 0 &&
            (esp_timer_get_time() - s_last_trigger_time_us) <
                (int64_t) kRefractoryPeriodMs * 1000LL;
#else
        const bool trigger_is_refractory =
            (esp_timer_get_time() - s_last_trigger_time_us) <
            (int64_t) kRefractoryPeriodMs * 1000LL;
#endif
        if (trigger_is_refractory) {
            ESP_LOGW(TAG, "Trigger suppressed by refractory window");
#if SENSOR_NODE_LOW_POWER_TRIGGER
            s_power_sleep_gate.finish_pipeline();
#endif
            vTaskDelay(1);
            continue;
        }

        s_trigger_sequence += 1;
        s_last_trigger_time_us = esp_timer_get_time();
        s_positive_streak = 0;
        print_status("TRIGGERED");
#if SENSOR_NODE_LOW_POWER_TRIGGER
        trace_stage("TRIGGER_VALID", s_trigger_sequence);
#endif
#if SENSOR_NODE_LOW_POWER_TRIGGER && SENSOR_NODE_SECURE_CONNECTIVITY
        const uint32_t pre_samples = (uint32_t) (
            s_processing_window_end_sample < kPreTriggerSamples
                ? s_processing_window_end_sample : kPreTriggerSamples);
        const UploadRequest request = {
            s_trigger_sequence, result, pre_samples,
            esp_timer_get_time() +
                (int64_t) (kClipSampleCount - pre_samples) * 1000000LL / kSampleRateHz + 1000000LL,
        };
        publish_clip_samples(0);
        xEventGroupClearBits(s_upload_events, kUploadCycleBits);
        if (xQueueSend(s_upload_requests, &request, 0) != pdTRUE) {
            ESP_LOGE(TAG, "Upload queue unexpectedly busy");
            print_status("CLIP_SEND_FAILED");
            s_power_sleep_gate.finish_pipeline();
            continue;
        }
#endif
#if SENSOR_NODE_LOW_POWER_TRIGGER
        const size_t available_pre_samples =
            s_processing_window_end_sample < kPreTriggerSamples
                ? (size_t) s_processing_window_end_sample
                : kPreTriggerSamples;
        const size_t required_post_samples = kClipSampleCount - available_pre_samples;
        ESP_LOGI(
            TAG,
            "Collecting low-power trigger interval for sequence %lu pre_samples=%u post_samples=%u total_samples=%u",
            (unsigned long) s_trigger_sequence,
            (unsigned) available_pre_samples,
            (unsigned) required_post_samples,
            (unsigned) kClipSampleCount);
#else
        ESP_LOGI(
            TAG,
            "Collecting trigger interval for sequence %lu pre_samples=%u post_samples=%u",
            (unsigned long) s_trigger_sequence,
            (unsigned) kPreTriggerSamples,
            (unsigned) kPostTriggerSamples);
#endif
        const bool clip_captured = capture_trigger_interval(s_processing_window_end_sample);
#if SENSOR_NODE_LOW_POWER_TRIGGER && SENSOR_NODE_SECURE_CONNECTIVITY
        if (clip_captured) {
            printf("TRACE:STAGE=CLIP_READY SEQUENCE=%" PRIu32
                   " DEVICE_US=%" PRId64 " CAPTURE_START_SAMPLE=%" PRIu64
                   " PCM_CRC32=%08" PRIx32 "\n",
                   s_trigger_sequence, esp_timer_get_time(),
                   s_processing_window_end_sample - s_trigger_pre_samples,
                   esp_rom_crc32_le(0, (const uint8_t *) s_trigger_clip,
                                    kClipSampleCount * sizeof(int16_t)));
        } else {
            ESP_LOGE(TAG, "Failed to collect contiguous trigger interval");
            trace_stage("CLIP_CANCELLED", s_trigger_sequence);
        }
        xEventGroupSetBits(s_upload_events, clip_captured ? kClipReady : kClipCancelled);
        const EventBits_t completion = xEventGroupWaitBits(
            s_upload_events, kUploadFinished, pdFALSE, pdTRUE, portMAX_DELAY);
        const bool sent = (completion & kUploadSucceeded) != 0;
#else
        if (!clip_captured) {
            ESP_LOGE(TAG, "Failed to collect contiguous trigger interval");
            print_status("CLIP_SEND_FAILED");
#if SENSOR_NODE_LOW_POWER_TRIGGER
            s_power_sleep_gate.finish_pipeline();
#endif
            vTaskDelay(1);
            continue;
        }
        const bool sent = transmit_triggered_clip(s_trigger_sequence, &result);
#endif
        if (sent) {
            ESP_LOGI(TAG, "Trigger clip %lu sent successfully", (unsigned long) s_trigger_sequence);
            print_status("CLIP_SENT");
        } else {
            ESP_LOGE(TAG, "Trigger clip %lu failed to upload", (unsigned long) s_trigger_sequence);
            print_status("CLIP_SEND_FAILED");
        }
#if SENSOR_NODE_LOW_POWER_TRIGGER
        s_power_sleep_gate.finish_pipeline();
#endif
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

#if SENSOR_NODE_SECURE_CONNECTIVITY
    bool configured = false;
    esp_err_t nvs_result = nvs_flash_init();
    ESP_ERROR_CHECK(nvs_result);
#endif

#if SENSOR_NODE_LOW_POWER_TRIGGER
    setvbuf(stdout, NULL, _IONBF, 0);
    ESP_ERROR_CHECK(configure_sound_trigger());
    print_low_power_boot_reason();

    // The first model window contains silence until real microphone samples
    // arrive. Initialize it before starting the producer task.
    s_window_filled = kInferenceWindowSamples;
    ESP_ERROR_CHECK(allocate_runtime_buffers());

    // Keep reading I2S while provisioning, the Wi-Fi driver, and the model
    // initialize. Inference and upload tasks only start after valid saved
    // credentials have been loaded below. During setup, only this bounded RAM
    // capture ring runs; no inference or audio upload is started.
    ESP_ERROR_CHECK(audio_capture_init(&s_capture, &capture_config));
    trace_stage("AUDIO_CAPTURE_ENABLED");
    ESP_ERROR_CHECK(
        xTaskCreatePinnedToCore(
            capture_task,
            "audio_capture",
            kCaptureTaskStackBytes,
            NULL,
            // WPA3 authentication runs in the Wi-Fi task at priority 23 on
            // this core. Drain I2S above it to avoid losing DMA buffers while
            // connecting. This task blocks on I2S between bounded copies.
            configMAX_PRIORITIES - 1,
            NULL,
            0) == pdPASS
            ? ESP_OK
            : ESP_FAIL);
#endif

#if SENSOR_NODE_SECURE_CONNECTIVITY
#if SENSOR_NODE_LOW_POWER_TRIGGER
    ESP_ERROR_CHECK(wifi_provisioning_init_state(&s_wifi_provisioning));
    ESP_ERROR_CHECK(wifi_provisioning_load_saved(&s_wifi_provisioning, &configured));
#else
    rgb_led_init(kStatusLedGpio, 1);
    ESP_ERROR_CHECK(wifi_provisioning_init(&s_wifi_provisioning));
    ESP_ERROR_CHECK(provisioning_reset_button_start(&s_wifi_provisioning));
    ESP_ERROR_CHECK(wifi_provisioning_prepare(&s_wifi_provisioning, &configured));
#endif
    if (!configured) {
#if SENSOR_NODE_LOW_POWER_TRIGGER
        rgb_led_init(kStatusLedGpio, 1);
        ESP_ERROR_CHECK(wifi_provisioning_start_services(&s_wifi_provisioning));
        ESP_ERROR_CHECK(provisioning_reset_button_start(&s_wifi_provisioning));
        ESP_ERROR_CHECK(wifi_provisioning_prepare(&s_wifi_provisioning, &configured));
#endif
        print_status("PROVISIONING");
        ESP_LOGI(TAG, "Waiting for Wi-Fi credentials and receiver pairing in the setup portal");
        while (true) {
            vTaskDelay(pdMS_TO_TICKS(1000));
        }
    }
    ESP_ERROR_CHECK(wifi_provisioning_get_receiver_credentials(
        &s_wifi_provisioning,
        &s_receiver_credentials));
#if SENSOR_NODE_LOW_POWER_TRIGGER
    s_upload_requests = xQueueCreate(1, sizeof(UploadRequest));
    s_upload_events = xEventGroupCreate();
    ESP_ERROR_CHECK(s_upload_requests != NULL && s_upload_events != NULL ? ESP_OK : ESP_ERR_NO_MEM);
#else
    ESP_ERROR_CHECK(wifi_provisioning_connect_saved(&s_wifi_provisioning));
    ESP_ERROR_CHECK(
        wait_for_wifi_connection(pdMS_TO_TICKS(kWifiDhcpTimeoutMs))
            ? ESP_OK
            : ESP_ERR_TIMEOUT);
    print_status("WIFI_CONNECTED");
#endif
#endif

#if SENSOR_NODE_LOW_POWER_TRIGGER
#if !SENSOR_NODE_SECURE_CONNECTIVITY
    ESP_ERROR_CHECK(nvs_flash_init());
    init_wifi();
#endif
    trace_stage("MODEL_INIT_BEGIN");
    ESP_ERROR_CHECK(model_runner_init());
    trace_stage("MODEL_READY");
#else
    ESP_ERROR_CHECK(allocate_runtime_buffers());
#if !SENSOR_NODE_SECURE_CONNECTIVITY
    ESP_ERROR_CHECK(nvs_flash_init());
    init_wifi();
#endif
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
#endif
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
#if SENSOR_NODE_LOW_POWER_TRIGGER
#if SENSOR_NODE_SECURE_CONNECTIVITY
    ESP_ERROR_CHECK(
        xTaskCreatePinnedToCore(network_task, "audio_network",
                               kNetworkTaskStackBytes, NULL,
                               tskIDLE_PRIORITY + 1, NULL, 0) == pdPASS
            ? ESP_OK : ESP_FAIL);
    // Capture and inference already run. Keep the power monitor from entering
    // sleep while services are being initialized, even on a quiet boot.
    xEventGroupWaitBits(s_upload_events, kNetworkInitialized,
                       pdFALSE, pdTRUE, portMAX_DELAY);
#endif
    ESP_ERROR_CHECK(
        xTaskCreatePinnedToCore(
            power_monitor_task,
            "power_monitor",
            kPowerTaskStackBytes,
            NULL,
            tskIDLE_PRIORITY + 1,
            &s_power_task_handle,
            0) == pdPASS
            ? ESP_OK
            : ESP_FAIL);
#endif
    vTaskDelete(NULL);
}
