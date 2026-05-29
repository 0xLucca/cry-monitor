#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "driver/i2s_std.h"
#include "esp_check.h"
#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

static const char *TAG = "sensor_node";

#define I2S_BCLK_GPIO GPIO_NUM_33
#define I2S_WS_GPIO GPIO_NUM_25
#define I2S_DATA_IN_GPIO GPIO_NUM_32

#define SAMPLE_RATE_HZ 16000
#define DMA_FRAME_COUNT 1024
#define MIN_TRACKED_FREQUENCY_HZ 20
#define MAX_TRACKED_FREQUENCY_HZ 8000
#define MIN_FREQUENCY_TRACKING_AMPLITUDE 500

static i2s_chan_handle_t rx_handle;
static int32_t raw_frames[DMA_FRAME_COUNT * 2];
static int32_t centered_samples[DMA_FRAME_COUNT];

static esp_err_t init_microphone(void)
{
    i2s_chan_config_t chan_cfg = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_0, I2S_ROLE_MASTER);
    ESP_RETURN_ON_ERROR(i2s_new_channel(&chan_cfg, NULL, &rx_handle), TAG, "i2s_new_channel failed");

    i2s_std_config_t std_cfg = {
        .clk_cfg = I2S_STD_CLK_DEFAULT_CONFIG(SAMPLE_RATE_HZ),
        .slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_STEREO),
        .gpio_cfg = {
            .mclk = I2S_GPIO_UNUSED,
            .bclk = I2S_BCLK_GPIO,
            .ws = I2S_WS_GPIO,
            .dout = I2S_GPIO_UNUSED,
            .din = I2S_DATA_IN_GPIO,
            .invert_flags = {
                .mclk_inv = false,
                .bclk_inv = false,
                .ws_inv = false,
            },
        },
    };

    std_cfg.clk_cfg.mclk_multiple = I2S_MCLK_MULTIPLE_384;

    ESP_RETURN_ON_ERROR(i2s_channel_init_std_mode(rx_handle, &std_cfg), TAG, "i2s_channel_init_std_mode failed");
    ESP_RETURN_ON_ERROR(i2s_channel_enable(rx_handle), TAG, "i2s_channel_enable failed");
    return ESP_OK;
}

static int32_t estimate_frequency_hz(size_t frame_count, int32_t avg_amplitude)
{
    bool have_previous_sign = false;
    int previous_sign = 0;
    int32_t threshold = avg_amplitude / 4;
    int32_t zero_crossings = 0;

    if (avg_amplitude < MIN_FREQUENCY_TRACKING_AMPLITUDE) {
        return 0;
    }

    if (threshold < 32) {
        threshold = 32;
    }

    for (size_t i = 0; i < frame_count; ++i) {
        int32_t sample = centered_samples[i];
        int32_t magnitude = sample >= 0 ? sample : -sample;

        if (magnitude < threshold) {
            continue;
        }

        int sign = sample >= 0 ? 1 : -1;

        if (have_previous_sign && sign != previous_sign) {
            ++zero_crossings;
        }

        previous_sign = sign;
        have_previous_sign = true;
    }

    if (zero_crossings < 2) {
        return 0;
    }

    int32_t estimated_frequency = (zero_crossings * SAMPLE_RATE_HZ) / (2 * (int32_t) frame_count);

    if (estimated_frequency < MIN_TRACKED_FREQUENCY_HZ || estimated_frequency > MAX_TRACKED_FREQUENCY_HZ) {
        return 0;
    }

    return estimated_frequency;
}

static void read_audio_metrics(int32_t *avg_amplitude_out, int32_t *frequency_hz_out)
{
    size_t bytes_read = 0;
    size_t frame_count = 0;
    int64_t sample_sum = 0;
    int64_t amplitude_sum = 0;

    ESP_ERROR_CHECK(i2s_channel_read(rx_handle, raw_frames, sizeof(raw_frames), &bytes_read, portMAX_DELAY));
    frame_count = bytes_read / (sizeof(int32_t) * 2);

    if (frame_count == 0) {
        *avg_amplitude_out = 0;
        *frequency_hz_out = 0;
        return;
    }

    for (size_t i = 0; i < frame_count; ++i) {
        int32_t left_sample_24 = raw_frames[i * 2] >> 8;
        raw_frames[i * 2] = left_sample_24;
        sample_sum += left_sample_24;
    }

    int32_t mean = (int32_t) (sample_sum / (int64_t) frame_count);

    for (size_t i = 0; i < frame_count; ++i) {
        int32_t centered_sample = raw_frames[i * 2] - mean;
        centered_samples[i] = centered_sample;
        amplitude_sum += llabs((long long) centered_sample);
    }

    *avg_amplitude_out = (int32_t) (amplitude_sum / (int64_t) frame_count);
    *frequency_hz_out = estimate_frequency_hz(frame_count, *avg_amplitude_out);
}

void app_main(void)
{
    setvbuf(stdout, NULL, _IONBF, 0);

    ESP_LOGI(TAG, "Starting microphone level monitor");
    ESP_LOGI(TAG, "Wiring: BCLK=%d WS=%d SD=%d", I2S_BCLK_GPIO, I2S_WS_GPIO, I2S_DATA_IN_GPIO);

    ESP_ERROR_CHECK(init_microphone());

    while (1) {
        int32_t avg_amplitude = 0;
        int32_t frequency_hz = 0;

        read_audio_metrics(&avg_amplitude, &frequency_hz);
        printf("avg=%" PRIi32 " freq=%" PRIi32 "\n", avg_amplitude, frequency_hz);
    }
}
