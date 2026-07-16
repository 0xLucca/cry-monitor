#include "modules/audio_capture/audio_capture.h"

#include <limits.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

#include "esp_check.h"
#include "esp_heap_caps.h"
#include "esp_log.h"

#include "board_config.h"

namespace {

const char *TAG = "audio_capture";

static int16_t slot32_to_pcm16(int32_t raw_sample)
{
    int32_t sample_16 = raw_sample >> 16;

    if (sample_16 > INT16_MAX) {
        return INT16_MAX;
    }
    if (sample_16 < INT16_MIN) {
        return INT16_MIN;
    }

    return (int16_t) sample_16;
}

}  // namespace

esp_err_t audio_capture_init(audio_capture_t *capture, const audio_capture_config_t *config)
{
    i2s_chan_config_t chan_cfg = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_0, I2S_ROLE_MASTER);
    esp_err_t result = ESP_OK;

    if (capture == NULL || config == NULL || config->dma_frame_count == 0) {
        return ESP_ERR_INVALID_ARG;
    }

    memset(capture, 0, sizeof(*capture));
    capture->raw_frame_buffer_size_bytes = config->dma_frame_count * 2 * sizeof(int32_t);
    capture->raw_frame_buffer =
        (int32_t *) heap_caps_malloc(capture->raw_frame_buffer_size_bytes, MALLOC_CAP_8BIT);
    if (capture->raw_frame_buffer == NULL) {
        return ESP_ERR_NO_MEM;
    }

    i2s_std_config_t std_cfg = {
        .clk_cfg = I2S_STD_CLK_DEFAULT_CONFIG(config->sample_rate_hz),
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

    result = i2s_new_channel(&chan_cfg, NULL, &capture->rx_handle);
    if (result != ESP_OK) {
        audio_capture_deinit(capture);
        return result;
    }

    result = i2s_channel_init_std_mode(capture->rx_handle, &std_cfg);
    if (result != ESP_OK) {
        audio_capture_deinit(capture);
        return result;
    }

    result = i2s_channel_enable(capture->rx_handle);
    if (result != ESP_OK) {
        audio_capture_deinit(capture);
        return result;
    }

    ESP_LOGI(TAG, "Audio capture initialized at %lu Hz", (unsigned long) config->sample_rate_hz);
    return ESP_OK;
}

esp_err_t audio_capture_read(
    audio_capture_t *capture,
    int16_t *pcm_buffer,
    size_t sample_capacity,
    size_t *samples_read,
    TickType_t timeout_ticks)
{
    size_t bytes_read = 0;
    size_t frame_count = 0;
    size_t captured = 0;
    esp_err_t result = ESP_OK;

    if (capture == NULL || pcm_buffer == NULL || sample_capacity == 0 || samples_read == NULL) {
        return ESP_ERR_INVALID_ARG;
    }

    *samples_read = 0;

    result = i2s_channel_read(
        capture->rx_handle,
        capture->raw_frame_buffer,
        capture->raw_frame_buffer_size_bytes,
        &bytes_read,
        timeout_ticks);
    if (result != ESP_OK) {
        return result;
    }

    frame_count = bytes_read / (sizeof(int32_t) * 2);
    for (size_t i = 0; i < frame_count && captured < sample_capacity; ++i) {
        pcm_buffer[captured++] = slot32_to_pcm16(capture->raw_frame_buffer[i * 2]);
    }

    *samples_read = captured;
    return ESP_OK;
}

void audio_capture_deinit(audio_capture_t *capture)
{
    if (capture == NULL) {
        return;
    }

    if (capture->rx_handle != NULL) {
        i2s_channel_disable(capture->rx_handle);
        i2s_del_channel(capture->rx_handle);
    }

    free(capture->raw_frame_buffer);
    memset(capture, 0, sizeof(*capture));
}
