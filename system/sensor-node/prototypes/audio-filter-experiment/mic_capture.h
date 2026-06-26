#ifndef AUDIO_FILTER_EXPERIMENT_MIC_CAPTURE_H
#define AUDIO_FILTER_EXPERIMENT_MIC_CAPTURE_H

#include <stddef.h>
#include <stdint.h>

#include "driver/i2s_std.h"
#include "esp_err.h"
#include "freertos/FreeRTOS.h"

typedef struct {
    uint32_t sample_rate_hz;
    size_t dma_frame_count;
} mic_capture_config_t;

typedef struct {
    i2s_chan_handle_t rx_handle;
    int32_t *raw_frame_buffer;
    size_t raw_frame_buffer_size_bytes;
} mic_capture_t;

esp_err_t mic_capture_init(mic_capture_t *capture, const mic_capture_config_t *config);
esp_err_t mic_capture_read(
    mic_capture_t *capture,
    int16_t *pcm_buffer,
    size_t sample_capacity,
    size_t *samples_read,
    TickType_t timeout_ticks);
void mic_capture_deinit(mic_capture_t *capture);

#endif  /* AUDIO_FILTER_EXPERIMENT_MIC_CAPTURE_H */
