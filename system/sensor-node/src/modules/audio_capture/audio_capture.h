#ifndef SENSOR_NODE_AUDIO_CAPTURE_H
#define SENSOR_NODE_AUDIO_CAPTURE_H

#include <stddef.h>
#include <stdint.h>

#include "driver/i2s_std.h"
#include "esp_err.h"
#include "freertos/FreeRTOS.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint32_t sample_rate_hz;
    size_t dma_frame_count;
} audio_capture_config_t;

typedef struct {
    i2s_chan_handle_t rx_handle;
    int32_t *raw_frame_buffer;
    size_t raw_frame_buffer_size_bytes;
} audio_capture_t;

esp_err_t audio_capture_init(audio_capture_t *capture, const audio_capture_config_t *config);
esp_err_t audio_capture_read(
    audio_capture_t *capture,
    int16_t *pcm_buffer,
    size_t sample_capacity,
    size_t *samples_read,
    TickType_t timeout_ticks);
void audio_capture_deinit(audio_capture_t *capture);

#ifdef __cplusplus
}
#endif

#endif  /* SENSOR_NODE_AUDIO_CAPTURE_H */
