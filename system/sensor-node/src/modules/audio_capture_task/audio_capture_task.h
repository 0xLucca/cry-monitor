#ifndef SENSOR_NODE_AUDIO_CAPTURE_TASK_H
#define SENSOR_NODE_AUDIO_CAPTURE_TASK_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "esp_err.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"

#include "modules/audio_capture/audio_capture.h"
#include "modules/pcm_ring_buffer/pcm_ring_buffer.h"

typedef struct {
    uint32_t sample_rate_hz;
    size_t dma_frame_count;
    size_t chunk_samples;
    size_t ring_capacity_samples;
    uint32_t task_stack_size;
    UBaseType_t task_priority;
    BaseType_t task_core_id;
} audio_capture_task_config_t;

typedef struct {
    audio_capture_t capture;
    pcm_ring_buffer_t ring_buffer;
    int16_t *ring_storage;
    int16_t *chunk_buffer;
    size_t chunk_capacity_samples;
    SemaphoreHandle_t mutex;
    TaskHandle_t task_handle;
    volatile bool running;
    volatile uint64_t total_samples_captured;
} audio_capture_task_t;

esp_err_t audio_capture_task_start(audio_capture_task_t *task, const audio_capture_task_config_t *config);
void audio_capture_task_stop(audio_capture_task_t *task);
size_t audio_capture_task_available_samples(audio_capture_task_t *task);
size_t audio_capture_task_snapshot_latest(audio_capture_task_t *task, int16_t *destination, size_t sample_count);
uint64_t audio_capture_task_total_samples(audio_capture_task_t *task);
bool audio_capture_task_is_running(audio_capture_task_t *task);

#endif  /* SENSOR_NODE_AUDIO_CAPTURE_TASK_H */
