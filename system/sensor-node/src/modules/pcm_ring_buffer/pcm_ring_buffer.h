#ifndef SENSOR_NODE_PCM_RING_BUFFER_H
#define SENSOR_NODE_PCM_RING_BUFFER_H

#include <stddef.h>
#include <stdint.h>

#include "esp_err.h"

typedef struct {
    int16_t *storage;
    size_t capacity;
    size_t size;
    size_t write_index;
} pcm_ring_buffer_t;

esp_err_t pcm_ring_buffer_init(pcm_ring_buffer_t *ring_buffer, int16_t *storage, size_t capacity);
void pcm_ring_buffer_reset(pcm_ring_buffer_t *ring_buffer);
size_t pcm_ring_buffer_write(pcm_ring_buffer_t *ring_buffer, const int16_t *samples, size_t sample_count);
size_t pcm_ring_buffer_copy_latest(const pcm_ring_buffer_t *ring_buffer, int16_t *destination, size_t sample_count);
size_t pcm_ring_buffer_size(const pcm_ring_buffer_t *ring_buffer);
size_t pcm_ring_buffer_capacity(const pcm_ring_buffer_t *ring_buffer);

#endif  /* SENSOR_NODE_PCM_RING_BUFFER_H */
