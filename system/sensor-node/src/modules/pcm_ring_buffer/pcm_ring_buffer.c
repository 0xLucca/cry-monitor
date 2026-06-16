#include "modules/pcm_ring_buffer/pcm_ring_buffer.h"

esp_err_t pcm_ring_buffer_init(pcm_ring_buffer_t *ring_buffer, int16_t *storage, size_t capacity)
{
    if (ring_buffer == NULL || storage == NULL || capacity == 0) {
        return ESP_ERR_INVALID_ARG;
    }

    ring_buffer->storage = storage;
    ring_buffer->capacity = capacity;
    ring_buffer->size = 0;
    ring_buffer->write_index = 0;
    return ESP_OK;
}

void pcm_ring_buffer_reset(pcm_ring_buffer_t *ring_buffer)
{
    if (ring_buffer == NULL) {
        return;
    }

    ring_buffer->size = 0;
    ring_buffer->write_index = 0;
}

size_t pcm_ring_buffer_write(pcm_ring_buffer_t *ring_buffer, const int16_t *samples, size_t sample_count)
{
    size_t source_index = 0;

    if (ring_buffer == NULL || samples == NULL || sample_count == 0) {
        return 0;
    }

    if (sample_count > ring_buffer->capacity) {
        source_index = sample_count - ring_buffer->capacity;
        sample_count = ring_buffer->capacity;
    }

    for (size_t i = 0; i < sample_count; ++i) {
        ring_buffer->storage[ring_buffer->write_index] = samples[source_index + i];
        ring_buffer->write_index = (ring_buffer->write_index + 1) % ring_buffer->capacity;
    }

    if (ring_buffer->size + sample_count >= ring_buffer->capacity) {
        ring_buffer->size = ring_buffer->capacity;
    } else {
        ring_buffer->size += sample_count;
    }

    return sample_count;
}

size_t pcm_ring_buffer_copy_latest(const pcm_ring_buffer_t *ring_buffer, int16_t *destination, size_t sample_count)
{
    size_t copy_count = 0;
    size_t read_index = 0;

    if (ring_buffer == NULL || destination == NULL || sample_count == 0) {
        return 0;
    }

    copy_count = sample_count < ring_buffer->size ? sample_count : ring_buffer->size;
    if (copy_count == 0) {
        return 0;
    }

    read_index = (ring_buffer->write_index + ring_buffer->capacity - copy_count) % ring_buffer->capacity;
    for (size_t i = 0; i < copy_count; ++i) {
        destination[i] = ring_buffer->storage[(read_index + i) % ring_buffer->capacity];
    }

    return copy_count;
}

size_t pcm_ring_buffer_size(const pcm_ring_buffer_t *ring_buffer)
{
    return ring_buffer != NULL ? ring_buffer->size : 0;
}

size_t pcm_ring_buffer_capacity(const pcm_ring_buffer_t *ring_buffer)
{
    return ring_buffer != NULL ? ring_buffer->capacity : 0;
}
