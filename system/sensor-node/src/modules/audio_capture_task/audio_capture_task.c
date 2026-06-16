#include "modules/audio_capture_task/audio_capture_task.h"

#include <stdlib.h>
#include <string.h>

#include "esp_heap_caps.h"
#include "esp_log.h"
#include "freertos/semphr.h"

static const char *TAG = "audio_capture_task";

static void audio_capture_task_reset(audio_capture_task_t *task)
{
    if (task == NULL) {
        return;
    }

    memset(task, 0, sizeof(*task));
}

static void audio_capture_task_entry(void *arg)
{
    audio_capture_task_t *task = (audio_capture_task_t *) arg;

    while (task->running) {
        size_t samples_read = 0;
        esp_err_t result = audio_capture_read(
            &task->capture,
            task->chunk_buffer,
            task->chunk_capacity_samples,
            &samples_read,
            pdMS_TO_TICKS(100));

        if (result == ESP_ERR_TIMEOUT) {
            continue;
        }

        if (result != ESP_OK) {
            ESP_LOGE(TAG, "audio_capture_read failed: %s", esp_err_to_name(result));
            vTaskDelay(pdMS_TO_TICKS(20));
            continue;
        }

        if (samples_read == 0) {
            continue;
        }

        if (xSemaphoreTake(task->mutex, portMAX_DELAY) == pdTRUE) {
            pcm_ring_buffer_write(&task->ring_buffer, task->chunk_buffer, samples_read);
            task->total_samples_captured += samples_read;
            xSemaphoreGive(task->mutex);
        }
    }

    task->task_handle = NULL;
    vTaskDelete(NULL);
}

esp_err_t audio_capture_task_start(audio_capture_task_t *task, const audio_capture_task_config_t *config)
{
    audio_capture_config_t capture_config = {0};
    esp_err_t result = ESP_OK;
    BaseType_t created = pdFAIL;

    if (task == NULL || config == NULL ||
        config->sample_rate_hz == 0 ||
        config->dma_frame_count == 0 ||
        config->chunk_samples == 0 ||
        config->ring_capacity_samples == 0 ||
        config->task_stack_size == 0) {
        return ESP_ERR_INVALID_ARG;
    }

    audio_capture_task_reset(task);

    task->ring_storage = heap_caps_malloc(config->ring_capacity_samples * sizeof(int16_t), MALLOC_CAP_8BIT);
    task->chunk_buffer = heap_caps_malloc(config->chunk_samples * sizeof(int16_t), MALLOC_CAP_8BIT);
    if (task->ring_storage == NULL || task->chunk_buffer == NULL) {
        audio_capture_task_stop(task);
        return ESP_ERR_NO_MEM;
    }

    result = pcm_ring_buffer_init(&task->ring_buffer, task->ring_storage, config->ring_capacity_samples);
    if (result != ESP_OK) {
        audio_capture_task_stop(task);
        return result;
    }

    task->mutex = xSemaphoreCreateMutex();
    if (task->mutex == NULL) {
        audio_capture_task_stop(task);
        return ESP_ERR_NO_MEM;
    }

    capture_config.sample_rate_hz = config->sample_rate_hz;
    capture_config.dma_frame_count = config->dma_frame_count;
    result = audio_capture_init(&task->capture, &capture_config);
    if (result != ESP_OK) {
        audio_capture_task_stop(task);
        return result;
    }

    task->chunk_capacity_samples = config->chunk_samples;
    task->running = true;
    created = xTaskCreatePinnedToCore(
        audio_capture_task_entry,
        "audio_capture",
        config->task_stack_size,
        task,
        config->task_priority,
        &task->task_handle,
        config->task_core_id);
    if (created != pdPASS) {
        audio_capture_task_stop(task);
        return ESP_ERR_NO_MEM;
    }

    ESP_LOGI(
        TAG,
        "Audio capture task started with %lu-sample ring and %lu-sample chunk reads",
        (unsigned long) config->ring_capacity_samples,
        (unsigned long) config->chunk_samples);
    return ESP_OK;
}

void audio_capture_task_stop(audio_capture_task_t *task)
{
    if (task == NULL) {
        return;
    }

    task->running = false;

    while (task->task_handle != NULL) {
        vTaskDelay(pdMS_TO_TICKS(10));
    }

    audio_capture_deinit(&task->capture);

    if (task->mutex != NULL) {
        vSemaphoreDelete(task->mutex);
    }

    free(task->chunk_buffer);
    free(task->ring_storage);
    audio_capture_task_reset(task);
}

size_t audio_capture_task_available_samples(audio_capture_task_t *task)
{
    size_t available = 0;

    if (task == NULL || task->mutex == NULL) {
        return 0;
    }

    if (xSemaphoreTake(task->mutex, portMAX_DELAY) == pdTRUE) {
        available = pcm_ring_buffer_size(&task->ring_buffer);
        xSemaphoreGive(task->mutex);
    }

    return available;
}

size_t audio_capture_task_snapshot_latest(audio_capture_task_t *task, int16_t *destination, size_t sample_count)
{
    size_t copied = 0;

    if (task == NULL || destination == NULL || task->mutex == NULL) {
        return 0;
    }

    if (xSemaphoreTake(task->mutex, portMAX_DELAY) == pdTRUE) {
        copied = pcm_ring_buffer_copy_latest(&task->ring_buffer, destination, sample_count);
        xSemaphoreGive(task->mutex);
    }

    return copied;
}

uint64_t audio_capture_task_total_samples(audio_capture_task_t *task)
{
    uint64_t total_samples = 0;

    if (task == NULL || task->mutex == NULL) {
        return 0;
    }

    if (xSemaphoreTake(task->mutex, portMAX_DELAY) == pdTRUE) {
        total_samples = task->total_samples_captured;
        xSemaphoreGive(task->mutex);
    }

    return total_samples;
}

bool audio_capture_task_is_running(audio_capture_task_t *task)
{
    return task != NULL && task->running;
}
