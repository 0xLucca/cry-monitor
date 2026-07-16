#ifndef AUDIO_ML_V3_LIVE_TRIGGER_WIFI_MODEL_RUNNER_H
#define AUDIO_ML_V3_LIVE_TRIGGER_WIFI_MODEL_RUNNER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "esp_err.h"

#define MODEL_RUNNER_INPUT_ROWS 98
#define MODEL_RUNNER_INPUT_COLS 32
#define MODEL_RUNNER_INPUT_CHANNELS 1
#define MODEL_RUNNER_INPUT_ELEMENT_COUNT (MODEL_RUNNER_INPUT_ROWS * MODEL_RUNNER_INPUT_COLS)
#define MODEL_RUNNER_RECOMMENDED_THRESHOLD 0.475f
#define MODEL_RUNNER_FALLBACK_THRESHOLD 0.50f

typedef struct {
    float scale;
    int zero_point;
} model_runner_quantization_t;

typedef struct {
    int8_t output_quantized;
    float output_score;
    bool trigger;
    int64_t duration_us;
} model_runner_result_t;

esp_err_t model_runner_init(void);
esp_err_t model_runner_run(
    const int8_t *input_tensor,
    size_t input_element_count,
    model_runner_result_t *result);
model_runner_quantization_t model_runner_input_quantization(void);
model_runner_quantization_t model_runner_output_quantization(void);
size_t model_runner_tensor_arena_size(void);
size_t model_runner_model_size(void);

#endif  /* AUDIO_ML_V3_LIVE_TRIGGER_WIFI_MODEL_RUNNER_H */
