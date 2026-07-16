#include "model_runner.h"

#include <cstring>
#include <new>

#include "esp_log.h"
#include "esp_timer.h"

#include "generated/cry_trigger_model_data.h"

#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

namespace tflite {
TFLMRegistration Register_DEPTHWISE_CONV_2D_V3_REFERENCE();
}

namespace {

constexpr size_t kTensorArenaSize = 128 * 1024;
constexpr size_t kResolverOpCount = 5;

const char *TAG = "model_runner";

alignas(16) static uint8_t s_tensor_arena[kTensorArenaSize];
alignas(tflite::MicroInterpreter) static uint8_t s_interpreter_storage[sizeof(tflite::MicroInterpreter)];

static const tflite::Model *s_model = nullptr;
static tflite::MicroInterpreter *s_interpreter = nullptr;
static TfLiteTensor *s_input_tensor = nullptr;
static TfLiteTensor *s_output_tensor = nullptr;
static bool s_initialized = false;

}  // namespace

esp_err_t model_runner_init(void)
{
    if (s_initialized) {
        return ESP_OK;
    }

    static tflite::MicroMutableOpResolver<kResolverOpCount> resolver;
    if (resolver.AddConv2D() != kTfLiteOk ||
        resolver.AddDepthwiseConv2D(tflite::Register_DEPTHWISE_CONV_2D_V3_REFERENCE()) != kTfLiteOk ||
        resolver.AddMean() != kTfLiteOk || resolver.AddFullyConnected() != kTfLiteOk ||
        resolver.AddLogistic() != kTfLiteOk) {
        ESP_LOGE(TAG, "Failed to register one or more TFLite operators");
        return ESP_FAIL;
    }

    s_model = tflite::GetModel(g_cry_trigger_model);
    if (s_model == nullptr) {
        ESP_LOGE(TAG, "Failed to read TFLite model");
        return ESP_FAIL;
    }

    if (s_model->version() != TFLITE_SCHEMA_VERSION) {
        ESP_LOGE(
            TAG,
            "Model schema mismatch: expected %d got %d",
            TFLITE_SCHEMA_VERSION,
            s_model->version());
        return ESP_FAIL;
    }

    s_interpreter = new (s_interpreter_storage) tflite::MicroInterpreter(
        s_model,
        resolver,
        s_tensor_arena,
        kTensorArenaSize);

    if (s_interpreter->AllocateTensors() != kTfLiteOk) {
        ESP_LOGE(TAG, "AllocateTensors failed");
        return ESP_FAIL;
    }

    s_input_tensor = s_interpreter->input(0);
    s_output_tensor = s_interpreter->output(0);
    if (s_input_tensor == nullptr || s_output_tensor == nullptr) {
        ESP_LOGE(TAG, "Input/output tensors are missing");
        return ESP_FAIL;
    }

    if (s_input_tensor->type != kTfLiteInt8 || s_output_tensor->type != kTfLiteInt8) {
        ESP_LOGE(TAG, "Expected int8 model I/O");
        return ESP_FAIL;
    }

    if (s_input_tensor->bytes != MODEL_RUNNER_INPUT_ELEMENT_COUNT) {
        ESP_LOGE(
            TAG,
            "Unexpected input tensor bytes: expected=%d actual=%d",
            MODEL_RUNNER_INPUT_ELEMENT_COUNT,
            s_input_tensor->bytes);
        return ESP_FAIL;
    }

    s_initialized = true;
    ESP_LOGI(
        TAG,
        "Model ready: bytes=%u tensor_arena=%u input_scale=%.9f input_zero_point=%d output_scale=%.9f output_zero_point=%d",
        (unsigned) g_cry_trigger_model_len,
        (unsigned) kTensorArenaSize,
        s_input_tensor->params.scale,
        s_input_tensor->params.zero_point,
        s_output_tensor->params.scale,
        s_output_tensor->params.zero_point);
    return ESP_OK;
}

esp_err_t model_runner_run(
    const int8_t *input_tensor,
    size_t input_element_count,
    model_runner_result_t *result)
{
    int64_t start_time = 0;
    int8_t output_quantized = 0;

    if (input_tensor == nullptr || result == nullptr || input_element_count != MODEL_RUNNER_INPUT_ELEMENT_COUNT) {
        return ESP_ERR_INVALID_ARG;
    }

    if (!s_initialized) {
        esp_err_t init_result = model_runner_init();
        if (init_result != ESP_OK) {
            return init_result;
        }
    }

    memcpy(s_input_tensor->data.int8, input_tensor, MODEL_RUNNER_INPUT_ELEMENT_COUNT);
    start_time = esp_timer_get_time();
    if (s_interpreter->Invoke() != kTfLiteOk) {
        ESP_LOGE(TAG, "Interpreter invoke failed");
        return ESP_FAIL;
    }

    output_quantized = s_output_tensor->data.int8[0];
    result->output_quantized = output_quantized;
    result->output_score =
        ((float) output_quantized - (float) s_output_tensor->params.zero_point) * s_output_tensor->params.scale;
    result->trigger = result->output_score >= MODEL_RUNNER_RECOMMENDED_THRESHOLD;
    result->duration_us = esp_timer_get_time() - start_time;
    return ESP_OK;
}

model_runner_quantization_t model_runner_input_quantization(void)
{
    model_runner_quantization_t quantization{};

    if (s_input_tensor != nullptr) {
        quantization.scale = s_input_tensor->params.scale;
        quantization.zero_point = s_input_tensor->params.zero_point;
    }

    return quantization;
}

model_runner_quantization_t model_runner_output_quantization(void)
{
    model_runner_quantization_t quantization{};

    if (s_output_tensor != nullptr) {
        quantization.scale = s_output_tensor->params.scale;
        quantization.zero_point = s_output_tensor->params.zero_point;
    }

    return quantization;
}

size_t model_runner_tensor_arena_size(void)
{
    return kTensorArenaSize;
}

size_t model_runner_model_size(void)
{
    return g_cry_trigger_model_len;
}
