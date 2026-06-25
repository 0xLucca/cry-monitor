#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "esp_check.h"
#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#include "model_runner.h"

namespace {

constexpr size_t kLineBufferSize = 512;
constexpr size_t kSampleIdSize = 64;

const char *TAG = "audio_ml_infer";

static int8_t s_input_rows[MODEL_RUNNER_INPUT_ROWS][MODEL_RUNNER_INPUT_COLS];

static const char *next_non_empty_line(char *line, size_t line_size)
{
    size_t length = 0;

    if (line == nullptr || line_size < 2) {
        return nullptr;
    }

    while (true) {
        int ch = getchar();

        if (ch == EOF) {
            vTaskDelay(pdMS_TO_TICKS(10));
            continue;
        }

        if (ch == '\r') {
            continue;
        }

        if (ch == '\n') {
            if (length == 0) {
                continue;
            }

            line[length] = '\0';
            return line;
        }

        if (length + 1 < line_size) {
            line[length++] = (char) ch;
        }
    }
}

static bool parse_sample_id(const char *line, char *sample_id, size_t sample_id_size)
{
    static const char *prefix = "INFER sample_id=";
    const char *value = nullptr;
    size_t length = 0;

    if (strncmp(line, prefix, strlen(prefix)) != 0) {
        return false;
    }

    value = line + strlen(prefix);
    length = strcspn(value, " \t");
    if (length == 0 || length >= sample_id_size) {
        return false;
    }

    memcpy(sample_id, value, length);
    sample_id[length] = '\0';
    return true;
}

static bool parse_int8_value(const char *cursor, char **end_ptr, int8_t *value)
{
    long parsed = 0;

    if (cursor == nullptr || end_ptr == nullptr || value == nullptr) {
        return false;
    }

    parsed = strtol(cursor, end_ptr, 10);
    if (*end_ptr == cursor || parsed < -128 || parsed > 127) {
        return false;
    }

    *value = (int8_t) parsed;
    return true;
}

static bool parse_row_line(
    const char *line,
    int expected_row_index,
    int8_t output_row[MODEL_RUNNER_INPUT_COLS])
{
    const char *cursor = line;
    char *end = nullptr;
    long row_index = 0;

    if (strncmp(cursor, "ROW ", 4) == 0) {
        cursor += 4;
    }
    row_index = strtol(cursor, &end, 10);
    if (end == cursor || row_index != expected_row_index || *end != ',') {
        return false;
    }

    cursor = end + 1;
    for (int col_index = 0; col_index < MODEL_RUNNER_INPUT_COLS; ++col_index) {
        if (!parse_int8_value(cursor, &end, &output_row[col_index])) {
            return false;
        }

        if (col_index == MODEL_RUNNER_INPUT_COLS - 1) {
            if (*end != '\0') {
                return false;
            }
            continue;
        }

        if (*end != ',') {
            return false;
        }

        cursor = end + 1;
    }

    return true;
}

static void print_ready_banner(void)
{
    model_runner_quantization_t input_quant = model_runner_input_quantization();
    model_runner_quantization_t output_quant = model_runner_output_quantization();

    printf(
        "MODEL_READY input_rows=%d input_cols=%d input_channels=%d input_scale=%.9f input_zero_point=%d "
        "output_scale=%.9f output_zero_point=%d threshold=%.2f fallback_threshold=%.2f model_bytes=%u "
        "tensor_arena_bytes=%u architecture=tiny_cnn labels=non_cry,cry\n",
        MODEL_RUNNER_INPUT_ROWS,
        MODEL_RUNNER_INPUT_COLS,
        MODEL_RUNNER_INPUT_CHANNELS,
        input_quant.scale,
        input_quant.zero_point,
        output_quant.scale,
        output_quant.zero_point,
        MODEL_RUNNER_RECOMMENDED_THRESHOLD,
        MODEL_RUNNER_FALLBACK_THRESHOLD,
        (unsigned) model_runner_model_size(),
        (unsigned) model_runner_tensor_arena_size());
    fflush(stdout);
}

static void print_error(const char *sample_id, const char *reason)
{
    printf("MODEL_ERROR sample_id=%s reason=%s\n", sample_id != nullptr ? sample_id : "unknown", reason);
    fflush(stdout);
}

static void print_row_error(const char *sample_id, const char *reason, int row_index, const char *line)
{
    printf(
        "MODEL_ERROR sample_id=%s reason=%s row_index=%d line=%s\n",
        sample_id != nullptr ? sample_id : "unknown",
        reason,
        row_index,
        line != nullptr ? line : "");
    fflush(stdout);
}

static void handle_infer_request(const char *sample_id)
{
    char line[kLineBufferSize];
    model_runner_result_t result{};

    printf("MODEL_INPUT_READY sample_id=%s\n", sample_id);
    fflush(stdout);

    for (int row_index = 0; row_index < MODEL_RUNNER_INPUT_ROWS; ++row_index) {
        next_non_empty_line(line, sizeof(line));
        if (!parse_row_line(line, row_index, s_input_rows[row_index])) {
            print_row_error(sample_id, "invalid_row_payload", row_index, line);
            return;
        }
    }

    next_non_empty_line(line, sizeof(line));
    if (strcmp(line, "END") != 0) {
        print_error(sample_id, "missing_end_marker");
        return;
    }

    if (model_runner_run(&s_input_rows[0][0], MODEL_RUNNER_INPUT_ELEMENT_COUNT, &result) != ESP_OK) {
        print_error(sample_id, "inference_failed");
        return;
    }

    printf(
        "MODEL_RESULT sample_id=%s output_int8=%d output_score=%.8f predicted_label=%s trigger=%d "
        "duration_ms=%.3f threshold=%.2f\n",
        sample_id,
        (int) result.output_quantized,
        result.output_score,
        result.trigger ? "cry" : "non_cry",
        result.trigger ? 1 : 0,
        (float) result.duration_us / 1000.0f,
        MODEL_RUNNER_RECOMMENDED_THRESHOLD);
    fflush(stdout);
}

}  // namespace

extern "C" void app_main(void)
{
    char line[kLineBufferSize];
    char sample_id[kSampleIdSize];

    setvbuf(stdin, nullptr, _IONBF, 0);
    setvbuf(stdout, nullptr, _IONBF, 0);

    ESP_LOGI(TAG, "Starting serial inference prototype");
    ESP_ERROR_CHECK(model_runner_init());
    print_ready_banner();

    while (true) {
        next_non_empty_line(line, sizeof(line));

        if (strcmp(line, "PING") == 0) {
            printf("MODEL_PONG\n");
            fflush(stdout);
            continue;
        }

        if (parse_sample_id(line, sample_id, sizeof(sample_id))) {
            handle_infer_request(sample_id);
            continue;
        }

        if (strcmp(line, "HELP") == 0) {
            printf("MODEL_HELP commands=PING,INFER sample_id=<id>,ROW <index>,...,END\n");
            fflush(stdout);
            continue;
        }

        ESP_LOGW(TAG, "Ignoring unknown command: %s", line);
    }
}
