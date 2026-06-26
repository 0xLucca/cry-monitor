#include <math.h>
#include <stdio.h>
#include <string.h>

#include "esp_check.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#include "audio_filter.h"
#include "feature_extractor.h"
#include "generated/filter_experiment_assets.h"
#include "mic_capture.h"
#include "model_runner.h"

namespace {

const char *TAG = "audio_filter_exp";

constexpr float kPcmScale = 32768.0f;
constexpr size_t kTrimmedClipSamples =
    FILTER_EXPERIMENT_SAMPLE_RATE_HZ * FILTER_EXPERIMENT_TRIMMED_DURATION_SECONDS;
constexpr size_t kCenterWindowStart =
    (kTrimmedClipSamples - FEATURE_EXTRACTOR_INPUT_SAMPLES) / 2;
constexpr size_t kCaptureChunkSamples = 1024;
constexpr size_t kConditioningScratchSamples =
    kTrimmedClipSamples + 2 * FILTER_EXPERIMENT_CONDITIONING_PAD_LENGTH;
constexpr size_t kLiveCaptureDelayMs = 5000;
constexpr size_t kLiveCaptureRepeatMs = 15000;

typedef struct {
    float mae;
    float rmse;
    float cosine_similarity;
} similarity_metrics_t;

typedef struct {
    float mae;
    float rmse;
    float max_abs;
    float cosine_similarity;
} pcm_similarity_metrics_t;

static int16_t *s_reference_center_window = nullptr;
static int16_t *s_raw_center_window = nullptr;
static int16_t *s_conditioned_center_window = nullptr;
static int16_t *s_live_capture_pcm = nullptr;
static float *s_conditioning_scratch = nullptr;
static int16_t s_capture_chunk[kCaptureChunkSamples];
static feature_extractor_result_t s_reference_features = {};
static feature_extractor_result_t s_expected_conditioned_features = {};
static feature_extractor_result_t s_candidate_features = {};
static int8_t s_quantized_input[MODEL_RUNNER_INPUT_ROWS][MODEL_RUNNER_INPUT_COLS] = {};
static mic_capture_t s_capture = {};

static void *allocate_buffer(size_t size_bytes, uint32_t caps, const char *name)
{
    void *buffer = heap_caps_malloc(size_bytes, caps);
    ESP_LOGI(
        TAG,
        "allocate_buffer name=%s size=%u caps=0x%08x ptr=%p internal_free=%u spiram_free=%u",
        name,
        (unsigned) size_bytes,
        (unsigned) caps,
        buffer,
        (unsigned) heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT),
        (unsigned) heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
    return buffer;
}

static void copy_center_window(const int16_t *input_pcm, int16_t *output_pcm)
{
    memcpy(
        output_pcm,
        &input_pcm[kCenterWindowStart],
        FEATURE_EXTRACTOR_INPUT_SAMPLES * sizeof(output_pcm[0]));
}

static int8_t quantize_value(float value, float scale, int zero_point)
{
    float shifted = (value / scale) + (float) zero_point;
    long rounded = lroundf(shifted);

    if (rounded > 127) {
        rounded = 127;
    } else if (rounded < -128) {
        rounded = -128;
    }

    return (int8_t) rounded;
}

static void quantize_features(
    const feature_extractor_result_t *features,
    model_runner_quantization_t input_quantization)
{
    for (int frame_index = 0; frame_index < MODEL_RUNNER_INPUT_ROWS; ++frame_index) {
        for (int mel_index = 0; mel_index < MODEL_RUNNER_INPUT_COLS; ++mel_index) {
            s_quantized_input[frame_index][mel_index] = quantize_value(
                features->normalized_log_mel[frame_index][mel_index],
                input_quantization.scale,
                input_quantization.zero_point);
        }
    }
}

static similarity_metrics_t compute_feature_similarity(
    const feature_extractor_result_t *reference_features,
    const feature_extractor_result_t *candidate_features)
{
    similarity_metrics_t metrics = {};
    double absolute_sum = 0.0;
    double squared_sum = 0.0;
    double dot_sum = 0.0;
    double reference_norm = 0.0;
    double candidate_norm = 0.0;

    for (int frame_index = 0; frame_index < MODEL_RUNNER_INPUT_ROWS; ++frame_index) {
        for (int mel_index = 0; mel_index < MODEL_RUNNER_INPUT_COLS; ++mel_index) {
            double reference_value = reference_features->normalized_log_mel[frame_index][mel_index];
            double candidate_value = candidate_features->normalized_log_mel[frame_index][mel_index];
            double diff = candidate_value - reference_value;

            absolute_sum += fabs(diff);
            squared_sum += diff * diff;
            dot_sum += reference_value * candidate_value;
            reference_norm += reference_value * reference_value;
            candidate_norm += candidate_value * candidate_value;
        }
    }

    metrics.mae = (float) (absolute_sum / (double) MODEL_RUNNER_INPUT_ELEMENT_COUNT);
    metrics.rmse = (float) sqrt(squared_sum / (double) MODEL_RUNNER_INPUT_ELEMENT_COUNT);
    if (reference_norm > 0.0 && candidate_norm > 0.0) {
        metrics.cosine_similarity =
            (float) (dot_sum / (sqrt(reference_norm) * sqrt(candidate_norm)));
    }

    return metrics;
}

static pcm_similarity_metrics_t compute_pcm_similarity(
    const int16_t *reference_pcm,
    const int16_t *candidate_pcm,
    size_t sample_count)
{
    pcm_similarity_metrics_t metrics = {};
    double absolute_sum = 0.0;
    double squared_sum = 0.0;
    double dot_sum = 0.0;
    double reference_norm = 0.0;
    double candidate_norm = 0.0;

    for (size_t index = 0; index < sample_count; ++index) {
        double reference_value = (double) reference_pcm[index] / (double) kPcmScale;
        double candidate_value = (double) candidate_pcm[index] / (double) kPcmScale;
        double diff = candidate_value - reference_value;
        double abs_diff = fabs(diff);

        absolute_sum += abs_diff;
        squared_sum += diff * diff;
        dot_sum += reference_value * candidate_value;
        reference_norm += reference_value * reference_value;
        candidate_norm += candidate_value * candidate_value;
        if ((float) abs_diff > metrics.max_abs) {
            metrics.max_abs = (float) abs_diff;
        }
    }

    metrics.mae = (float) (absolute_sum / (double) sample_count);
    metrics.rmse = (float) sqrt(squared_sum / (double) sample_count);
    if (reference_norm > 0.0 && candidate_norm > 0.0) {
        metrics.cosine_similarity =
            (float) (dot_sum / (sqrt(reference_norm) * sqrt(candidate_norm)));
    }

    return metrics;
}

static esp_err_t evaluate_window(
    const int16_t *window_pcm,
    model_runner_quantization_t input_quantization,
    feature_extractor_result_t *features,
    model_runner_result_t *inference_result)
{
    ESP_RETURN_ON_ERROR(
        feature_extractor_run(window_pcm, FEATURE_EXTRACTOR_INPUT_SAMPLES, features),
        TAG,
        "feature_extractor_run failed");

    quantize_features(features, input_quantization);
    return model_runner_run(
        &s_quantized_input[0][0],
        MODEL_RUNNER_INPUT_ELEMENT_COUNT,
        inference_result);
}

static void print_window_result(
    const char *prefix,
    const char *name,
    const feature_extractor_result_t *similarity_reference,
    const feature_extractor_result_t *features,
    const model_runner_result_t *inference_result)
{
    similarity_metrics_t similarity = compute_feature_similarity(similarity_reference, features);

    printf(
        "%s name=%s feature_mae=%.6f feature_rmse=%.6f feature_cosine=%.6f "
        "score=%.6f trigger=%d mean=%.6f std=%.6f duration_us=%lld\n",
        prefix,
        name,
        similarity.mae,
        similarity.rmse,
        similarity.cosine_similarity,
        inference_result->output_score,
        inference_result->trigger ? 1 : 0,
        features->mean,
        features->std,
        (long long) inference_result->duration_us);
}

static void print_conditioning_metrics(
    const char *prefix,
    const char *name,
    const audio_conditioning_metrics_t *metrics)
{
    printf(
        "%s name=%s input_rms=%.6f filtered_rms=%.6f output_rms=%.6f output_peak=%.6f gain_db=%.6f\n",
        prefix,
        name,
        metrics->input_rms,
        metrics->filtered_rms,
        metrics->output_rms,
        metrics->output_peak,
        metrics->applied_gain_db);
}

static void print_python_match_result(
    const feature_extractor_result_t *python_features,
    const model_runner_result_t *python_inference,
    const int16_t *python_window_pcm,
    const feature_extractor_result_t *firmware_features,
    const model_runner_result_t *firmware_inference,
    const int16_t *firmware_window_pcm)
{
    similarity_metrics_t feature_similarity =
        compute_feature_similarity(python_features, firmware_features);
    pcm_similarity_metrics_t pcm_similarity =
        compute_pcm_similarity(python_window_pcm, firmware_window_pcm, FEATURE_EXTRACTOR_INPUT_SAMPLES);

    printf(
        "PYTHON_MATCH_RESULT name=firmware_vs_python pcm_mae=%.6f pcm_rmse=%.6f pcm_max_abs=%.6f "
        "pcm_cosine=%.6f feature_mae=%.6f feature_rmse=%.6f feature_cosine=%.6f "
        "score_python=%.6f score_firmware=%.6f score_abs_delta=%.6f trigger_match=%d\n",
        pcm_similarity.mae,
        pcm_similarity.rmse,
        pcm_similarity.max_abs,
        pcm_similarity.cosine_similarity,
        feature_similarity.mae,
        feature_similarity.rmse,
        feature_similarity.cosine_similarity,
        python_inference->output_score,
        firmware_inference->output_score,
        fabsf(firmware_inference->output_score - python_inference->output_score),
        firmware_inference->trigger == python_inference->trigger ? 1 : 0);
}

static esp_err_t allocate_runtime_buffers(void)
{
    s_reference_center_window = (int16_t *) allocate_buffer(
        FEATURE_EXTRACTOR_INPUT_SAMPLES * sizeof(int16_t),
        MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT,
        "reference_center_window");
    s_raw_center_window = (int16_t *) allocate_buffer(
        FEATURE_EXTRACTOR_INPUT_SAMPLES * sizeof(int16_t),
        MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT,
        "raw_center_window");
    s_conditioned_center_window = (int16_t *) allocate_buffer(
        FEATURE_EXTRACTOR_INPUT_SAMPLES * sizeof(int16_t),
        MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT,
        "conditioned_center_window");
    s_live_capture_pcm = (int16_t *) allocate_buffer(
        kTrimmedClipSamples * sizeof(int16_t),
        MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT,
        "live_capture_pcm");
    s_conditioning_scratch = (float *) allocate_buffer(
        kConditioningScratchSamples * sizeof(float),
        MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT,
        "conditioning_scratch");

    if (s_reference_center_window == nullptr || s_raw_center_window == nullptr ||
        s_conditioned_center_window == nullptr || s_live_capture_pcm == nullptr ||
        s_conditioning_scratch == nullptr) {
        return ESP_ERR_NO_MEM;
    }

    return ESP_OK;
}

static esp_err_t capture_live_clip(int16_t *output_pcm)
{
    size_t samples_captured = 0;

    while (samples_captured < kTrimmedClipSamples) {
        size_t chunk_samples = 0;

        ESP_RETURN_ON_ERROR(
            mic_capture_read(
                &s_capture,
                s_capture_chunk,
                kCaptureChunkSamples,
                &chunk_samples,
                portMAX_DELAY),
            TAG,
            "mic_capture_read failed");

        size_t copy_count = chunk_samples;
        if (copy_count > kTrimmedClipSamples - samples_captured) {
            copy_count = kTrimmedClipSamples - samples_captured;
        }

        memcpy(
            &output_pcm[samples_captured],
            s_capture_chunk,
            copy_count * sizeof(output_pcm[0]));
        samples_captured += copy_count;
    }

    return ESP_OK;
}

static void run_fixture_sequence(model_runner_quantization_t input_quantization)
{
    model_runner_result_t reference_result = {};
    model_runner_result_t raw_result = {};
    model_runner_result_t python_result = {};
    model_runner_result_t firmware_result = {};
    audio_conditioning_metrics_t conditioning_metrics = {};

    copy_center_window(g_original_trimmed_3s_pcm, s_reference_center_window);
    ESP_ERROR_CHECK(
        evaluate_window(
            s_reference_center_window,
            input_quantization,
            &s_reference_features,
            &reference_result));
    printf(
        "REFERENCE_RESULT name=original_trimmed_center_1s score=%.6f trigger=%d mean=%.6f std=%.6f duration_us=%lld\n",
        reference_result.output_score,
        reference_result.trigger ? 1 : 0,
        s_reference_features.mean,
        s_reference_features.std,
        (long long) reference_result.duration_us);

    copy_center_window(g_recorded_capture_trimmed_3s_pcm, s_raw_center_window);
    ESP_ERROR_CHECK(
        evaluate_window(
            s_raw_center_window,
            input_quantization,
            &s_candidate_features,
            &raw_result));
    print_window_result(
        "FIXTURE_RESULT",
        "recorded_raw",
        &s_reference_features,
        &s_candidate_features,
        &raw_result);

    ESP_ERROR_CHECK(
        evaluate_window(
            g_expected_conditioned_center_1s_pcm,
            input_quantization,
            &s_expected_conditioned_features,
            &python_result));
    print_window_result(
        "FIXTURE_RESULT",
        "python_conditioned_expected",
        &s_reference_features,
        &s_expected_conditioned_features,
        &python_result);

    ESP_ERROR_CHECK(
        audio_conditioning_apply_center_window(
            g_recorded_capture_trimmed_3s_pcm,
            kTrimmedClipSamples,
            kCenterWindowStart,
            FEATURE_EXTRACTOR_INPUT_SAMPLES,
            &g_audio_conditioning_general,
            s_conditioning_scratch,
            kConditioningScratchSamples,
            s_conditioned_center_window,
            &conditioning_metrics));
    print_conditioning_metrics(
        "CONDITIONING_RESULT",
        "fixture_firmware_conditioning",
        &conditioning_metrics);

    ESP_ERROR_CHECK(
        evaluate_window(
            s_conditioned_center_window,
            input_quantization,
            &s_candidate_features,
            &firmware_result));
    print_window_result(
        "FIXTURE_RESULT",
        "firmware_conditioned_general",
        &s_reference_features,
        &s_candidate_features,
        &firmware_result);
    print_python_match_result(
        &s_expected_conditioned_features,
        &python_result,
        g_expected_conditioned_center_1s_pcm,
        &s_candidate_features,
        &firmware_result,
        s_conditioned_center_window);
}

static void run_live_capture_sequence(
    uint32_t sequence,
    model_runner_quantization_t input_quantization)
{
    model_runner_result_t raw_result = {};
    model_runner_result_t conditioned_result = {};
    audio_conditioning_metrics_t conditioning_metrics = {};

    ESP_LOGI(
        TAG,
        "Live capture %u starting: capture total=3s, evaluate center 1s, raw vs conditioned",
        (unsigned) sequence);
    printf("LIVE_CAPTURE_BEGIN sequence=%u\n", (unsigned) sequence);

    ESP_ERROR_CHECK(capture_live_clip(s_live_capture_pcm));
    copy_center_window(s_live_capture_pcm, s_raw_center_window);
    ESP_ERROR_CHECK(
        evaluate_window(
            s_raw_center_window,
            input_quantization,
            &s_candidate_features,
            &raw_result));
    print_window_result(
        "LIVE_FILTER_RESULT",
        "live_raw",
        &s_reference_features,
        &s_candidate_features,
        &raw_result);

    ESP_ERROR_CHECK(
        audio_conditioning_apply_center_window(
            s_live_capture_pcm,
            kTrimmedClipSamples,
            kCenterWindowStart,
            FEATURE_EXTRACTOR_INPUT_SAMPLES,
            &g_audio_conditioning_general,
            s_conditioning_scratch,
            kConditioningScratchSamples,
            s_conditioned_center_window,
            &conditioning_metrics));
    print_conditioning_metrics(
        "LIVE_CONDITIONING_RESULT",
        "live_firmware_conditioning",
        &conditioning_metrics);

    ESP_ERROR_CHECK(
        evaluate_window(
            s_conditioned_center_window,
            input_quantization,
            &s_candidate_features,
            &conditioned_result));
    print_window_result(
        "LIVE_FILTER_RESULT",
        "live_conditioned_general",
        &s_reference_features,
        &s_candidate_features,
        &conditioned_result);
    printf("LIVE_CAPTURE_DONE sequence=%u\n", (unsigned) sequence);
}

}  // namespace

extern "C" void app_main(void)
{
    model_runner_quantization_t input_quantization = {};
    mic_capture_config_t capture_config = {
        .sample_rate_hz = FILTER_EXPERIMENT_SAMPLE_RATE_HZ,
        .dma_frame_count = 256,
    };
    uint32_t live_sequence = 0;

    setvbuf(stdout, NULL, _IONBF, 0);
    ESP_ERROR_CHECK(allocate_runtime_buffers());

    ESP_LOGI(TAG, "Starting audio filter experiment");
    ESP_LOGI(
        TAG,
        "Reference source=%s recorded_source=%s sample_rate=%d trimmed_seconds=%d center_window_start=%u",
        FILTER_EXPERIMENT_REFERENCE_SOURCE_NAME,
        FILTER_EXPERIMENT_RECORDED_SOURCE_NAME,
        FILTER_EXPERIMENT_SAMPLE_RATE_HZ,
        FILTER_EXPERIMENT_TRIMMED_DURATION_SECONDS,
        (unsigned) kCenterWindowStart);
    ESP_LOGI(
        TAG,
        "Conditioning config: lowpass=%dHz target_rms=%.3f max_gain_db=%.1f target_peak=%.2f pad=%u",
        FILTER_EXPERIMENT_CONDITIONING_LOWPASS_HZ,
        FILTER_EXPERIMENT_CONDITIONING_TARGET_RMS,
        FILTER_EXPERIMENT_CONDITIONING_MAX_GAIN_DB,
        FILTER_EXPERIMENT_CONDITIONING_TARGET_PEAK,
        (unsigned) FILTER_EXPERIMENT_CONDITIONING_PAD_LENGTH);

    ESP_ERROR_CHECK(model_runner_init());
    input_quantization = model_runner_input_quantization();

    run_fixture_sequence(input_quantization);

    printf("FILTER_EXPERIMENT_DONE\n");
    ESP_ERROR_CHECK(mic_capture_init(&s_capture, &capture_config));
    ESP_LOGI(
        TAG,
        "Live microphone capture enabled: first capture in %u ms, repeating every %u ms",
        (unsigned) kLiveCaptureDelayMs,
        (unsigned) kLiveCaptureRepeatMs);

    while (true) {
        vTaskDelay(pdMS_TO_TICKS(live_sequence == 0 ? kLiveCaptureDelayMs : kLiveCaptureRepeatMs));
        ++live_sequence;
        run_live_capture_sequence(live_sequence, input_quantization);
    }
}
