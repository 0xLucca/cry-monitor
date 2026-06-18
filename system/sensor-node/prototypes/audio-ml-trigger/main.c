#include <stdio.h>

#include "esp_check.h"
#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#include "feature_extractor.h"
#include "generated/frontend_fixture.h"

static const char *TAG = "audio_ml_trigger";
static feature_extractor_result_t feature_result;

static void print_matrix_block(
    const char *block_name,
    const float matrix[FEATURE_EXTRACTOR_FRAME_COUNT][FEATURE_EXTRACTOR_NUM_MEL_BINS])
{
    printf("%s_BEGIN rows=%d cols=%d\n",
        block_name,
        FEATURE_EXTRACTOR_FRAME_COUNT,
        FEATURE_EXTRACTOR_NUM_MEL_BINS);

    for (int frame_index = 0; frame_index < FEATURE_EXTRACTOR_FRAME_COUNT; ++frame_index) {
        printf("FRAME %d", frame_index);
        for (int mel_index = 0; mel_index < FEATURE_EXTRACTOR_NUM_MEL_BINS; ++mel_index) {
            printf("%s%.8f", mel_index == 0 ? "," : ",", matrix[frame_index][mel_index]);
        }
        printf("\n");

        if ((frame_index % 4) == 3) {
            vTaskDelay(1);
        }
    }

    printf("%s_END\n", block_name);
}

void app_main(void)
{
    ESP_LOGI(TAG, "Starting audio frontend prototype for the ESP32 trigger model");
    ESP_LOGI(
        TAG,
        "Expected model input: frames=%d mel_bins=%d channels=1 threshold=0.15 architecture=tiny_cnn",
        FEATURE_EXTRACTOR_FRAME_COUNT,
        FEATURE_EXTRACTOR_NUM_MEL_BINS);

    ESP_ERROR_CHECK(
        feature_extractor_run(
            g_frontend_fixture_pcm,
            FEATURE_EXTRACTOR_INPUT_SAMPLES,
            &feature_result));

    printf(
        "FRONTEND_METADATA sample_rate_hz=%d input_samples=%d frame_length=%d frame_step=%d fft_length=%d "
        "spectrogram_bins=%d num_mel_bins=%d lower_hz=80 upper_hz=7600 tensor_shape=%dx%dx1 architecture=tiny_cnn "
        "recommended_threshold=0.15\n",
        FEATURE_EXTRACTOR_SAMPLE_RATE_HZ,
        FEATURE_EXTRACTOR_INPUT_SAMPLES,
        FEATURE_EXTRACTOR_FRAME_LENGTH,
        FEATURE_EXTRACTOR_FRAME_STEP,
        FEATURE_EXTRACTOR_FFT_LENGTH,
        FEATURE_EXTRACTOR_SPECTROGRAM_BINS,
        FEATURE_EXTRACTOR_NUM_MEL_BINS,
        FEATURE_EXTRACTOR_FRAME_COUNT,
        FEATURE_EXTRACTOR_NUM_MEL_BINS);
    printf("FRONTEND_STATS mean=%.8f std=%.8f\n", feature_result.mean, feature_result.std);
    print_matrix_block("FRONTEND_RAW_LOG_MEL", feature_result.raw_log_mel);
    print_matrix_block("FRONTEND_NORMALIZED_LOG_MEL", feature_result.normalized_log_mel);
    printf("FRONTEND_DONE\n");

    ESP_LOGI(TAG, "Frontend feature extraction finished");

    while (1) {
        vTaskDelay(pdMS_TO_TICKS(1000));
    }
}
