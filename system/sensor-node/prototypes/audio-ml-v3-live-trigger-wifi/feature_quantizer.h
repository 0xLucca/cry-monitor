#ifndef AUDIO_ML_V3_LIVE_TRIGGER_WIFI_FEATURE_QUANTIZER_H
#define AUDIO_ML_V3_LIVE_TRIGGER_WIFI_FEATURE_QUANTIZER_H

#include <stddef.h>
#include <stdint.h>

#include "esp_err.h"

#ifdef __cplusplus
extern "C" {
#endif

#define FEATURE_QUANTIZER_SAMPLE_RATE_HZ 16000
#define FEATURE_QUANTIZER_INPUT_SAMPLES 16000
#define FEATURE_QUANTIZER_FRAME_LENGTH 400
#define FEATURE_QUANTIZER_FRAME_STEP 160
#define FEATURE_QUANTIZER_FRAME_COUNT 98
#define FEATURE_QUANTIZER_FFT_LENGTH 512
#define FEATURE_QUANTIZER_SPECTROGRAM_BINS 257
#define FEATURE_QUANTIZER_NUM_MEL_BINS 32
#define FEATURE_QUANTIZER_LOG_EPSILON 1e-6f

typedef struct {
    float pcm_mean;
    float mean;
    float std;
    int64_t duration_us;
} feature_quantizer_stats_t;

esp_err_t feature_quantizer_run(
    const int16_t *pcm,
    size_t sample_count,
    float input_scale,
    int input_zero_point,
    int8_t output_tensor[FEATURE_QUANTIZER_FRAME_COUNT][FEATURE_QUANTIZER_NUM_MEL_BINS],
    feature_quantizer_stats_t *stats);

#ifdef __cplusplus
}
#endif

#endif  /* AUDIO_ML_V3_LIVE_TRIGGER_WIFI_FEATURE_QUANTIZER_H */
