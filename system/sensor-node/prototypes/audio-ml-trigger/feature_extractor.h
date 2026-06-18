#ifndef AUDIO_ML_TRIGGER_FEATURE_EXTRACTOR_H
#define AUDIO_ML_TRIGGER_FEATURE_EXTRACTOR_H

#include <stddef.h>
#include <stdint.h>

#include "esp_err.h"

#define FEATURE_EXTRACTOR_SAMPLE_RATE_HZ 16000
#define FEATURE_EXTRACTOR_CLIP_DURATION_SECONDS 1
#define FEATURE_EXTRACTOR_INPUT_SAMPLES 16000
#define FEATURE_EXTRACTOR_FRAME_LENGTH 400
#define FEATURE_EXTRACTOR_FRAME_STEP 160
#define FEATURE_EXTRACTOR_FRAME_COUNT 98
#define FEATURE_EXTRACTOR_FFT_LENGTH 512
#define FEATURE_EXTRACTOR_SPECTROGRAM_BINS 257
#define FEATURE_EXTRACTOR_NUM_MEL_BINS 32
#define FEATURE_EXTRACTOR_LOG_EPSILON 1e-6f

typedef struct {
    float raw_log_mel[FEATURE_EXTRACTOR_FRAME_COUNT][FEATURE_EXTRACTOR_NUM_MEL_BINS];
    float normalized_log_mel[FEATURE_EXTRACTOR_FRAME_COUNT][FEATURE_EXTRACTOR_NUM_MEL_BINS];
    float mean;
    float std;
} feature_extractor_result_t;

esp_err_t feature_extractor_run(
    const int16_t *pcm,
    size_t sample_count,
    feature_extractor_result_t *result);

#endif  /* AUDIO_ML_TRIGGER_FEATURE_EXTRACTOR_H */
