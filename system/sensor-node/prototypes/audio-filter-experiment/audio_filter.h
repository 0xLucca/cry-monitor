#ifndef AUDIO_FILTER_EXPERIMENT_AUDIO_FILTER_H
#define AUDIO_FILTER_EXPERIMENT_AUDIO_FILTER_H

#include <stddef.h>
#include <stdint.h>

#include "esp_err.h"

typedef struct {
    float b0;
    float b1;
    float b2;
    float a1;
    float a2;
    float zi1;
    float zi2;
} audio_filter_sos_stage_t;

typedef struct {
    const char *name;
    const audio_filter_sos_stage_t *lowpass_stages;
    size_t lowpass_stage_count;
    size_t pad_length;
    float target_rms;
    float target_peak;
    float max_gain_db;
} audio_conditioning_config_t;

typedef struct {
    float input_rms;
    float filtered_rms;
    float output_rms;
    float output_peak;
    float applied_gain_db;
} audio_conditioning_metrics_t;

extern const audio_conditioning_config_t g_audio_conditioning_general;

esp_err_t audio_conditioning_apply_center_window(
    const int16_t *input_pcm,
    size_t input_sample_count,
    size_t center_window_start,
    size_t center_window_length,
    const audio_conditioning_config_t *config,
    float *scratch_buffer,
    size_t scratch_buffer_length,
    int16_t *output_pcm,
    audio_conditioning_metrics_t *metrics);

#endif  /* AUDIO_FILTER_EXPERIMENT_AUDIO_FILTER_H */
