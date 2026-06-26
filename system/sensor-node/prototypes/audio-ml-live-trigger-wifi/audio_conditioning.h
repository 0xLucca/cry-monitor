#ifndef AUDIO_ML_LIVE_TRIGGER_WIFI_AUDIO_CONDITIONING_H
#define AUDIO_ML_LIVE_TRIGGER_WIFI_AUDIO_CONDITIONING_H

#include <stddef.h>
#include <stdint.h>

#include "esp_err.h"

#ifdef __cplusplus
extern "C" {
#endif

#define AUDIO_CONDITIONING_LOWPASS_HZ 10000
#define AUDIO_CONDITIONING_TARGET_RMS 0.16f
#define AUDIO_CONDITIONING_MAX_GAIN_DB 32.0f
#define AUDIO_CONDITIONING_TARGET_PEAK 0.98f
#define AUDIO_CONDITIONING_PAD_LENGTH 15

typedef struct {
    float b0;
    float b1;
    float b2;
    float a1;
    float a2;
    float zi1;
    float zi2;
} audio_conditioning_sos_stage_t;

typedef struct {
    const char *name;
    const audio_conditioning_sos_stage_t *lowpass_stages;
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

esp_err_t audio_conditioning_apply(
    const int16_t *input_pcm,
    size_t input_sample_count,
    const audio_conditioning_config_t *config,
    float *scratch_buffer,
    size_t scratch_buffer_length,
    int16_t *output_pcm,
    audio_conditioning_metrics_t *metrics);

#ifdef __cplusplus
}
#endif

#endif  /* AUDIO_ML_LIVE_TRIGGER_WIFI_AUDIO_CONDITIONING_H */
