#ifndef SENSOR_NODE_DSP_CASCADE_H
#define SENSOR_NODE_DSP_CASCADE_H

#include <stddef.h>
#include <stdint.h>

#include "esp_err.h"

constexpr uint32_t DSP_CASCADE_SAMPLE_RATE_HZ = 16000;
constexpr size_t DSP_CASCADE_WINDOW_SAMPLES = 16000;
constexpr size_t DSP_CASCADE_HOP_SAMPLES = 4000;
constexpr float DSP_CASCADE_PASS_SCORE_THRESHOLD = 0.55f;

typedef struct {
    bool passed;
    bool energy_gate_passed;
    bool zcr_gate_passed;
    bool periodicity_gate_passed;
    bool spectral_gate_passed;
    float raw_rms;
    float filtered_rms;
    float filtered_peak;
    float zcr;
    float f0_hz;
    float acf_peak;
    float spectral_centroid_hz;
    float harmonic_ratio;
    float cry_band_ratio;
    float score;
    int64_t duration_us;
} dsp_cascade_result_t;

esp_err_t dsp_cascade_init(void);
esp_err_t dsp_cascade_run(
    const int16_t *pcm,
    size_t sample_count,
    dsp_cascade_result_t *result);

#endif  /* SENSOR_NODE_DSP_CASCADE_H */
