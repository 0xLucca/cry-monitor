#include "feature_quantizer.h"

#include <math.h>
#include <string.h>

#include "esp_check.h"
#include "esp_dsp.h"
#include "esp_timer.h"

#include "../audio-ml-trigger/generated/mel_filterbank.h"

static bool s_fft_initialized = false;
static float s_hann_window[FEATURE_QUANTIZER_FRAME_LENGTH] __attribute__((aligned(16)));
static float s_fft_buffer[FEATURE_QUANTIZER_FFT_LENGTH] __attribute__((aligned(16)));
static float s_power_spectrum[FEATURE_QUANTIZER_SPECTROGRAM_BINS] __attribute__((aligned(16)));
static float s_raw_log_mel[FEATURE_QUANTIZER_FRAME_COUNT][FEATURE_QUANTIZER_NUM_MEL_BINS]
    __attribute__((aligned(16)));
static uint16_t s_mel_first_bin[FEATURE_QUANTIZER_NUM_MEL_BINS];
static uint16_t s_mel_end_bin[FEATURE_QUANTIZER_NUM_MEL_BINS];

static void feature_quantizer_init_hann_window(void)
{
    for (int index = 0; index < FEATURE_QUANTIZER_FRAME_LENGTH; ++index) {
        s_hann_window[index] = 0.5f -
                               0.5f *
                                   cosf(
                                       (2.0f * (float) M_PI * (float) index) /
                                       (float) FEATURE_QUANTIZER_FRAME_LENGTH);
    }
}

static void feature_quantizer_init_mel_ranges(void)
{
    for (int mel_index = 0; mel_index < FEATURE_QUANTIZER_NUM_MEL_BINS; ++mel_index) {
        int first_bin = 0;
        while (first_bin < FEATURE_QUANTIZER_SPECTROGRAM_BINS &&
               g_frontend_mel_filterbank[mel_index][first_bin] == 0.0f) {
            ++first_bin;
        }

        int end_bin = FEATURE_QUANTIZER_SPECTROGRAM_BINS;
        while (end_bin > first_bin && g_frontend_mel_filterbank[mel_index][end_bin - 1] == 0.0f) {
            --end_bin;
        }
        s_mel_first_bin[mel_index] = (uint16_t) first_bin;
        s_mel_end_bin[mel_index] = (uint16_t) end_bin;
    }
}

static esp_err_t feature_quantizer_ensure_initialized(void)
{
    if (s_fft_initialized) {
        return ESP_OK;
    }

    const int fft_complex_length = FEATURE_QUANTIZER_FFT_LENGTH / 2;
    esp_err_t result = dsps_fft2r_init_fc32(NULL, fft_complex_length);
    if (result != ESP_OK) {
        return result;
    }

    result = dsps_fft4r_init_fc32(NULL, fft_complex_length);
    if (result != ESP_OK) {
        return result;
    }

    feature_quantizer_init_hann_window();
    feature_quantizer_init_mel_ranges();
    s_fft_initialized = true;
    return ESP_OK;
}

static void feature_quantizer_prepare_fft_input(const int16_t *pcm_frame, float pcm_mean)
{
    memset(s_fft_buffer, 0, sizeof(s_fft_buffer));

    for (int index = 0; index < FEATURE_QUANTIZER_FRAME_LENGTH; ++index) {
        float sample = ((float) pcm_frame[index]) / 32768.0f - pcm_mean;
        s_fft_buffer[index] = sample * s_hann_window[index];
    }
}

static void feature_quantizer_compute_power_spectrum(void)
{
    const int fft_complex_length = FEATURE_QUANTIZER_FFT_LENGTH / 2;

    dsps_fft2r_fc32(s_fft_buffer, fft_complex_length);
    dsps_bit_rev2r_fc32(s_fft_buffer, fft_complex_length);
    dsps_cplx2real_fc32(s_fft_buffer, fft_complex_length);

    s_power_spectrum[0] = s_fft_buffer[0] * s_fft_buffer[0];
    for (int bin_index = 1; bin_index < fft_complex_length; ++bin_index) {
        float real = s_fft_buffer[bin_index * 2];
        float imaginary = s_fft_buffer[(bin_index * 2) + 1];
        s_power_spectrum[bin_index] = (real * real) + (imaginary * imaginary);
    }
    s_power_spectrum[fft_complex_length] = s_fft_buffer[1] * s_fft_buffer[1];
}

static void feature_quantizer_compute_frame(
    const int16_t *pcm_frame,
    float pcm_mean,
    float output_row[FEATURE_QUANTIZER_NUM_MEL_BINS])
{
    feature_quantizer_prepare_fft_input(pcm_frame, pcm_mean);
    feature_quantizer_compute_power_spectrum();

    for (int mel_index = 0; mel_index < FEATURE_QUANTIZER_NUM_MEL_BINS; ++mel_index) {
        float mel_energy = 0.0f;

        for (int bin_index = s_mel_first_bin[mel_index]; bin_index < s_mel_end_bin[mel_index]; ++bin_index) {
            mel_energy += s_power_spectrum[bin_index] * g_frontend_mel_filterbank[mel_index][bin_index];
        }

        output_row[mel_index] = logf(mel_energy + FEATURE_QUANTIZER_LOG_EPSILON);
    }
}

static int8_t feature_quantizer_quantize_value(float value, float scale, int zero_point)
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

esp_err_t feature_quantizer_run(
    const int16_t *pcm,
    size_t sample_count,
    float input_scale,
    int input_zero_point,
    int8_t output_tensor[FEATURE_QUANTIZER_FRAME_COUNT][FEATURE_QUANTIZER_NUM_MEL_BINS],
    feature_quantizer_stats_t *stats)
{
    const int64_t start_time_us = esp_timer_get_time();
    const size_t element_count = FEATURE_QUANTIZER_FRAME_COUNT * FEATURE_QUANTIZER_NUM_MEL_BINS;
    double sum = 0.0;
    double pcm_sum = 0.0;
    double squared_diff_sum = 0.0;
    float pcm_mean = 0.0f;
    float mean = 0.0f;
    float std = 0.0f;

    if (pcm == NULL || output_tensor == NULL || stats == NULL || sample_count != FEATURE_QUANTIZER_INPUT_SAMPLES ||
        input_scale <= 0.0f) {
        return ESP_ERR_INVALID_ARG;
    }

    ESP_RETURN_ON_ERROR(feature_quantizer_ensure_initialized(), "feature_quantizer", "FFT initialization failed");

    for (size_t sample_index = 0; sample_index < sample_count; ++sample_index) {
        pcm_sum += (double) pcm[sample_index] / 32768.0;
    }
    pcm_mean = (float) (pcm_sum / (double) sample_count);

    for (int frame_index = 0; frame_index < FEATURE_QUANTIZER_FRAME_COUNT; ++frame_index) {
        int frame_start = frame_index * FEATURE_QUANTIZER_FRAME_STEP;
        feature_quantizer_compute_frame(&pcm[frame_start], pcm_mean, s_raw_log_mel[frame_index]);

        for (int mel_index = 0; mel_index < FEATURE_QUANTIZER_NUM_MEL_BINS; ++mel_index) {
            sum += s_raw_log_mel[frame_index][mel_index];
        }
    }

    mean = (float) (sum / (double) element_count);

    for (int frame_index = 0; frame_index < FEATURE_QUANTIZER_FRAME_COUNT; ++frame_index) {
        for (int mel_index = 0; mel_index < FEATURE_QUANTIZER_NUM_MEL_BINS; ++mel_index) {
            float centered = s_raw_log_mel[frame_index][mel_index] - mean;
            squared_diff_sum += (double) centered * (double) centered;
        }
    }

    std = (float) sqrt(squared_diff_sum / (double) element_count);

    for (int frame_index = 0; frame_index < FEATURE_QUANTIZER_FRAME_COUNT; ++frame_index) {
        for (int mel_index = 0; mel_index < FEATURE_QUANTIZER_NUM_MEL_BINS; ++mel_index) {
            float normalized = (s_raw_log_mel[frame_index][mel_index] - mean) / (std + FEATURE_QUANTIZER_LOG_EPSILON);
            output_tensor[frame_index][mel_index] =
                feature_quantizer_quantize_value(normalized, input_scale, input_zero_point);
        }
    }

    stats->pcm_mean = pcm_mean;
    stats->mean = mean;
    stats->std = std;
    stats->duration_us = esp_timer_get_time() - start_time_us;
    return ESP_OK;
}
