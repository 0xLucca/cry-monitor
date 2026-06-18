#include "feature_extractor.h"

#include <math.h>
#include <stdbool.h>
#include <string.h>

#include "esp_check.h"
#include "esp_dsp.h"

#include "generated/mel_filterbank.h"

static bool s_fft_initialized = false;
static float s_hann_window[FEATURE_EXTRACTOR_FRAME_LENGTH] __attribute__((aligned(16)));
static float s_fft_buffer[FEATURE_EXTRACTOR_FFT_LENGTH] __attribute__((aligned(16)));
static float s_power_spectrum[FEATURE_EXTRACTOR_SPECTROGRAM_BINS] __attribute__((aligned(16)));

static void feature_extractor_init_hann_window(void)
{
    for (int index = 0; index < FEATURE_EXTRACTOR_FRAME_LENGTH; ++index) {
        s_hann_window[index] =
            0.5f - 0.5f * cosf((2.0f * (float) M_PI * (float) index) / (float) FEATURE_EXTRACTOR_FRAME_LENGTH);
    }
}

static esp_err_t feature_extractor_ensure_initialized(void)
{
    if (s_fft_initialized) {
        return ESP_OK;
    }

    const int fft_complex_length = FEATURE_EXTRACTOR_FFT_LENGTH / 2;
    esp_err_t result = dsps_fft2r_init_fc32(NULL, fft_complex_length);
    if (result != ESP_OK) {
        return result;
    }

    result = dsps_fft4r_init_fc32(NULL, fft_complex_length);
    if (result != ESP_OK) {
        return result;
    }

    feature_extractor_init_hann_window();
    s_fft_initialized = true;
    return ESP_OK;
}

static void feature_extractor_prepare_fft_input(const int16_t *pcm_frame)
{
    memset(s_fft_buffer, 0, sizeof(s_fft_buffer));

    for (int index = 0; index < FEATURE_EXTRACTOR_FRAME_LENGTH; ++index) {
        float sample = ((float) pcm_frame[index]) / 32768.0f;
        s_fft_buffer[index] = sample * s_hann_window[index];
    }
}

static void feature_extractor_compute_power_spectrum(void)
{
    const int fft_complex_length = FEATURE_EXTRACTOR_FFT_LENGTH / 2;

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

static void feature_extractor_compute_frame(
    const int16_t *pcm_frame,
    float output_row[FEATURE_EXTRACTOR_NUM_MEL_BINS])
{
    feature_extractor_prepare_fft_input(pcm_frame);
    feature_extractor_compute_power_spectrum();

    for (int mel_index = 0; mel_index < FEATURE_EXTRACTOR_NUM_MEL_BINS; ++mel_index) {
        float mel_energy = 0.0f;

        for (int bin_index = 0; bin_index < FEATURE_EXTRACTOR_SPECTROGRAM_BINS; ++bin_index) {
            mel_energy += s_power_spectrum[bin_index] * g_frontend_mel_filterbank[mel_index][bin_index];
        }

        output_row[mel_index] = logf(mel_energy + FEATURE_EXTRACTOR_LOG_EPSILON);
    }
}

static void feature_extractor_normalize(feature_extractor_result_t *result)
{
    const size_t element_count = FEATURE_EXTRACTOR_FRAME_COUNT * FEATURE_EXTRACTOR_NUM_MEL_BINS;
    double sum = 0.0;
    double squared_diff_sum = 0.0;

    for (int frame_index = 0; frame_index < FEATURE_EXTRACTOR_FRAME_COUNT; ++frame_index) {
        for (int mel_index = 0; mel_index < FEATURE_EXTRACTOR_NUM_MEL_BINS; ++mel_index) {
            sum += result->raw_log_mel[frame_index][mel_index];
        }
    }

    result->mean = (float) (sum / (double) element_count);

    for (int frame_index = 0; frame_index < FEATURE_EXTRACTOR_FRAME_COUNT; ++frame_index) {
        for (int mel_index = 0; mel_index < FEATURE_EXTRACTOR_NUM_MEL_BINS; ++mel_index) {
            float centered = result->raw_log_mel[frame_index][mel_index] - result->mean;

            squared_diff_sum += (double) centered * (double) centered;
        }
    }

    result->std = (float) sqrt(squared_diff_sum / (double) element_count);

    for (int frame_index = 0; frame_index < FEATURE_EXTRACTOR_FRAME_COUNT; ++frame_index) {
        for (int mel_index = 0; mel_index < FEATURE_EXTRACTOR_NUM_MEL_BINS; ++mel_index) {
            result->normalized_log_mel[frame_index][mel_index] =
                (result->raw_log_mel[frame_index][mel_index] - result->mean) /
                (result->std + FEATURE_EXTRACTOR_LOG_EPSILON);
        }
    }
}

esp_err_t feature_extractor_run(
    const int16_t *pcm,
    size_t sample_count,
    feature_extractor_result_t *result)
{
    if (pcm == NULL || result == NULL || sample_count != FEATURE_EXTRACTOR_INPUT_SAMPLES) {
        return ESP_ERR_INVALID_ARG;
    }

    ESP_RETURN_ON_ERROR(feature_extractor_ensure_initialized(), "feature_extractor", "FFT initialization failed");
    memset(result, 0, sizeof(*result));

    for (int frame_index = 0; frame_index < FEATURE_EXTRACTOR_FRAME_COUNT; ++frame_index) {
        int frame_start = frame_index * FEATURE_EXTRACTOR_FRAME_STEP;
        feature_extractor_compute_frame(&pcm[frame_start], result->raw_log_mel[frame_index]);
    }

    feature_extractor_normalize(result);
    return ESP_OK;
}
