#include "dsp_cascade.h"

#include <math.h>
#include <string.h>

#include "esp_check.h"
#include "esp_dsp.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"

namespace {

constexpr float kPcmScale = 32768.0f;
constexpr int kFftLength = 1024;
constexpr int kFftComplexLength = kFftLength / 2;
constexpr int kFftBinCount = (kFftLength / 2) + 1;
constexpr int kFftCenterStart = (DSP_CASCADE_WINDOW_SAMPLES - kFftLength) / 2;
constexpr float kHighpassCutoffHz = 250.0f;
constexpr float kLowpassCutoffHz = 3500.0f;
constexpr float kFilterQ = 0.70710678f;
constexpr float kMinRawRms = 0.00020f;
constexpr float kMinFilteredRms = 0.00012f;
constexpr float kMinFilteredPeak = 0.00150f;
constexpr float kMinZcr = 0.010f;
constexpr float kMaxZcr = 0.350f;
constexpr float kMinF0Hz = 350.0f;
constexpr float kMaxF0Hz = 1000.0f;
constexpr float kMinAcfPeak = 0.280f;
constexpr float kMinCentroidHz = 350.0f;
constexpr float kMaxCentroidHz = 3600.0f;
constexpr float kMinHarmonicRatio = 0.110f;
constexpr float kMinCryBandRatio = 0.450f;

typedef struct {
    float b0;
    float b1;
    float b2;
    float a1;
    float a2;
} biquad_coefficients_t;

typedef struct {
    float z1;
    float z2;
} biquad_state_t;

static bool s_initialized = false;
static float *s_filtered_window = nullptr;
static float s_hann_window[kFftLength] __attribute__((aligned(16)));
static float s_fft_buffer[kFftLength] __attribute__((aligned(16)));

static float clamp01(float value)
{
    if (value <= 0.0f) {
        return 0.0f;
    }
    if (value >= 1.0f) {
        return 1.0f;
    }
    return value;
}

static float linear_score_above(float value, float start, float good)
{
    if (good <= start) {
        return value >= start ? 1.0f : 0.0f;
    }

    return clamp01((value - start) / (good - start));
}

static float trapezoid_score(float value, float min, float soft_min, float soft_max, float max)
{
    if (value <= min || value >= max) {
        return 0.0f;
    }
    if (value >= soft_min && value <= soft_max) {
        return 1.0f;
    }
    if (value < soft_min) {
        return clamp01((value - min) / (soft_min - min));
    }

    return clamp01((max - value) / (max - soft_max));
}

static biquad_coefficients_t make_lowpass(float cutoff_hz, float q)
{
    const float omega = 2.0f * (float) M_PI * cutoff_hz / (float) DSP_CASCADE_SAMPLE_RATE_HZ;
    const float alpha = sinf(omega) / (2.0f * q);
    const float cos_omega = cosf(omega);
    const float a0 = 1.0f + alpha;

    biquad_coefficients_t coeffs = {};
    coeffs.b0 = ((1.0f - cos_omega) * 0.5f) / a0;
    coeffs.b1 = (1.0f - cos_omega) / a0;
    coeffs.b2 = coeffs.b0;
    coeffs.a1 = (-2.0f * cos_omega) / a0;
    coeffs.a2 = (1.0f - alpha) / a0;
    return coeffs;
}

static biquad_coefficients_t make_highpass(float cutoff_hz, float q)
{
    const float omega = 2.0f * (float) M_PI * cutoff_hz / (float) DSP_CASCADE_SAMPLE_RATE_HZ;
    const float alpha = sinf(omega) / (2.0f * q);
    const float cos_omega = cosf(omega);
    const float a0 = 1.0f + alpha;

    biquad_coefficients_t coeffs = {};
    coeffs.b0 = ((1.0f + cos_omega) * 0.5f) / a0;
    coeffs.b1 = (-(1.0f + cos_omega)) / a0;
    coeffs.b2 = coeffs.b0;
    coeffs.a1 = (-2.0f * cos_omega) / a0;
    coeffs.a2 = (1.0f - alpha) / a0;
    return coeffs;
}

static float apply_biquad_sample(
    const biquad_coefficients_t *coeffs,
    float input_sample,
    biquad_state_t *state)
{
    const float output_sample = coeffs->b0 * input_sample + state->z1;
    state->z1 = coeffs->b1 * input_sample - coeffs->a1 * output_sample + state->z2;
    state->z2 = coeffs->b2 * input_sample - coeffs->a2 * output_sample;
    return output_sample;
}

static void init_hann_window(void)
{
    for (int index = 0; index < kFftLength; ++index) {
        s_hann_window[index] =
            0.5f - 0.5f * cosf((2.0f * (float) M_PI * (float) index) / (float) kFftLength);
    }
}

static float compute_raw_rms(const int16_t *pcm, size_t sample_count)
{
    float squared_sum = 0.0f;

    for (size_t index = 0; index < sample_count; ++index) {
        const float sample = (float) pcm[index] / kPcmScale;
        squared_sum += sample * sample;
    }

    return sample_count == 0 ? 0.0f : sqrtf(squared_sum / (float) sample_count);
}

static float compute_zcr(const int16_t *pcm, size_t sample_count)
{
    if (sample_count < 2) {
        return 0.0f;
    }

    size_t crossing_count = 0;
    int previous_sign = pcm[0] >= 0 ? 1 : -1;

    for (size_t index = 1; index < sample_count; ++index) {
        const int current_sign = pcm[index] >= 0 ? 1 : -1;
        if (current_sign != previous_sign) {
            crossing_count += 1;
        }
        previous_sign = current_sign;
    }

    return (float) crossing_count / (float) (sample_count - 1);
}

static void condition_window(
    const int16_t *pcm,
    size_t sample_count,
    float *filtered_rms,
    float *filtered_peak)
{
    biquad_state_t hp_state = {};
    biquad_state_t lp_state = {};
    const biquad_coefficients_t hp_coeffs = make_highpass(kHighpassCutoffHz, kFilterQ);
    const biquad_coefficients_t lp_coeffs = make_lowpass(kLowpassCutoffHz, kFilterQ);
    float mean_sum = 0.0f;
    float squared_sum = 0.0f;
    float peak = 0.0f;

    for (size_t index = 0; index < sample_count; ++index) {
        mean_sum += (float) pcm[index] / kPcmScale;
    }

    const float mean = sample_count == 0 ? 0.0f : mean_sum / (float) sample_count;

    for (size_t index = 0; index < sample_count; ++index) {
        float sample = ((float) pcm[index] / kPcmScale) - mean;
        sample = apply_biquad_sample(&hp_coeffs, sample, &hp_state);
        sample = apply_biquad_sample(&lp_coeffs, sample, &lp_state);
        s_filtered_window[index] = sample;

        squared_sum += sample * sample;
        const float magnitude = fabsf(sample);
        if (magnitude > peak) {
            peak = magnitude;
        }
    }

    *filtered_rms = sample_count == 0 ? 0.0f : sqrtf(squared_sum / (float) sample_count);
    *filtered_peak = peak;
}

static void estimate_periodicity(
    const float *samples,
    size_t sample_count,
    float *f0_hz,
    float *acf_peak)
{
    const int min_lag = (int) floorf((float) DSP_CASCADE_SAMPLE_RATE_HZ / kMaxF0Hz);
    const int max_lag = (int) ceilf((float) DSP_CASCADE_SAMPLE_RATE_HZ / kMinF0Hz);
    float best_peak = 0.0f;
    int best_lag = 0;

    for (int lag = min_lag; lag <= max_lag; ++lag) {
        float numerator = 0.0f;
        float energy_a = 0.0f;
        float energy_b = 0.0f;

        for (size_t index = 0; index + (size_t) lag < sample_count; ++index) {
            const float first = samples[index];
            const float second = samples[index + lag];

            numerator += first * second;
            energy_a += first * first;
            energy_b += second * second;
        }

        if (energy_a <= 0.0 || energy_b <= 0.0) {
            continue;
        }

        const float normalized_peak =
            numerator / (sqrtf(energy_a) * sqrtf(energy_b));
        if (normalized_peak > best_peak) {
            best_peak = normalized_peak;
            best_lag = lag;
        }
    }

    *acf_peak = best_peak;
    *f0_hz = best_lag > 0 ? (float) DSP_CASCADE_SAMPLE_RATE_HZ / (float) best_lag : 0.0f;
}

static void prepare_fft_input(const float *samples)
{
    memset(s_fft_buffer, 0, sizeof(s_fft_buffer));

    for (int index = 0; index < kFftLength; ++index) {
        s_fft_buffer[index] = samples[kFftCenterStart + index] * s_hann_window[index];
    }
}

static void compute_spectral_metrics(
    const float *samples,
    float f0_hz,
    float *spectral_centroid_hz,
    float *harmonic_ratio,
    float *cry_band_ratio)
{
    float centroid_num = 0.0f;
    float centroid_den = 0.0f;
    float band_energy = 0.0f;
    float cry_energy = 0.0f;
    float total_energy = 0.0f;
    float harmonic_energy = 0.0f;
    const float bin_hz = (float) DSP_CASCADE_SAMPLE_RATE_HZ / (float) kFftLength;

    prepare_fft_input(samples);
    dsps_fft2r_fc32(s_fft_buffer, kFftComplexLength);
    dsps_bit_rev2r_fc32(s_fft_buffer, kFftComplexLength);
    dsps_cplx2real_fc32(s_fft_buffer, kFftComplexLength);

    for (int bin_index = 0; bin_index < kFftBinCount; ++bin_index) {
        float power = 0.0f;

        if (bin_index == 0) {
            power = s_fft_buffer[0] * s_fft_buffer[0];
        } else if (bin_index == (kFftLength / 2)) {
            power = s_fft_buffer[1] * s_fft_buffer[1];
        } else {
            const float real = s_fft_buffer[bin_index * 2];
            const float imaginary = s_fft_buffer[(bin_index * 2) + 1];
            power = (real * real) + (imaginary * imaginary);
        }

        const float frequency_hz = (float) bin_index * bin_hz;
        total_energy += power;

        if (frequency_hz >= 250.0f && frequency_hz <= 3500.0f) {
            band_energy += power;
            centroid_num += frequency_hz * power;
            centroid_den += power;
        }
        if (frequency_hz >= 350.0f && frequency_hz <= 2500.0f) {
            cry_energy += power;
        }
    }

    if (centroid_den > 0.0) {
        *spectral_centroid_hz = centroid_num / centroid_den;
    } else {
        *spectral_centroid_hz = 0.0f;
    }

    *cry_band_ratio = total_energy > 0.0f ? cry_energy / total_energy : 0.0f;

    if (band_energy <= 0.0 || f0_hz <= 0.0f) {
        *harmonic_ratio = 0.0f;
        return;
    }

    for (int harmonic = 1; harmonic <= 6; ++harmonic) {
        const float harmonic_hz = f0_hz * (float) harmonic;
        if (harmonic_hz > 3500.0f) {
            break;
        }

        const int center_bin = (int) lroundf(harmonic_hz / bin_hz);
        for (int bin_offset = -1; bin_offset <= 1; ++bin_offset) {
            const int bin_index = center_bin + bin_offset;
            if (bin_index <= 0 || bin_index >= kFftBinCount) {
                continue;
            }

            float power = 0.0f;
            if (bin_index == (kFftLength / 2)) {
                power = s_fft_buffer[1] * s_fft_buffer[1];
            } else {
                const float real = s_fft_buffer[bin_index * 2];
                const float imaginary = s_fft_buffer[(bin_index * 2) + 1];
                power = (real * real) + (imaginary * imaginary);
            }
            harmonic_energy += power;
        }
    }

    *harmonic_ratio = harmonic_energy / band_energy;
}

static float compute_score(const dsp_cascade_result_t *result)
{
    const float rms_score = linear_score_above(result->filtered_rms, kMinFilteredRms, 0.030f);
    const float zcr_score = trapezoid_score(result->zcr, 0.005f, 0.040f, 0.200f, 0.380f);
    const float acf_score = linear_score_above(result->acf_peak, kMinAcfPeak, 0.600f);
    const float f0_score = trapezoid_score(result->f0_hz, 220.0f, 330.0f, 700.0f, 1100.0f);
    const float centroid_score =
        trapezoid_score(result->spectral_centroid_hz, 250.0f, 700.0f, 2500.0f, 3800.0f);
    const float harmonic_score =
        linear_score_above(result->harmonic_ratio, kMinHarmonicRatio, 0.450f);
    const float band_score =
        linear_score_above(result->cry_band_ratio, kMinCryBandRatio, 0.800f);

    return (0.18f * rms_score) +
           (0.10f * zcr_score) +
           (0.24f * acf_score) +
           (0.18f * f0_score) +
           (0.10f * centroid_score) +
           (0.12f * harmonic_score) +
           (0.08f * band_score);
}

}  // namespace

esp_err_t dsp_cascade_init(void)
{
    if (s_initialized) {
        return ESP_OK;
    }

    s_filtered_window = (float *) heap_caps_malloc(
        DSP_CASCADE_WINDOW_SAMPLES * sizeof(float),
        MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (s_filtered_window == nullptr) {
        s_filtered_window = (float *) heap_caps_malloc(
            DSP_CASCADE_WINDOW_SAMPLES * sizeof(float),
            MALLOC_CAP_8BIT);
    }
    if (s_filtered_window == nullptr) {
        return ESP_ERR_NO_MEM;
    }

    ESP_RETURN_ON_ERROR(
        dsps_fft2r_init_fc32(NULL, kFftComplexLength),
        "dsp_cascade",
        "FFT initialization failed");
    ESP_RETURN_ON_ERROR(
        dsps_fft4r_init_fc32(NULL, kFftComplexLength),
        "dsp_cascade",
        "FFT initialization failed");

    init_hann_window();
    s_initialized = true;
    return ESP_OK;
}

esp_err_t dsp_cascade_run(
    const int16_t *pcm,
    size_t sample_count,
    dsp_cascade_result_t *result)
{
    const int64_t start_time_us = esp_timer_get_time();

    if (pcm == nullptr || result == nullptr || sample_count != DSP_CASCADE_WINDOW_SAMPLES) {
        return ESP_ERR_INVALID_ARG;
    }

    ESP_RETURN_ON_ERROR(dsp_cascade_init(), "dsp_cascade", "Initialization failed");
    memset(result, 0, sizeof(*result));

    result->raw_rms = compute_raw_rms(pcm, sample_count);
    result->zcr = compute_zcr(pcm, sample_count);
    condition_window(pcm, sample_count, &result->filtered_rms, &result->filtered_peak);
    estimate_periodicity(s_filtered_window, sample_count, &result->f0_hz, &result->acf_peak);
    compute_spectral_metrics(
        s_filtered_window,
        result->f0_hz,
        &result->spectral_centroid_hz,
        &result->harmonic_ratio,
        &result->cry_band_ratio);
    result->energy_gate_passed =
        result->raw_rms >= kMinRawRms &&
        result->filtered_rms >= kMinFilteredRms &&
        result->filtered_peak >= kMinFilteredPeak;
    result->zcr_gate_passed =
        result->zcr >= kMinZcr &&
        result->zcr <= kMaxZcr;
    result->periodicity_gate_passed =
        result->f0_hz >= kMinF0Hz &&
        result->f0_hz <= kMaxF0Hz &&
        result->acf_peak >= kMinAcfPeak;
    result->spectral_gate_passed =
        result->spectral_centroid_hz >= kMinCentroidHz &&
        result->spectral_centroid_hz <= kMaxCentroidHz &&
        result->harmonic_ratio >= kMinHarmonicRatio &&
        result->cry_band_ratio >= kMinCryBandRatio;
    result->score = compute_score(result);
    result->passed =
        result->energy_gate_passed &&
        result->zcr_gate_passed &&
        result->periodicity_gate_passed &&
        result->spectral_gate_passed &&
        result->score >= DSP_CASCADE_PASS_SCORE_THRESHOLD;
    result->duration_us = esp_timer_get_time() - start_time_us;
    return ESP_OK;
}
