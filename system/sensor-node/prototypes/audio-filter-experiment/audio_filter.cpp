#include "audio_filter.h"

#include <math.h>
#include <stddef.h>
#include <string.h>

#include "generated/filter_experiment_assets.h"

namespace {

constexpr float kPcmScale = 32768.0f;
constexpr float kMinFloatPcm = -1.0f;
constexpr float kMaxFloatPcm = 0.9999695f;
constexpr size_t kMaxSosStages = 8;

const audio_filter_sos_stage_t kGeneralLowpassStages[] = {
    {
        0.0465829066f,
        0.0931658133f,
        0.0465829066f,
        -0.3289756774f,
        0.0645876549f,
        0.2067186059f,
        0.0302227560f,
    },
    {
        1.0000000000f,
        2.0000000000f,
        1.0000000000f,
        -0.4531195207f,
        0.4663255708f,
        0.7466984875f,
        -0.2130240582f,
    },
};

typedef struct {
    float z1[kMaxSosStages];
    float z2[kMaxSosStages];
} sos_state_t;

static float compute_rms(const float *samples, size_t sample_count)
{
    if (samples == nullptr || sample_count == 0) {
        return 0.0f;
    }

    double squared_sum = 0.0;
    for (size_t index = 0; index < sample_count; ++index) {
        double sample = samples[index];
        squared_sum += sample * sample;
    }

    return (float) sqrt(squared_sum / (double) sample_count);
}

static float compute_peak(const float *samples, size_t sample_count)
{
    float peak = 0.0f;

    if (samples == nullptr) {
        return peak;
    }

    for (size_t index = 0; index < sample_count; ++index) {
        float magnitude = fabsf(samples[index]);
        if (magnitude > peak) {
            peak = magnitude;
        }
    }

    return peak;
}

static int16_t float_to_pcm16(float sample)
{
    if (sample > kMaxFloatPcm) {
        sample = kMaxFloatPcm;
    } else if (sample < kMinFloatPcm) {
        sample = kMinFloatPcm;
    }

    long scaled = lroundf(sample * kPcmScale);
    if (scaled > 32767) {
        scaled = 32767;
    } else if (scaled < -32768) {
        scaled = -32768;
    }

    return (int16_t) scaled;
}

static float sos_process_sample(
    const audio_filter_sos_stage_t *stage,
    float input_sample,
    float *z1,
    float *z2)
{
    float output_sample = stage->b0 * input_sample + *z1;
    *z1 = stage->b1 * input_sample - stage->a1 * output_sample + *z2;
    *z2 = stage->b2 * input_sample - stage->a2 * output_sample;
    return output_sample;
}

static void reverse_in_place(float *buffer, size_t sample_count)
{
    if (buffer == nullptr || sample_count == 0) {
        return;
    }

    for (size_t low = 0, high = sample_count - 1; low < high; ++low, --high) {
        float tmp = buffer[low];
        buffer[low] = buffer[high];
        buffer[high] = tmp;
    }
}

static void apply_sos_forward(
    const audio_filter_sos_stage_t *stages,
    size_t stage_count,
    float *buffer,
    size_t sample_count,
    float initial_scale)
{
    sos_state_t state = {};

    if (stage_count > kMaxSosStages) {
        stage_count = kMaxSosStages;
    }

    for (size_t stage_index = 0; stage_index < stage_count; ++stage_index) {
        state.z1[stage_index] = stages[stage_index].zi1 * initial_scale;
        state.z2[stage_index] = stages[stage_index].zi2 * initial_scale;
    }

    for (size_t sample_index = 0; sample_index < sample_count; ++sample_index) {
        float sample = buffer[sample_index];
        for (size_t stage_index = 0; stage_index < stage_count; ++stage_index) {
            sample = sos_process_sample(
                &stages[stage_index],
                sample,
                &state.z1[stage_index],
                &state.z2[stage_index]);
        }
        buffer[sample_index] = sample;
    }
}

static void build_odd_extension_in_place(
    size_t sample_count,
    size_t pad_length,
    float *extended_buffer)
{
    memmove(
        extended_buffer + pad_length,
        extended_buffer,
        sample_count * sizeof(extended_buffer[0]));

    if (pad_length == 0 || sample_count < 2) {
        return;
    }

    const float *center = extended_buffer + pad_length;
    float first = center[0];
    float last = center[sample_count - 1];

    for (size_t index = 0; index < pad_length; ++index) {
        extended_buffer[pad_length - 1 - index] = 2.0f * first - center[index + 1];
        extended_buffer[pad_length + sample_count + index] =
            2.0f * last - center[sample_count - 2 - index];
    }
}

}  // namespace

const audio_conditioning_config_t g_audio_conditioning_general = {
    .name = "general_conditioning",
    .lowpass_stages = kGeneralLowpassStages,
    .lowpass_stage_count = sizeof(kGeneralLowpassStages) / sizeof(kGeneralLowpassStages[0]),
    .pad_length = FILTER_EXPERIMENT_CONDITIONING_PAD_LENGTH,
    .target_rms = FILTER_EXPERIMENT_CONDITIONING_TARGET_RMS,
    .target_peak = FILTER_EXPERIMENT_CONDITIONING_TARGET_PEAK,
    .max_gain_db = FILTER_EXPERIMENT_CONDITIONING_MAX_GAIN_DB,
};

esp_err_t audio_conditioning_apply_center_window(
    const int16_t *input_pcm,
    size_t input_sample_count,
    size_t center_window_start,
    size_t center_window_length,
    const audio_conditioning_config_t *config,
    float *scratch_buffer,
    size_t scratch_buffer_length,
    int16_t *output_pcm,
    audio_conditioning_metrics_t *metrics)
{
    if (input_pcm == nullptr || config == nullptr || scratch_buffer == nullptr || output_pcm == nullptr) {
        return ESP_ERR_INVALID_ARG;
    }
    if (center_window_start + center_window_length > input_sample_count) {
        return ESP_ERR_INVALID_SIZE;
    }

    size_t pad_length = config->pad_length;
    if (input_sample_count <= 1) {
        pad_length = 0;
    } else if (pad_length >= input_sample_count) {
        pad_length = input_sample_count - 1;
    }

    size_t extended_length = input_sample_count + 2 * pad_length;
    if (scratch_buffer_length < extended_length) {
        return ESP_ERR_INVALID_SIZE;
    }

    double input_sum = 0.0;
    double input_squared_sum = 0.0;
    for (size_t index = 0; index < input_sample_count; ++index) {
        float sample = (float) input_pcm[index] / kPcmScale;
        input_sum += sample;
        input_squared_sum += (double) sample * (double) sample;
    }
    float input_mean = (float) (input_sum / (double) input_sample_count);
    float input_rms = (float) sqrt(input_squared_sum / (double) input_sample_count);

    for (size_t index = 0; index < input_sample_count; ++index) {
        scratch_buffer[index] = (float) input_pcm[index] / kPcmScale - input_mean;
    }
    build_odd_extension_in_place(input_sample_count, pad_length, scratch_buffer);

    if (config->lowpass_stage_count > 0) {
        apply_sos_forward(
            config->lowpass_stages,
            config->lowpass_stage_count,
            scratch_buffer,
            extended_length,
            scratch_buffer[0]);
        reverse_in_place(scratch_buffer, extended_length);
        apply_sos_forward(
            config->lowpass_stages,
            config->lowpass_stage_count,
            scratch_buffer,
            extended_length,
            scratch_buffer[0]);
        reverse_in_place(scratch_buffer, extended_length);
    }

    float *filtered = scratch_buffer + pad_length;
    float filtered_rms = compute_rms(filtered, input_sample_count);
    float max_gain_linear = powf(10.0f, config->max_gain_db / 20.0f);
    float gain_linear = 1.0f;
    if (filtered_rms > 0.0f && config->target_rms > 0.0f) {
        gain_linear = fminf(config->target_rms / filtered_rms, max_gain_linear);
    }

    float peak_after_gain = compute_peak(filtered, input_sample_count) * gain_linear;
    float limiter_scale = 1.0f;
    if (peak_after_gain > config->target_peak && config->target_peak > 0.0f) {
        limiter_scale = config->target_peak / peak_after_gain;
    }

    float total_scale = gain_linear * limiter_scale;
    float output_peak = 0.0f;
    double output_squared_sum = 0.0;
    for (size_t index = 0; index < input_sample_count; ++index) {
        float sample = filtered[index] * total_scale;
        if (sample > kMaxFloatPcm) {
            sample = kMaxFloatPcm;
        } else if (sample < kMinFloatPcm) {
            sample = kMinFloatPcm;
        }
        filtered[index] = sample;
        float magnitude = fabsf(sample);
        if (magnitude > output_peak) {
            output_peak = magnitude;
        }
        output_squared_sum += (double) sample * (double) sample;
    }

    for (size_t index = 0; index < center_window_length; ++index) {
        output_pcm[index] = float_to_pcm16(filtered[center_window_start + index]);
    }

    if (metrics != nullptr) {
        metrics->input_rms = input_rms;
        metrics->filtered_rms = filtered_rms;
        metrics->output_rms = (float) sqrt(output_squared_sum / (double) input_sample_count);
        metrics->output_peak = output_peak;
        metrics->applied_gain_db = 20.0f * log10f(fmaxf(total_scale, 1e-12f));
    }

    return ESP_OK;
}
