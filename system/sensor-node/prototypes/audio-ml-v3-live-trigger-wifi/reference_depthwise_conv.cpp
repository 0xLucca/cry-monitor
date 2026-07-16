// V3-specific hybrid depthwise registration.
//
// ESP-NN is fast and stable for the stride-1 layers in this model, but its
// stride-2 result diverges from exported TFLite int8 inference on ESP32-S3.
// The portable TFLM calculation is therefore retained only for stride 2.

#include <cstddef>
#include <cstdint>

#include <esp_nn.h>

#include "tensorflow/lite/kernels/internal/reference/integer_ops/depthwise_conv.h"

namespace tflite {
namespace reference_integer_ops {
namespace {

using Int8DepthwiseFunction = void(
    const DepthwiseParams&,
    const int32_t*,
    const int32_t*,
    const RuntimeShape&,
    const int8_t*,
    const RuntimeShape&,
    const int8_t*,
    const RuntimeShape&,
    const int32_t*,
    const RuntimeShape&,
    int8_t*);

using Int16DepthwiseFunction = void(
    const DepthwiseParams&,
    const int32_t*,
    const int32_t*,
    const RuntimeShape&,
    const int16_t*,
    const RuntimeShape&,
    const int8_t*,
    const RuntimeShape&,
    const int64_t*,
    const RuntimeShape&,
    int16_t*);

Int8DepthwiseFunction *const kPortableInt8Depthwise =
    static_cast<Int8DepthwiseFunction *>(&DepthwiseConvPerChannel);
Int16DepthwiseFunction *const kPortableInt16Depthwise =
    static_cast<Int16DepthwiseFunction *>(&DepthwiseConvPerChannel);

constexpr size_t kEspNnScratchBytes = 32 * 1024;
alignas(16) static uint8_t s_esp_nn_scratch[kEspNnScratchBytes];

}  // namespace

inline void V3HybridDepthwiseConvPerChannel(
    const DepthwiseParams& params,
    const int32_t* output_multiplier,
    const int32_t* output_shift,
    const RuntimeShape& input_shape,
    const int8_t* input_data,
    const RuntimeShape& filter_shape,
    const int8_t* filter_data,
    const RuntimeShape& bias_shape,
    const int32_t* bias_data,
    const RuntimeShape& output_shape,
    int8_t* output_data)
{
    if (params.stride_width != 1 || params.stride_height != 1 ||
        params.dilation_width_factor != 1 || params.dilation_height_factor != 1) {
        kPortableInt8Depthwise(
            params,
            output_multiplier,
            output_shift,
            input_shape,
            input_data,
            filter_shape,
            filter_data,
            bias_shape,
            bias_data,
            output_shape,
            output_data);
        return;
    }

    const data_dims_t input_dims = {
        .width = input_shape.Dims(2),
        .height = input_shape.Dims(1),
        .channels = input_shape.Dims(3),
        .extra = input_shape.Dims(0),
    };
    const data_dims_t filter_dims = {
        .width = filter_shape.Dims(2),
        .height = filter_shape.Dims(1),
        .channels = filter_shape.Dims(3),
        .extra = 0,
    };
    const data_dims_t output_dims = {
        .width = output_shape.Dims(2),
        .height = output_shape.Dims(1),
        .channels = output_shape.Dims(3),
        .extra = output_shape.Dims(0),
    };
    const dw_conv_params_t conv_params = {
        .in_offset = params.input_offset,
        .out_offset = params.output_offset,
        .ch_mult = params.depth_multiplier,
        .stride = {.width = params.stride_width, .height = params.stride_height},
        .padding = {
            .width = params.padding_values.width,
            .height = params.padding_values.height,
        },
        .dilation = {.width = 0, .height = 0},
        .activation = {
            .min = params.quantized_activation_min,
            .max = params.quantized_activation_max,
        },
    };
    quant_data_t quant_data = {
        .shift = const_cast<int32_t *>(output_shift),
        .mult = const_cast<int32_t *>(output_multiplier),
    };

    const int scratch_bytes = esp_nn_get_depthwise_conv_scratch_size(
        &input_dims,
        &filter_dims,
        &output_dims,
        &conv_params);
    if (scratch_bytes < 0 || static_cast<size_t>(scratch_bytes) > kEspNnScratchBytes) {
        kPortableInt8Depthwise(
            params,
            output_multiplier,
            output_shift,
            input_shape,
            input_data,
            filter_shape,
            filter_data,
            bias_shape,
            bias_data,
            output_shape,
            output_data);
        return;
    }

    esp_nn_set_depthwise_conv_scratch_buf(scratch_bytes == 0 ? nullptr : s_esp_nn_scratch);
    const int input_batch_size = input_dims.width * input_dims.height * input_dims.channels;
    const int output_batch_size = output_dims.width * output_dims.height * output_dims.channels;
    for (int batch = 0; batch < input_dims.extra; ++batch) {
        esp_nn_depthwise_conv_s8(
            &input_dims,
            input_data + batch * input_batch_size,
            &filter_dims,
            filter_data,
            bias_data,
            &output_dims,
            output_data + batch * output_batch_size,
            &conv_params,
            &quant_data);
    }
}

inline void V3HybridDepthwiseConvPerChannel(
    const DepthwiseParams& params,
    const int32_t* output_multiplier,
    const int32_t* output_shift,
    const RuntimeShape& input_shape,
    const int16_t* input_data,
    const RuntimeShape& filter_shape,
    const int8_t* filter_data,
    const RuntimeShape& bias_shape,
    const int64_t* bias_data,
    const RuntimeShape& output_shape,
    int16_t* output_data)
{
    kPortableInt16Depthwise(
        params,
        output_multiplier,
        output_shift,
        input_shape,
        input_data,
        filter_shape,
        filter_data,
        bias_shape,
        bias_data,
        output_shape,
        output_data);
}

}  // namespace reference_integer_ops
}  // namespace tflite

#define DepthwiseConvPerChannel V3HybridDepthwiseConvPerChannel
#define Register_DEPTHWISE_CONV_2D Register_DEPTHWISE_CONV_2D_V3_REFERENCE
#include "../../managed_components/espressif__esp-tflite-micro/tensorflow/lite/micro/kernels/depthwise_conv.cc"
#undef Register_DEPTHWISE_CONV_2D
#undef DepthwiseConvPerChannel
