// Preload the v3 model header so the reused runner does not include its legacy model.
#include "../audio-ml-v3-live-trigger-wifi/generated/cry_trigger_model_data.h"
#define Register_DEPTHWISE_CONV_2D Register_DEPTHWISE_CONV_2D_V3_REFERENCE
#include "../audio-ml-inference-serial/model_runner.cpp"
#undef Register_DEPTHWISE_CONV_2D
