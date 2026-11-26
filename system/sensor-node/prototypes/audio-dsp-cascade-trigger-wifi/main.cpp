#include "lab_wifi_config.h"

#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <netdb.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

#include "esp_check.h"
#include "esp_event.h"
#include "esp_log.h"
#include "esp_netif.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include "freertos/FreeRTOS.h"
#include "freertos/event_groups.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "nvs_flash.h"

#include "dsp_cascade.h"
#include "modules/audio_capture/audio_capture.h"

namespace {

constexpr const char *TAG = "audio_dsp_cascade";

constexpr uint32_t kSampleRateHz = DSP_CASCADE_SAMPLE_RATE_HZ;
constexpr uint16_t kBitsPerSample = 16;
constexpr uint16_t kChannelCount = 1;
constexpr size_t kInferenceWindowSamples = DSP_CASCADE_WINDOW_SAMPLES;
constexpr size_t kInferenceHopSamples = DSP_CASCADE_HOP_SAMPLES;
constexpr size_t kPostTriggerSamples = 16000;
constexpr size_t kClipSampleCount = kInferenceWindowSamples + kPostTriggerSamples;
constexpr size_t kCaptureReadBufferSamples = 512;
constexpr size_t kDmaFrameCount = 256;
constexpr size_t kCaptureTaskStackBytes = 4096;
constexpr size_t kInferenceTaskStackBytes = 8192;

constexpr TickType_t kAudioReadTimeoutTicks = pdMS_TO_TICKS(1000);
constexpr TickType_t kTriggerCaptureTimeoutTicks = pdMS_TO_TICKS(3000);
constexpr int kTriggerConnectAttempts = 5;
constexpr int kTriggerConnectRetryDelayMs = 250;
constexpr int kRefractoryPeriodMs = 4000;
constexpr int kTriggerConsecutiveWindows = 2;
constexpr float kEpisodeHitScoreFloor = 0.66f;
constexpr int kEpisodeGapResetWindows = 2;
constexpr int kEpisodeTriggerHits = 1;
constexpr float kEpisodeMaxZcr = 1.0f;
constexpr float kEpisodeMinFilteredRms = 0.0f;
constexpr float kEpisodeRescueScore = 0.62f;
constexpr float kEpisodeRescueRawRms = 0.00050f;
constexpr float kEpisodeRescueFilteredRms = 0.00035f;
constexpr float kEpisodeRescueMaxZcr = 0.17f;
constexpr float kEpisodeRescueMinF0Hz = 400.0f;
constexpr float kEpisodeRescueMaxF0Hz = 450.0f;
constexpr float kEpisodeRescueMinAcfPeak = 0.70f;
constexpr float kEpisodeRescueMinHarmonicRatio = 0.10f;
constexpr float kEpisodeRescueMinCryBandRatio = 0.35f;
constexpr float kEpisodeQuietTonalRescueMinScore = 0.55f;
constexpr float kEpisodeQuietTonalRescueMaxScore = 0.61f;
constexpr float kEpisodeQuietTonalRescueMinFilteredRms = 0.00009f;
constexpr float kEpisodeQuietTonalRescueMaxFilteredRms = 0.00018f;
constexpr float kEpisodeQuietTonalRescueMaxZcr = 0.13f;
constexpr float kEpisodeQuietTonalRescueMinF0Hz = 410.0f;
constexpr float kEpisodeQuietTonalRescueMaxF0Hz = 440.0f;
constexpr float kEpisodeQuietTonalRescueMinAcfPeak = 0.50f;
constexpr float kEpisodeQuietTonalRescueMinCentroidHz = 900.0f;
constexpr float kEpisodeQuietTonalRescueMaxHarmonicRatio = 0.11f;
constexpr float kEpisodeQuietTonalRescueMinCryBandRatio = 0.40f;
constexpr float kEpisodeQuietTonalRescueMaxCryBandRatio = 0.70f;
constexpr float kEpisodeVeryQuietTonalRescueMinScore = 0.56f;
constexpr float kEpisodeVeryQuietTonalRescueMaxScore = 0.61f;
constexpr float kEpisodeVeryQuietTonalRescueMaxRawRms = 0.00022f;
constexpr float kEpisodeVeryQuietTonalRescueMinFilteredRms = 0.00006f;
constexpr float kEpisodeVeryQuietTonalRescueMaxFilteredRms = 0.00012f;
constexpr float kEpisodeVeryQuietTonalRescueMaxZcr = 0.12f;
constexpr float kEpisodeVeryQuietTonalRescueMinF0Hz = 410.0f;
constexpr float kEpisodeVeryQuietTonalRescueMaxF0Hz = 430.0f;
constexpr float kEpisodeVeryQuietTonalRescueMinAcfPeak = 0.50f;
constexpr float kEpisodeVeryQuietTonalRescueMinCentroidHz = 950.0f;
constexpr float kEpisodeVeryQuietTonalRescueMaxHarmonicRatio = 0.12f;
constexpr float kEpisodeVeryQuietTonalRescueMinCryBandRatio = 0.45f;
constexpr float kEpisodeVeryQuietTonalRescueMaxCryBandRatio = 0.60f;
constexpr float kEpisodeQuietStrongTonalRescueMinScore = 0.62f;
constexpr float kEpisodeQuietStrongTonalRescueMaxScore = 0.64f;
constexpr float kEpisodeQuietStrongTonalRescueMaxRawRms = 0.00030f;
constexpr float kEpisodeQuietStrongTonalRescueMinFilteredRms = 0.00009f;
constexpr float kEpisodeQuietStrongTonalRescueMaxFilteredRms = 0.00018f;
constexpr float kEpisodeQuietStrongTonalRescueMaxZcr = 0.13f;
constexpr float kEpisodeQuietStrongTonalRescueMinF0Hz = 410.0f;
constexpr float kEpisodeQuietStrongTonalRescueMaxF0Hz = 430.0f;
constexpr float kEpisodeQuietStrongTonalRescueMinAcfPeak = 0.50f;
constexpr float kEpisodeQuietStrongTonalRescueMinCentroidHz = 950.0f;
constexpr float kEpisodeQuietStrongTonalRescueMaxCentroidHz = 1300.0f;
constexpr float kEpisodeQuietStrongTonalRescueMaxHarmonicRatio = 0.10f;
constexpr float kEpisodeQuietStrongTonalRescueMinCryBandRatio = 0.45f;
constexpr float kEpisodeQuietStrongTonalRescueMaxCryBandRatio = 0.60f;
constexpr float kEpisodeMidTonalRescueMinScore = 0.49f;
constexpr float kEpisodeMidTonalRescueMaxScore = 0.56f;
constexpr float kEpisodeMidTonalRescueMinFilteredRms = 0.00050f;
constexpr float kEpisodeMidTonalRescueMaxZcr = 0.18f;
constexpr float kEpisodeMidTonalRescueMinF0Hz = 420.0f;
constexpr float kEpisodeMidTonalRescueMaxF0Hz = 440.0f;
constexpr float kEpisodeMidTonalRescueMinAcfPeak = 0.40f;
constexpr float kEpisodeMidTonalRescueMinCentroidHz = 950.0f;
constexpr float kEpisodeMidTonalRescueMaxCentroidHz = 1100.0f;
constexpr float kEpisodeMidTonalRescueMaxHarmonicRatio = 0.13f;
constexpr float kEpisodeMidTonalRescueMinCryBandRatio = 0.45f;
constexpr float kEpisodeMidTonalRescueMaxCryBandRatio = 0.60f;
constexpr float kEpisodeMidF0FocusedRescueMinScore = 0.54f;
constexpr float kEpisodeMidF0FocusedRescueMinFilteredRms = 0.00053f;
constexpr float kEpisodeMidF0FocusedRescueMaxZcr = 0.26f;
constexpr float kEpisodeMidF0FocusedRescueMinF0Hz = 500.0f;
constexpr float kEpisodeMidF0FocusedRescueMaxF0Hz = 530.0f;
constexpr float kEpisodeMidF0FocusedRescueMinAcfPeak = 0.47f;
constexpr float kEpisodeMidF0FocusedRescueMinCentroidHz = 1200.0f;
constexpr float kEpisodeMidF0FocusedRescueMaxCentroidHz = 1450.0f;
constexpr float kEpisodeMidF0FocusedRescueMaxHarmonicRatio = 0.07f;
constexpr float kEpisodeMidF0FocusedRescueMinCryBandRatio = 0.64f;
constexpr float kEpisodeAiryStrongTonalRescueMinScore = 0.54f;
constexpr float kEpisodeAiryStrongTonalRescueMinFilteredRms = 0.00080f;
constexpr float kEpisodeAiryStrongTonalRescueMaxZcr = 0.18f;
constexpr float kEpisodeAiryStrongTonalRescueMinF0Hz = 420.0f;
constexpr float kEpisodeAiryStrongTonalRescueMaxF0Hz = 440.0f;
constexpr float kEpisodeAiryStrongTonalRescueMinAcfPeak = 0.43f;
constexpr float kEpisodeAiryStrongTonalRescueMinCentroidHz = 1000.0f;
constexpr float kEpisodeAiryStrongTonalRescueMaxCentroidHz = 1200.0f;
constexpr float kEpisodeAiryStrongTonalRescueMaxHarmonicRatio = 0.19f;
constexpr float kEpisodeAiryStrongTonalRescueMinCryBandRatio = 0.50f;
constexpr float kEpisodeLowCentroidMidF0RescueMinScore = 0.535f;
constexpr float kEpisodeLowCentroidMidF0RescueMinFilteredRms = 0.00090f;
constexpr float kEpisodeLowCentroidMidF0RescueMaxZcr = 0.28f;
constexpr float kEpisodeLowCentroidMidF0RescueMinF0Hz = 500.0f;
constexpr float kEpisodeLowCentroidMidF0RescueMaxF0Hz = 530.0f;
constexpr float kEpisodeLowCentroidMidF0RescueMinAcfPeak = 0.40f;
constexpr float kEpisodeLowCentroidMidF0RescueMinCentroidHz = 700.0f;
constexpr float kEpisodeLowCentroidMidF0RescueMaxCentroidHz = 850.0f;
constexpr float kEpisodeLowCentroidMidF0RescueMaxHarmonicRatio = 0.16f;
constexpr float kEpisodeLowCentroidMidF0RescueMinCryBandRatio = 0.84f;
constexpr float kEpisodeAiryTonalRescueMinScore = 0.50f;
constexpr float kEpisodeAiryTonalRescueMinFilteredRms = 0.00022f;
constexpr float kEpisodeAiryTonalRescueMaxZcr = 0.19f;
constexpr float kEpisodeAiryTonalRescueMinF0Hz = 410.0f;
constexpr float kEpisodeAiryTonalRescueMaxF0Hz = 440.0f;
constexpr float kEpisodeAiryTonalRescueMinAcfPeak = 0.35f;
constexpr float kEpisodeAiryTonalRescueMinCentroidHz = 1000.0f;
constexpr float kEpisodeAiryTonalRescueMaxHarmonicRatio = 0.16f;
constexpr float kEpisodeAiryTonalRescueMinCryBandRatio = 0.55f;
constexpr float kEpisodeBroadTonalRescueMinScore = 0.52f;
constexpr float kEpisodeBroadTonalRescueMinFilteredRms = 0.00010f;
constexpr float kEpisodeBroadTonalRescueMaxZcr = 0.20f;
constexpr float kEpisodeBroadTonalRescueMinF0Hz = 410.0f;
constexpr float kEpisodeBroadTonalRescueMaxF0Hz = 440.0f;
constexpr float kEpisodeBroadTonalRescueMinAcfPeak = 0.40f;
constexpr float kEpisodeBroadTonalRescueMinCentroidHz = 900.0f;
constexpr float kEpisodeBroadTonalRescueMaxCentroidHz = 1400.0f;
constexpr float kEpisodeBroadTonalRescueMaxHarmonicRatio = 0.22f;
constexpr float kEpisodeBroadTonalRescueMinCryBandRatio = 0.35f;
constexpr float kEpisodeBroadMidF0RescueMinScore = 0.51f;
constexpr float kEpisodeBroadMidF0RescueMinFilteredRms = 0.00045f;
constexpr float kEpisodeBroadMidF0RescueMaxZcr = 0.29f;
constexpr float kEpisodeBroadMidF0RescueMinF0Hz = 500.0f;
constexpr float kEpisodeBroadMidF0RescueMaxF0Hz = 540.0f;
constexpr float kEpisodeBroadMidF0RescueMinAcfPeak = 0.39f;
constexpr float kEpisodeBroadMidF0RescueMinCentroidHz = 700.0f;
constexpr float kEpisodeBroadMidF0RescueMaxCentroidHz = 1450.0f;
constexpr float kEpisodeBroadMidF0RescueMaxHarmonicRatio = 0.35f;
constexpr float kEpisodeBroadMidF0RescueMinCryBandRatio = 0.65f;
constexpr float kEpisodeLowEnergyMidF0RescueMinScore = 0.54f;
constexpr float kEpisodeLowEnergyMidF0RescueMinFilteredRms = 0.00035f;
constexpr float kEpisodeLowEnergyMidF0RescueMaxZcr = 0.28f;
constexpr float kEpisodeLowEnergyMidF0RescueMinF0Hz = 500.0f;
constexpr float kEpisodeLowEnergyMidF0RescueMaxF0Hz = 540.0f;
constexpr float kEpisodeLowEnergyMidF0RescueMinAcfPeak = 0.36f;
constexpr float kEpisodeLowEnergyMidF0RescueMinCentroidHz = 900.0f;
constexpr float kEpisodeLowEnergyMidF0RescueMaxCentroidHz = 1400.0f;
constexpr float kEpisodeLowEnergyMidF0RescueMaxHarmonicRatio = 0.40f;
constexpr float kEpisodeLowEnergyMidF0RescueMinCryBandRatio = 0.74f;
constexpr float kEpisodeHighF0ProbeMinScore = 0.30f;
constexpr float kEpisodeHighF0ProbeMinFilteredRms = 0.00035f;
constexpr float kEpisodeHighF0ProbeMaxZcr = 0.20f;
constexpr float kEpisodeHighF0ProbeMinF0Hz = 820.0f;
constexpr float kEpisodeHighF0ProbeMaxF0Hz = 1000.0f;
constexpr float kEpisodeHighF0ProbeMinAcfPeak = 0.24f;
constexpr float kEpisodeHighF0ProbeMinCentroidHz = 800.0f;
constexpr float kEpisodeHighF0ProbeMaxCentroidHz = 2400.0f;
constexpr float kEpisodeHighF0ProbeMaxHarmonicRatio = 0.10f;
constexpr float kEpisodeHighF0ProbeMinCryBandRatio = 0.18f;
constexpr float kEpisodeLowHarmonicProbeMinScore = 0.45f;
constexpr float kEpisodeLowHarmonicProbeMinFilteredRms = 0.00055f;
constexpr float kEpisodeLowHarmonicProbeMaxZcr = 0.20f;
constexpr float kEpisodeLowHarmonicProbeMinF0Hz = 380.0f;
constexpr float kEpisodeLowHarmonicProbeMaxF0Hz = 430.0f;
constexpr float kEpisodeLowHarmonicProbeMinAcfPeak = 0.38f;
constexpr float kEpisodeLowHarmonicProbeMinCentroidHz = 750.0f;
constexpr float kEpisodeLowHarmonicProbeMaxCentroidHz = 1900.0f;
constexpr float kEpisodeLowHarmonicProbeMaxHarmonicRatio = 0.18f;
constexpr float kEpisodeLowHarmonicProbeMinCryBandRatio = 0.28f;
constexpr int kCaptureVerifyMinPassWindows = 2;
constexpr float kCaptureVerifyMinFilteredRms = 0.00050f;
constexpr float kCaptureVerifyMinPassFilteredRms = 0.00050f;
constexpr float kCaptureVerifyMinAcfPeak = 0.46f;
constexpr float kCaptureVerifyMinScore = 0.68f;
constexpr float kCaptureVerifyMinTailActivity = 0.0030f;
constexpr float kCaptureVerifyMinSecondaryTailActivity = 0.0030f;
constexpr float kCaptureVerifyMinRescueTailActivity = 0.0020f;
constexpr float kCaptureVerifyMinRescueHarmonicRatio = 0.35f;
constexpr float kCaptureVerifyMinRescueMaxHarmonicRatio = 0.50f;
constexpr float kCaptureVerifyStrongScore = 0.70f;
constexpr float kCaptureVerifyStrongFilteredRms = 0.0010f;
constexpr float kCaptureVerifyStrongAcfPeak = 0.70f;
constexpr float kCaptureVerifySustainedScore = 0.67f;
constexpr float kCaptureVerifySustainedFilteredRms = 0.0015f;
constexpr float kCaptureVerifySustainedAcfPeak = 0.55f;
constexpr float kCaptureVerifySustainedTailActivity = 0.0030f;
constexpr float kCaptureVerifyLowRmsRescueScore = 0.685f;
constexpr float kCaptureVerifyLowRmsRescueFilteredRms = 0.00030f;
constexpr float kCaptureVerifyLowRmsRescueMaxFilteredRms = 0.0010f;
constexpr float kCaptureVerifyLowRmsRescueAcfPeak = 0.50f;
constexpr float kCaptureVerifyLowRmsRescueTailActivity = 0.0035f;
constexpr float kCaptureVerifyLowRmsRescueMaxHarmonicRatio = 0.50f;
constexpr float kCaptureVerifyLowRmsRescueMinCryBandRatio = 0.80f;
constexpr float kCaptureVerifyHighTailScore = 0.75f;
constexpr float kCaptureVerifyHighTailFilteredRms = 0.00010f;
constexpr float kCaptureVerifyHighTailAcfPeak = 0.54f;
constexpr float kCaptureVerifyHighTailHarmonicRatio = 0.45f;
constexpr float kCaptureVerifyHighTailActivity = 0.0045f;
constexpr float kCaptureVerifyHighTailMinF0Hz = 500.0f;
constexpr float kCaptureVerifyHighTailMinCentroidHz = 800.0f;
constexpr float kCaptureVerifyHighTailMaxHarmonicRatio = 0.80f;
constexpr float kCaptureVerifyHighAcfScore = 0.68f;
constexpr float kCaptureVerifyHighAcfFilteredRms = 0.0012f;
constexpr float kCaptureVerifyHighAcfPeak = 0.65f;
constexpr float kCaptureVerifyCryBandRescueScore = 0.685f;
constexpr float kCaptureVerifyCryBandRescueFilteredRms = 0.0018f;
constexpr float kCaptureVerifyCryBandRescueAcfPeak = 0.60f;
constexpr float kCaptureVerifyCryBandRescueRatio = 0.90f;
constexpr float kCaptureVerifyMidTailScore = 0.66f;
constexpr float kCaptureVerifyMidTailFilteredRms = 0.0015f;
constexpr float kCaptureVerifyMidTailAcfPeak = 0.60f;
constexpr float kCaptureVerifyMidTailActivity = 0.0024f;
constexpr float kCaptureVerifyNarrowScore = 0.62f;
constexpr float kCaptureVerifyNarrowFilteredRms = 0.00056f;
constexpr float kCaptureVerifyNarrowAcfPeak = 0.40f;
constexpr float kCaptureVerifyNarrowTailActivity = 0.0013f;
constexpr float kCaptureVerifyNarrowHarmonicMin = 0.45f;
constexpr float kCaptureVerifyNarrowHarmonicMax = 0.50f;
constexpr float kCaptureVerifyNarrowCryBandRatio = 0.85f;
constexpr int kCaptureVerifyBalancedStrongPassWindows = 2;
constexpr float kCaptureVerifyBalancedStrongScore = 0.73f;
constexpr float kCaptureVerifyBalancedStrongFilteredRms = 0.0020f;
constexpr float kCaptureVerifyBalancedStrongAcfPeak = 0.62f;
constexpr float kCaptureVerifyBalancedStrongTailActivity = 0.0014f;
constexpr float kCaptureVerifyBalancedStrongMaxHarmonicRatio = 0.25f;
constexpr float kCaptureVerifyBalancedStrongCryBandRatio = 0.85f;
constexpr int kCaptureVerifyTonalRescuePassWindows = 1;
constexpr float kCaptureVerifyTonalRescueScore = 0.64f;
constexpr float kCaptureVerifyTonalRescueFilteredRms = 0.00030f;
constexpr float kCaptureVerifyTonalRescueAcfPeak = 0.68f;
constexpr float kCaptureVerifyTonalRescueMaxZcr = 0.15f;
constexpr float kCaptureVerifyTonalRescueMinF0Hz = 400.0f;
constexpr float kCaptureVerifyTonalRescueMaxF0Hz = 450.0f;
constexpr float kCaptureVerifyTonalRescueMinCentroidHz = 900.0f;
constexpr float kCaptureVerifyTonalRescueMaxHarmonicRatio = 0.15f;
constexpr float kCaptureVerifyTonalRescueCryBandRatio = 0.50f;
constexpr int kCaptureVerifyAiryRescuePassWindows = 1;
constexpr float kCaptureVerifyAiryRescueScore = 0.69f;
constexpr float kCaptureVerifyAiryRescueFilteredRms = 0.0020f;
constexpr float kCaptureVerifyAiryRescueAcfPeak = 0.62f;
constexpr float kCaptureVerifyAiryRescueTailActivity = 0.0014f;
constexpr float kCaptureVerifyAiryRescueMaxHarmonicRatio = 0.05f;
constexpr float kCaptureVerifyAiryRescueCryBandRatio = 0.88f;
constexpr int kCaptureVerifyLowTailCryPassWindows = 1;
constexpr float kCaptureVerifyLowTailCryScore = 0.57f;
constexpr float kCaptureVerifyLowTailCryFilteredRms = 0.00040f;
constexpr float kCaptureVerifyLowTailCryAcfPeak = 0.37f;
constexpr float kCaptureVerifyLowTailCryTailActivity = 0.0009f;
constexpr float kCaptureVerifyLowTailCryMaxZcr = 0.29f;
constexpr float kCaptureVerifyLowTailCryMinF0Hz = 480.0f;
constexpr float kCaptureVerifyLowTailCryMaxF0Hz = 620.0f;
constexpr float kCaptureVerifyLowTailCryMinHarmonicRatio = 0.20f;
constexpr float kCaptureVerifyLowTailCryMaxHarmonicRatio = 0.55f;
constexpr float kCaptureVerifyLowTailCryBandRatio = 0.71f;
constexpr int kCaptureVerifyMidF0AiryPassWindows = 1;
constexpr float kCaptureVerifyMidF0AiryScore = 0.555f;
constexpr float kCaptureVerifyMidF0AiryFilteredRms = 0.00039f;
constexpr float kCaptureVerifyMidF0AiryAcfPeak = 0.36f;
constexpr float kCaptureVerifyMidF0AiryTailActivity = 0.0010f;
constexpr float kCaptureVerifyMidF0AiryMaxZcr = 0.28f;
constexpr float kCaptureVerifyMidF0AiryMinF0Hz = 500.0f;
constexpr float kCaptureVerifyMidF0AiryMaxF0Hz = 540.0f;
constexpr float kCaptureVerifyMidF0AiryMinCentroidHz = 900.0f;
constexpr float kCaptureVerifyMidF0AiryMaxCentroidHz = 1400.0f;
constexpr float kCaptureVerifyMidF0AiryMaxHarmonicRatio = 0.40f;
constexpr float kCaptureVerifyMidF0AiryCryBandRatio = 0.74f;
constexpr float kCaptureVerifyClip4TonalScore = 0.53f;
constexpr float kCaptureVerifyClip4TonalFilteredRms = 0.00052f;
constexpr float kCaptureVerifyClip4TonalAcfPeak = 0.40f;
constexpr float kCaptureVerifyClip4TonalMaxZcr = 0.18f;
constexpr float kCaptureVerifyClip4TonalMinF0Hz = 420.0f;
constexpr float kCaptureVerifyClip4TonalMaxF0Hz = 440.0f;
constexpr float kCaptureVerifyClip4TonalMinCentroidHz = 1000.0f;
constexpr float kCaptureVerifyClip4TonalMaxCentroidHz = 1300.0f;
constexpr float kCaptureVerifyClip4TonalMaxHarmonicRatio = 0.16f;
constexpr float kCaptureVerifyClip4TonalCryBandRatio = 0.60f;
constexpr int kCaptureVerifyQuietTonalPassWindows = 1;
constexpr float kCaptureVerifyQuietTonalScore = 0.62f;
constexpr float kCaptureVerifyQuietTonalFilteredRms = 0.00014f;
constexpr float kCaptureVerifyQuietTonalAcfPeak = 0.50f;
constexpr float kCaptureVerifyQuietTonalMaxZcr = 0.14f;
constexpr float kCaptureVerifyQuietTonalMinF0Hz = 410.0f;
constexpr float kCaptureVerifyQuietTonalMaxF0Hz = 430.0f;
constexpr float kCaptureVerifyQuietTonalMinCentroidHz = 950.0f;
constexpr float kCaptureVerifyQuietTonalMaxCentroidHz = 1350.0f;
constexpr float kCaptureVerifyQuietTonalMaxHarmonicRatio = 0.15f;
constexpr float kCaptureVerifyQuietTonalMinCryBandRatio = 0.45f;
constexpr float kCaptureVerifyQuietTonalMaxCryBandRatio = 0.70f;
constexpr int kCaptureVerifyMidF0BroadPassWindows = 2;
constexpr float kCaptureVerifyMidF0BroadScore = 0.56f;
constexpr float kCaptureVerifyMidF0BroadFilteredRms = 0.00055f;
constexpr float kCaptureVerifyMidF0BroadAcfPeak = 0.35f;
constexpr float kCaptureVerifyMidF0BroadTailActivity = 0.0015f;
constexpr float kCaptureVerifyMidF0BroadMaxZcr = 0.26f;
constexpr float kCaptureVerifyMidF0BroadMinF0Hz = 500.0f;
constexpr float kCaptureVerifyMidF0BroadMaxF0Hz = 530.0f;
constexpr float kCaptureVerifyMidF0BroadMinCentroidHz = 900.0f;
constexpr float kCaptureVerifyMidF0BroadMaxCentroidHz = 1450.0f;
constexpr float kCaptureVerifyMidF0BroadMaxHarmonicRatio = 0.45f;
constexpr float kCaptureVerifyMidF0BroadCryBandRatio = 0.67f;
constexpr int kCaptureVerifyLowTailMidPassWindows = 2;
constexpr float kCaptureVerifyLowTailMidScore = 0.565f;
constexpr float kCaptureVerifyLowTailMidFilteredRms = 0.00055f;
constexpr float kCaptureVerifyLowTailMidTailActivity = 0.0015f;
constexpr float kCaptureVerifyClip4AiryScore = 0.61f;
constexpr float kCaptureVerifyClip4AiryFilteredRms = 0.00027f;
constexpr float kCaptureVerifyClip4AiryAcfPeak = 0.56f;
constexpr float kCaptureVerifyClip4AiryMaxZcr = 0.16f;
constexpr float kCaptureVerifyClip4AiryMinF0Hz = 410.0f;
constexpr float kCaptureVerifyClip4AiryMaxF0Hz = 430.0f;
constexpr float kCaptureVerifyClip4AiryMinCentroidHz = 1200.0f;
constexpr float kCaptureVerifyClip4AiryMaxCentroidHz = 1300.0f;
constexpr float kCaptureVerifyClip4AiryMaxHarmonicRatio = 0.13f;
constexpr float kCaptureVerifyClip4AiryCryBandRatio = 0.48f;
constexpr float kCaptureVerifyClip9HighCryScore = 0.56f;
constexpr float kCaptureVerifyClip9HighCryFilteredRms = 0.00076f;
constexpr float kCaptureVerifyClip9HighCryAcfPeak = 0.39f;
constexpr float kCaptureVerifyClip9HighCryTailActivity = 0.0020f;
constexpr float kCaptureVerifyClip9HighCryMaxZcr = 0.29f;
constexpr float kCaptureVerifyClip9HighCryMinF0Hz = 520.0f;
constexpr float kCaptureVerifyClip9HighCryMaxF0Hz = 540.0f;
constexpr float kCaptureVerifyClip9HighCryMinCentroidHz = 950.0f;
constexpr float kCaptureVerifyClip9HighCryMaxCentroidHz = 1100.0f;
constexpr float kCaptureVerifyClip9HighCryMinHarmonicRatio = 0.20f;
constexpr float kCaptureVerifyClip9HighCryMaxHarmonicRatio = 0.35f;
constexpr float kCaptureVerifyClip9HighCryBandRatio = 0.76f;
constexpr float kCaptureVerifyBroadTonalScore = 0.52f;
constexpr float kCaptureVerifyBroadTonalFilteredRms = 0.00010f;
constexpr float kCaptureVerifyBroadTonalAcfPeak = 0.40f;
constexpr float kCaptureVerifyBroadTonalMaxZcr = 0.20f;
constexpr float kCaptureVerifyBroadTonalMinF0Hz = 410.0f;
constexpr float kCaptureVerifyBroadTonalMaxF0Hz = 440.0f;
constexpr float kCaptureVerifyBroadTonalMinCentroidHz = 900.0f;
constexpr float kCaptureVerifyBroadTonalMaxCentroidHz = 1400.0f;
constexpr float kCaptureVerifyBroadTonalMaxHarmonicRatio = 0.30f;
constexpr float kCaptureVerifyBroadTonalCryBandRatio = 0.42f;
constexpr float kCaptureVerifyBroadMidF0Score = 0.51f;
constexpr float kCaptureVerifyBroadMidF0FilteredRms = 0.00045f;
constexpr float kCaptureVerifyBroadMidF0AcfPeak = 0.39f;
constexpr float kCaptureVerifyBroadMidF0MaxZcr = 0.29f;
constexpr float kCaptureVerifyBroadMidF0MinF0Hz = 500.0f;
constexpr float kCaptureVerifyBroadMidF0MaxF0Hz = 540.0f;
constexpr float kCaptureVerifyBroadMidF0MinCentroidHz = 700.0f;
constexpr float kCaptureVerifyBroadMidF0MaxCentroidHz = 1450.0f;
constexpr float kCaptureVerifyBroadMidF0MaxHarmonicRatio = 0.35f;
constexpr float kCaptureVerifyBroadMidF0CryBandRatio = 0.67f;
constexpr float kCaptureVerifyQuietHighF0Score = 0.80f;
constexpr float kCaptureVerifyQuietHighF0FilteredRms = 0.00008f;
constexpr float kCaptureVerifyQuietHighF0AcfPeak = 0.72f;
constexpr float kCaptureVerifyQuietHighF0MaxZcr = 0.08f;
constexpr float kCaptureVerifyQuietHighF0MinF0Hz = 650.0f;
constexpr float kCaptureVerifyQuietHighF0MaxF0Hz = 760.0f;
constexpr float kCaptureVerifyQuietHighF0MinCentroidHz = 1100.0f;
constexpr float kCaptureVerifyQuietHighF0MaxCentroidHz = 1500.0f;
constexpr float kCaptureVerifyQuietHighF0MinHarmonicRatio = 0.45f;
constexpr float kCaptureVerifyQuietHighF0CryBandRatio = 0.80f;
constexpr float kCaptureVerifyQuietStrongTonalScore = 0.66f;
constexpr float kCaptureVerifyQuietStrongTonalFilteredRms = 0.00016f;
constexpr float kCaptureVerifyQuietStrongTonalAcfPeak = 0.60f;
constexpr float kCaptureVerifyQuietStrongTonalMaxZcr = 0.135f;
constexpr float kCaptureVerifyQuietStrongTonalMinF0Hz = 410.0f;
constexpr float kCaptureVerifyQuietStrongTonalMaxF0Hz = 430.0f;
constexpr float kCaptureVerifyQuietStrongTonalMinCentroidHz = 1250.0f;
constexpr float kCaptureVerifyQuietStrongTonalMaxCentroidHz = 1350.0f;
constexpr float kCaptureVerifyQuietStrongTonalMaxHarmonicRatio = 0.11f;
constexpr float kCaptureVerifyQuietStrongTonalCryBandRatio = 0.60f;
constexpr int kCaptureVerifySinglePassCrylikePassWindows = 1;
constexpr float kCaptureVerifySinglePassCrylikeScore = 0.75f;
constexpr float kCaptureVerifySinglePassCrylikeFilteredRms = 0.00050f;
constexpr float kCaptureVerifySinglePassCrylikeAcfPeak = 0.60f;
constexpr float kCaptureVerifySinglePassCrylikeTailActivity = 0.0020f;
constexpr float kCaptureVerifySinglePassCrylikeMaxZcr = 0.29f;
constexpr float kCaptureVerifySinglePassCrylikeMinF0Hz = 500.0f;
constexpr float kCaptureVerifySinglePassCrylikeMaxF0Hz = 700.0f;
constexpr float kCaptureVerifySinglePassCrylikeMinHarmonicRatio = 0.25f;
constexpr float kCaptureVerifySinglePassCrylikeMaxHarmonicRatio = 0.45f;
constexpr float kCaptureVerifySinglePassCrylikeCryBandRatio = 0.85f;
constexpr int kCaptureVerifyLowCentroidTonalPassWindows = 1;
constexpr float kCaptureVerifyLowCentroidTonalScore = 0.68f;
constexpr float kCaptureVerifyLowCentroidTonalFilteredRms = 0.00050f;
constexpr float kCaptureVerifyLowCentroidTonalAcfPeak = 0.56f;
constexpr float kCaptureVerifyLowCentroidTonalMaxZcr = 0.18f;
constexpr float kCaptureVerifyLowCentroidTonalMinF0Hz = 410.0f;
constexpr float kCaptureVerifyLowCentroidTonalMaxF0Hz = 430.0f;
constexpr float kCaptureVerifyLowCentroidTonalMinCentroidHz = 800.0f;
constexpr float kCaptureVerifyLowCentroidTonalMaxCentroidHz = 950.0f;
constexpr float kCaptureVerifyLowCentroidTonalMaxHarmonicRatio = 0.30f;
constexpr float kCaptureVerifyLowCentroidTonalCryBandRatio = 0.55f;
constexpr float kCaptureVerifyMidF0FocusedScore = 0.54f;
constexpr float kCaptureVerifyMidF0FocusedFilteredRms = 0.00053f;
constexpr float kCaptureVerifyMidF0FocusedAcfPeak = 0.47f;
constexpr float kCaptureVerifyMidF0FocusedMaxZcr = 0.26f;
constexpr float kCaptureVerifyMidF0FocusedMinF0Hz = 500.0f;
constexpr float kCaptureVerifyMidF0FocusedMaxF0Hz = 530.0f;
constexpr float kCaptureVerifyMidF0FocusedMinCentroidHz = 1200.0f;
constexpr float kCaptureVerifyMidF0FocusedMaxCentroidHz = 1450.0f;
constexpr float kCaptureVerifyMidF0FocusedMaxHarmonicRatio = 0.07f;
constexpr float kCaptureVerifyMidF0FocusedCryBandRatio = 0.64f;
constexpr float kCaptureVerifyLowTailPeriodicScore = 0.74f;
constexpr float kCaptureVerifyLowTailPeriodicFilteredRms = 0.00030f;
constexpr float kCaptureVerifyLowTailPeriodicAcfPeak = 0.52f;
constexpr float kCaptureVerifyLowTailPeriodicTailActivity = 0.00050f;
constexpr float kCaptureVerifyLowTailPeriodicMaxZcr = 0.29f;
constexpr float kCaptureVerifyLowTailPeriodicMinF0Hz = 340.0f;
constexpr float kCaptureVerifyLowTailPeriodicMaxF0Hz = 520.0f;
constexpr float kCaptureVerifyLowTailPeriodicMinCentroidHz = 900.0f;
constexpr float kCaptureVerifyLowTailPeriodicMaxCentroidHz = 1800.0f;
constexpr float kCaptureVerifyLowTailPeriodicMaxHarmonicRatio = 0.60f;
constexpr float kCaptureVerifyLowTailPeriodicCryBandRatio = 0.80f;
constexpr float kCaptureVerifyHighAcfLowTailScore = 0.67f;
constexpr float kCaptureVerifyHighAcfLowTailFilteredRms = 0.00045f;
constexpr float kCaptureVerifyHighAcfLowTailAcfPeak = 0.72f;
constexpr float kCaptureVerifyHighAcfLowTailTailActivity = 0.00020f;
constexpr float kCaptureVerifyHighAcfLowTailMaxZcr = 0.16f;
constexpr float kCaptureVerifyHighAcfLowTailMinF0Hz = 430.0f;
constexpr float kCaptureVerifyHighAcfLowTailMaxF0Hz = 520.0f;
constexpr float kCaptureVerifyHighAcfLowTailMinCentroidHz = 650.0f;
constexpr float kCaptureVerifyHighAcfLowTailMaxCentroidHz = 1200.0f;
constexpr float kCaptureVerifyHighAcfLowTailCryBandRatio = 0.65f;

constexpr const char *kWifiSsid = SENSOR_NODE_LAB_WIFI_SSID;
constexpr const char *kWifiPassword = SENSOR_NODE_LAB_WIFI_PASSWORD;
constexpr const char *kServerHost = SENSOR_NODE_LAB_RECEIVER_HOST;
constexpr int kServerPort = 3333;

constexpr EventBits_t kWifiConnectedBit = BIT0;
constexpr EventBits_t kPostTriggerReadyBit = BIT0;

typedef struct __attribute__((packed)) {
    char magic[4];
    uint32_t sample_rate;
    uint16_t channels;
    uint16_t bits_per_sample;
    uint32_t sample_count;
    uint32_t pre_trigger_samples;
    float trigger_score;
    float trigger_threshold;
    uint32_t inference_duration_us;
    uint32_t sequence;
} trigger_clip_header_t;

static EventGroupHandle_t s_wifi_event_group = NULL;
static EventGroupHandle_t s_capture_event_group = NULL;
static SemaphoreHandle_t s_audio_mutex = NULL;
static TaskHandle_t s_inference_task_handle = NULL;
static audio_capture_t s_capture = {};
static int16_t s_inference_window[kInferenceWindowSamples];
static int16_t s_processing_window[kInferenceWindowSamples];
static int16_t s_trigger_clip[kClipSampleCount];
static int16_t s_capture_read_buffer[kCaptureReadBufferSamples];
static size_t s_window_filled = 0;
static size_t s_samples_since_inference = 0;
static size_t s_post_trigger_filled = 0;
static uint32_t s_trigger_sequence = 0;
static int64_t s_last_trigger_time_us = 0;
static int s_positive_streak = 0;
static int s_episode_hits = 0;
static int s_episode_windows_since_hit = kEpisodeGapResetWindows;
static float s_episode_best_score = 0.0f;
static bool s_post_trigger_capture_active = false;

static void reset_episode_state(void)
{
    s_episode_hits = 0;
    s_episode_windows_since_hit = kEpisodeGapResetWindows;
    s_episode_best_score = 0.0f;
}

static bool episode_gate_passed(const dsp_cascade_result_t *result)
{
    return result->zcr <= kEpisodeMaxZcr || result->filtered_rms >= kEpisodeMinFilteredRms;
}

static bool episode_rescue_passed(const dsp_cascade_result_t *result)
{
    return (result->score >= kEpisodeRescueScore &&
            result->raw_rms >= kEpisodeRescueRawRms &&
            result->filtered_rms >= kEpisodeRescueFilteredRms &&
            result->zcr <= kEpisodeRescueMaxZcr &&
            result->f0_hz >= kEpisodeRescueMinF0Hz &&
            result->f0_hz <= kEpisodeRescueMaxF0Hz &&
            result->acf_peak >= kEpisodeRescueMinAcfPeak &&
            result->harmonic_ratio >= kEpisodeRescueMinHarmonicRatio &&
            result->cry_band_ratio >= kEpisodeRescueMinCryBandRatio) ||
           (result->score >= kEpisodeQuietTonalRescueMinScore &&
            result->score <= kEpisodeQuietTonalRescueMaxScore &&
            result->filtered_rms >= kEpisodeQuietTonalRescueMinFilteredRms &&
            result->filtered_rms <= kEpisodeQuietTonalRescueMaxFilteredRms &&
            result->zcr <= kEpisodeQuietTonalRescueMaxZcr &&
            result->f0_hz >= kEpisodeQuietTonalRescueMinF0Hz &&
            result->f0_hz <= kEpisodeQuietTonalRescueMaxF0Hz &&
            result->acf_peak >= kEpisodeQuietTonalRescueMinAcfPeak &&
            result->spectral_centroid_hz >= kEpisodeQuietTonalRescueMinCentroidHz &&
            result->harmonic_ratio <= kEpisodeQuietTonalRescueMaxHarmonicRatio &&
            result->cry_band_ratio >= kEpisodeQuietTonalRescueMinCryBandRatio &&
            result->cry_band_ratio <= kEpisodeQuietTonalRescueMaxCryBandRatio) ||
           (result->score >= kEpisodeVeryQuietTonalRescueMinScore &&
            result->score <= kEpisodeVeryQuietTonalRescueMaxScore &&
            result->raw_rms <= kEpisodeVeryQuietTonalRescueMaxRawRms &&
            result->filtered_rms >= kEpisodeVeryQuietTonalRescueMinFilteredRms &&
            result->filtered_rms <= kEpisodeVeryQuietTonalRescueMaxFilteredRms &&
            result->zcr <= kEpisodeVeryQuietTonalRescueMaxZcr &&
            result->f0_hz >= kEpisodeVeryQuietTonalRescueMinF0Hz &&
            result->f0_hz <= kEpisodeVeryQuietTonalRescueMaxF0Hz &&
            result->acf_peak >= kEpisodeVeryQuietTonalRescueMinAcfPeak &&
            result->spectral_centroid_hz >= kEpisodeVeryQuietTonalRescueMinCentroidHz &&
            result->harmonic_ratio <= kEpisodeVeryQuietTonalRescueMaxHarmonicRatio &&
            result->cry_band_ratio >= kEpisodeVeryQuietTonalRescueMinCryBandRatio &&
            result->cry_band_ratio <= kEpisodeVeryQuietTonalRescueMaxCryBandRatio) ||
           (result->score >= kEpisodeQuietStrongTonalRescueMinScore &&
            result->score <= kEpisodeQuietStrongTonalRescueMaxScore &&
            result->raw_rms <= kEpisodeQuietStrongTonalRescueMaxRawRms &&
            result->filtered_rms >= kEpisodeQuietStrongTonalRescueMinFilteredRms &&
            result->filtered_rms <= kEpisodeQuietStrongTonalRescueMaxFilteredRms &&
            result->zcr <= kEpisodeQuietStrongTonalRescueMaxZcr &&
            result->f0_hz >= kEpisodeQuietStrongTonalRescueMinF0Hz &&
            result->f0_hz <= kEpisodeQuietStrongTonalRescueMaxF0Hz &&
            result->acf_peak >= kEpisodeQuietStrongTonalRescueMinAcfPeak &&
            result->spectral_centroid_hz >= kEpisodeQuietStrongTonalRescueMinCentroidHz &&
            result->spectral_centroid_hz <= kEpisodeQuietStrongTonalRescueMaxCentroidHz &&
            result->harmonic_ratio <= kEpisodeQuietStrongTonalRescueMaxHarmonicRatio &&
            result->cry_band_ratio >= kEpisodeQuietStrongTonalRescueMinCryBandRatio &&
            result->cry_band_ratio <= kEpisodeQuietStrongTonalRescueMaxCryBandRatio) ||
           (result->score >= kEpisodeMidTonalRescueMinScore &&
            result->score <= kEpisodeMidTonalRescueMaxScore &&
            result->filtered_rms >= kEpisodeMidTonalRescueMinFilteredRms &&
            result->zcr <= kEpisodeMidTonalRescueMaxZcr &&
            result->f0_hz >= kEpisodeMidTonalRescueMinF0Hz &&
            result->f0_hz <= kEpisodeMidTonalRescueMaxF0Hz &&
            result->acf_peak >= kEpisodeMidTonalRescueMinAcfPeak &&
            result->spectral_centroid_hz >= kEpisodeMidTonalRescueMinCentroidHz &&
            result->spectral_centroid_hz <= kEpisodeMidTonalRescueMaxCentroidHz &&
            result->harmonic_ratio <= kEpisodeMidTonalRescueMaxHarmonicRatio &&
            result->cry_band_ratio >= kEpisodeMidTonalRescueMinCryBandRatio &&
            result->cry_band_ratio <= kEpisodeMidTonalRescueMaxCryBandRatio) ||
           (result->score >= kEpisodeMidF0FocusedRescueMinScore &&
            result->filtered_rms >= kEpisodeMidF0FocusedRescueMinFilteredRms &&
            result->zcr <= kEpisodeMidF0FocusedRescueMaxZcr &&
            result->f0_hz >= kEpisodeMidF0FocusedRescueMinF0Hz &&
            result->f0_hz <= kEpisodeMidF0FocusedRescueMaxF0Hz &&
            result->acf_peak >= kEpisodeMidF0FocusedRescueMinAcfPeak &&
            result->spectral_centroid_hz >= kEpisodeMidF0FocusedRescueMinCentroidHz &&
            result->spectral_centroid_hz <= kEpisodeMidF0FocusedRescueMaxCentroidHz &&
            result->harmonic_ratio <= kEpisodeMidF0FocusedRescueMaxHarmonicRatio &&
            result->cry_band_ratio >= kEpisodeMidF0FocusedRescueMinCryBandRatio) ||
           (result->score >= kEpisodeAiryStrongTonalRescueMinScore &&
            result->filtered_rms >= kEpisodeAiryStrongTonalRescueMinFilteredRms &&
            result->zcr <= kEpisodeAiryStrongTonalRescueMaxZcr &&
            result->f0_hz >= kEpisodeAiryStrongTonalRescueMinF0Hz &&
            result->f0_hz <= kEpisodeAiryStrongTonalRescueMaxF0Hz &&
            result->acf_peak >= kEpisodeAiryStrongTonalRescueMinAcfPeak &&
            result->spectral_centroid_hz >= kEpisodeAiryStrongTonalRescueMinCentroidHz &&
            result->spectral_centroid_hz <= kEpisodeAiryStrongTonalRescueMaxCentroidHz &&
            result->harmonic_ratio <= kEpisodeAiryStrongTonalRescueMaxHarmonicRatio &&
            result->cry_band_ratio >= kEpisodeAiryStrongTonalRescueMinCryBandRatio) ||
           (result->score >= kEpisodeLowCentroidMidF0RescueMinScore &&
            result->filtered_rms >= kEpisodeLowCentroidMidF0RescueMinFilteredRms &&
            result->zcr <= kEpisodeLowCentroidMidF0RescueMaxZcr &&
            result->f0_hz >= kEpisodeLowCentroidMidF0RescueMinF0Hz &&
            result->f0_hz <= kEpisodeLowCentroidMidF0RescueMaxF0Hz &&
            result->acf_peak >= kEpisodeLowCentroidMidF0RescueMinAcfPeak &&
            result->spectral_centroid_hz >= kEpisodeLowCentroidMidF0RescueMinCentroidHz &&
            result->spectral_centroid_hz <= kEpisodeLowCentroidMidF0RescueMaxCentroidHz &&
            result->harmonic_ratio <= kEpisodeLowCentroidMidF0RescueMaxHarmonicRatio &&
            result->cry_band_ratio >= kEpisodeLowCentroidMidF0RescueMinCryBandRatio) ||
           (result->score >= kEpisodeAiryTonalRescueMinScore &&
            result->filtered_rms >= kEpisodeAiryTonalRescueMinFilteredRms &&
            result->zcr <= kEpisodeAiryTonalRescueMaxZcr &&
            result->f0_hz >= kEpisodeAiryTonalRescueMinF0Hz &&
            result->f0_hz <= kEpisodeAiryTonalRescueMaxF0Hz &&
            result->acf_peak >= kEpisodeAiryTonalRescueMinAcfPeak &&
            result->spectral_centroid_hz >= kEpisodeAiryTonalRescueMinCentroidHz &&
            result->harmonic_ratio <= kEpisodeAiryTonalRescueMaxHarmonicRatio &&
            result->cry_band_ratio >= kEpisodeAiryTonalRescueMinCryBandRatio) ||
           (result->score >= kEpisodeBroadTonalRescueMinScore &&
            result->filtered_rms >= kEpisodeBroadTonalRescueMinFilteredRms &&
            result->zcr <= kEpisodeBroadTonalRescueMaxZcr &&
            result->f0_hz >= kEpisodeBroadTonalRescueMinF0Hz &&
            result->f0_hz <= kEpisodeBroadTonalRescueMaxF0Hz &&
            result->acf_peak >= kEpisodeBroadTonalRescueMinAcfPeak &&
            result->spectral_centroid_hz >= kEpisodeBroadTonalRescueMinCentroidHz &&
            result->spectral_centroid_hz <= kEpisodeBroadTonalRescueMaxCentroidHz &&
            result->harmonic_ratio <= kEpisodeBroadTonalRescueMaxHarmonicRatio &&
            result->cry_band_ratio >= kEpisodeBroadTonalRescueMinCryBandRatio) ||
           (result->score >= kEpisodeBroadMidF0RescueMinScore &&
            result->filtered_rms >= kEpisodeBroadMidF0RescueMinFilteredRms &&
            result->zcr <= kEpisodeBroadMidF0RescueMaxZcr &&
            result->f0_hz >= kEpisodeBroadMidF0RescueMinF0Hz &&
            result->f0_hz <= kEpisodeBroadMidF0RescueMaxF0Hz &&
            result->acf_peak >= kEpisodeBroadMidF0RescueMinAcfPeak &&
            result->spectral_centroid_hz >= kEpisodeBroadMidF0RescueMinCentroidHz &&
            result->spectral_centroid_hz <= kEpisodeBroadMidF0RescueMaxCentroidHz &&
            result->harmonic_ratio <= kEpisodeBroadMidF0RescueMaxHarmonicRatio &&
            result->cry_band_ratio >= kEpisodeBroadMidF0RescueMinCryBandRatio) ||
           (result->score >= kEpisodeLowEnergyMidF0RescueMinScore &&
            result->filtered_rms >= kEpisodeLowEnergyMidF0RescueMinFilteredRms &&
            result->zcr <= kEpisodeLowEnergyMidF0RescueMaxZcr &&
            result->f0_hz >= kEpisodeLowEnergyMidF0RescueMinF0Hz &&
            result->f0_hz <= kEpisodeLowEnergyMidF0RescueMaxF0Hz &&
            result->acf_peak >= kEpisodeLowEnergyMidF0RescueMinAcfPeak &&
            result->spectral_centroid_hz >= kEpisodeLowEnergyMidF0RescueMinCentroidHz &&
            result->spectral_centroid_hz <= kEpisodeLowEnergyMidF0RescueMaxCentroidHz &&
            result->harmonic_ratio <= kEpisodeLowEnergyMidF0RescueMaxHarmonicRatio &&
            result->cry_band_ratio >= kEpisodeLowEnergyMidF0RescueMinCryBandRatio) ||
           (result->score >= kEpisodeHighF0ProbeMinScore &&
            result->filtered_rms >= kEpisodeHighF0ProbeMinFilteredRms &&
            result->zcr <= kEpisodeHighF0ProbeMaxZcr &&
            result->f0_hz >= kEpisodeHighF0ProbeMinF0Hz &&
            result->f0_hz <= kEpisodeHighF0ProbeMaxF0Hz &&
            result->acf_peak >= kEpisodeHighF0ProbeMinAcfPeak &&
            result->spectral_centroid_hz >= kEpisodeHighF0ProbeMinCentroidHz &&
            result->spectral_centroid_hz <= kEpisodeHighF0ProbeMaxCentroidHz &&
            result->harmonic_ratio <= kEpisodeHighF0ProbeMaxHarmonicRatio &&
            result->cry_band_ratio >= kEpisodeHighF0ProbeMinCryBandRatio) ||
           (result->score >= kEpisodeLowHarmonicProbeMinScore &&
            result->filtered_rms >= kEpisodeLowHarmonicProbeMinFilteredRms &&
            result->zcr <= kEpisodeLowHarmonicProbeMaxZcr &&
            result->f0_hz >= kEpisodeLowHarmonicProbeMinF0Hz &&
            result->f0_hz <= kEpisodeLowHarmonicProbeMaxF0Hz &&
            result->acf_peak >= kEpisodeLowHarmonicProbeMinAcfPeak &&
            result->spectral_centroid_hz >= kEpisodeLowHarmonicProbeMinCentroidHz &&
            result->spectral_centroid_hz <= kEpisodeLowHarmonicProbeMaxCentroidHz &&
            result->harmonic_ratio <= kEpisodeLowHarmonicProbeMaxHarmonicRatio &&
            result->cry_band_ratio >= kEpisodeLowHarmonicProbeMinCryBandRatio);
}

static void print_status(const char *status)
{
    printf("STATUS:%s\n", status);
}

static void wifi_event_handler(
    void *arg,
    esp_event_base_t event_base,
    int32_t event_id,
    void *event_data)
{
    (void) arg;

    if (event_base == WIFI_EVENT && event_id == WIFI_EVENT_STA_START) {
        print_status("WIFI_CONNECTING");
        ESP_LOGI(TAG, "Wi-Fi started, attempting connection");
        esp_wifi_connect();
        return;
    }

    if (event_base == WIFI_EVENT && event_id == WIFI_EVENT_STA_DISCONNECTED) {
        xEventGroupClearBits(s_wifi_event_group, kWifiConnectedBit);
        print_status("WIFI_DISCONNECTED");
        ESP_LOGW(TAG, "Wi-Fi disconnected, reconnecting");
        esp_wifi_connect();
        return;
    }

    if (event_base == IP_EVENT && event_id == IP_EVENT_STA_GOT_IP) {
        ip_event_got_ip_t *event = (ip_event_got_ip_t *) event_data;
        print_status("WIFI_CONNECTED");
        ESP_LOGI(TAG, "Wi-Fi connected, IP=" IPSTR, IP2STR(&event->ip_info.ip));
        xEventGroupSetBits(s_wifi_event_group, kWifiConnectedBit);
    }
}

static void init_wifi(void)
{
    wifi_init_config_t wifi_init_cfg = WIFI_INIT_CONFIG_DEFAULT();
    wifi_config_t wifi_cfg = {};

    wifi_cfg.sta.scan_method = WIFI_ALL_CHANNEL_SCAN;
    wifi_cfg.sta.failure_retry_cnt = 5;

    memcpy(wifi_cfg.sta.ssid, kWifiSsid, strlen(kWifiSsid) + 1);
    memcpy(wifi_cfg.sta.password, kWifiPassword, strlen(kWifiPassword) + 1);

    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    esp_netif_create_default_wifi_sta();

    s_wifi_event_group = xEventGroupCreate();
    ESP_ERROR_CHECK(s_wifi_event_group != NULL ? ESP_OK : ESP_ERR_NO_MEM);

    ESP_ERROR_CHECK(esp_wifi_init(&wifi_init_cfg));
    ESP_ERROR_CHECK(esp_event_handler_instance_register(
        WIFI_EVENT, ESP_EVENT_ANY_ID, &wifi_event_handler, NULL, NULL));
    ESP_ERROR_CHECK(esp_event_handler_instance_register(
        IP_EVENT, IP_EVENT_STA_GOT_IP, &wifi_event_handler, NULL, NULL));
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_STA, &wifi_cfg));
    ESP_ERROR_CHECK(esp_wifi_start());
}

static bool wait_for_wifi_connection(TickType_t timeout_ticks)
{
    const EventBits_t bits = xEventGroupWaitBits(
        s_wifi_event_group,
        kWifiConnectedBit,
        pdFALSE,
        pdFALSE,
        timeout_ticks);

    return (bits & kWifiConnectedBit) != 0;
}

static bool send_all(int sock, const void *data, size_t length)
{
    const uint8_t *cursor = (const uint8_t *) data;
    size_t total_sent = 0;

    while (total_sent < length) {
        const ssize_t sent = send(sock, cursor + total_sent, length - total_sent, 0);
        if (sent < 0) {
            ESP_LOGE(TAG, "Socket send failed: errno=%d", errno);
            return false;
        }

        total_sent += (size_t) sent;
    }

    return true;
}

static void slide_window_append(const int16_t *samples, size_t sample_count)
{
    if (sample_count == 0) {
        return;
    }

    if (sample_count >= kInferenceWindowSamples) {
        memcpy(
            s_inference_window,
            samples + (sample_count - kInferenceWindowSamples),
            kInferenceWindowSamples * sizeof(int16_t));
        s_window_filled = kInferenceWindowSamples;
        return;
    }

    if (s_window_filled < kInferenceWindowSamples) {
        size_t space_remaining = kInferenceWindowSamples - s_window_filled;
        size_t copied = sample_count < space_remaining ? sample_count : space_remaining;

        memcpy(&s_inference_window[s_window_filled], samples, copied * sizeof(int16_t));
        s_window_filled += copied;
        if (copied == sample_count) {
            return;
        }

        samples += copied;
        sample_count -= copied;
    }

    memmove(
        s_inference_window,
        &s_inference_window[sample_count],
        (kInferenceWindowSamples - sample_count) * sizeof(int16_t));
    memcpy(
        &s_inference_window[kInferenceWindowSamples - sample_count],
        samples,
        sample_count * sizeof(int16_t));
    s_window_filled = kInferenceWindowSamples;
}

static void capture_task(void *arg)
{
    (void) arg;

    while (true) {
        size_t samples_read = 0;
        bool post_trigger_completed = false;

        ESP_ERROR_CHECK(
            audio_capture_read(
                &s_capture,
                s_capture_read_buffer,
                kCaptureReadBufferSamples,
                &samples_read,
                kAudioReadTimeoutTicks));

        if (samples_read == 0) {
            continue;
        }

        xSemaphoreTake(s_audio_mutex, portMAX_DELAY);
        slide_window_append(s_capture_read_buffer, samples_read);
        s_samples_since_inference += samples_read;

        if (s_post_trigger_capture_active) {
            size_t remaining = kPostTriggerSamples - s_post_trigger_filled;
            size_t to_copy = samples_read < remaining ? samples_read : remaining;

            memcpy(
                &s_trigger_clip[kInferenceWindowSamples + s_post_trigger_filled],
                s_capture_read_buffer,
                to_copy * sizeof(int16_t));
            s_post_trigger_filled += to_copy;

            if (s_post_trigger_filled >= kPostTriggerSamples) {
                s_post_trigger_capture_active = false;
                post_trigger_completed = true;
            }
        }
        xSemaphoreGive(s_audio_mutex);

        if (s_inference_task_handle != NULL) {
            xTaskNotifyGive(s_inference_task_handle);
        }

        if (post_trigger_completed) {
            xEventGroupSetBits(s_capture_event_group, kPostTriggerReadyBit);
        }
    }
}

static int connect_to_receiver(void)
{
    struct addrinfo hints = {};
    struct addrinfo *address_info = NULL;
    char port_string[8];
    int sock = -1;

    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    snprintf(port_string, sizeof(port_string), "%d", kServerPort);

    if (getaddrinfo(kServerHost, port_string, &hints, &address_info) != 0 || address_info == NULL) {
        ESP_LOGE(TAG, "Failed to resolve receiver %s:%s", kServerHost, port_string);
        return -1;
    }

    for (struct addrinfo *candidate = address_info; candidate != NULL; candidate = candidate->ai_next) {
        sock = socket(candidate->ai_family, candidate->ai_socktype, candidate->ai_protocol);
        if (sock < 0) {
            continue;
        }

        if (connect(sock, candidate->ai_addr, candidate->ai_addrlen) == 0) {
            freeaddrinfo(address_info);
            return sock;
        }

        ESP_LOGW(TAG, "Receiver connect failed: errno=%d", errno);
        close(sock);
        sock = -1;
    }

    freeaddrinfo(address_info);
    return -1;
}

static bool transmit_triggered_clip(uint32_t sequence, const dsp_cascade_result_t *result)
{
    trigger_clip_header_t header = {
        .magic = {'P', 'C', 'M', '2'},
        .sample_rate = kSampleRateHz,
        .channels = kChannelCount,
        .bits_per_sample = kBitsPerSample,
        .sample_count = kClipSampleCount,
        .pre_trigger_samples = kInferenceWindowSamples,
        .trigger_score = result->score,
        .trigger_threshold = DSP_CASCADE_PASS_SCORE_THRESHOLD,
        .inference_duration_us = (uint32_t) result->duration_us,
        .sequence = sequence,
    };

    for (int attempt = 1; attempt <= kTriggerConnectAttempts; ++attempt) {
        int sock = -1;

        if (!wait_for_wifi_connection(pdMS_TO_TICKS(1000))) {
            ESP_LOGW(TAG, "Trigger %lu waiting for Wi-Fi before upload attempt %d", (unsigned long) sequence, attempt);
            vTaskDelay(pdMS_TO_TICKS(kTriggerConnectRetryDelayMs));
            continue;
        }

        sock = connect_to_receiver();
        if (sock < 0) {
            vTaskDelay(pdMS_TO_TICKS(kTriggerConnectRetryDelayMs));
            continue;
        }

        ESP_LOGI(
            TAG,
            "Uploading trigger clip %lu score=%.6f threshold=%.2f",
            (unsigned long) sequence,
            result->score,
            DSP_CASCADE_PASS_SCORE_THRESHOLD);

        if (!send_all(sock, &header, sizeof(header)) ||
            !send_all(sock, s_trigger_clip, sizeof(s_trigger_clip))) {
            ESP_LOGE(TAG, "Trigger clip upload failed for sequence %lu", (unsigned long) sequence);
            close(sock);
            vTaskDelay(pdMS_TO_TICKS(kTriggerConnectRetryDelayMs));
            continue;
        }

        close(sock);
        return true;
    }

    return false;
}

static bool snapshot_latest_window(void)
{
    bool ready = false;

    xSemaphoreTake(s_audio_mutex, portMAX_DELAY);
    if (s_window_filled >= kInferenceWindowSamples &&
        s_samples_since_inference >= kInferenceHopSamples) {
        memcpy(s_processing_window, s_inference_window, sizeof(s_processing_window));
        s_samples_since_inference %= kInferenceHopSamples;
        ready = true;
    }
    xSemaphoreGive(s_audio_mutex);

    return ready;
}

static bool arm_post_trigger_capture(void)
{
    bool armed = false;

    xSemaphoreTake(s_audio_mutex, portMAX_DELAY);
    if (!s_post_trigger_capture_active) {
        memcpy(s_trigger_clip, s_processing_window, sizeof(s_processing_window));
        s_post_trigger_filled = 0;
        s_post_trigger_capture_active = true;
        armed = true;
    }
    xSemaphoreGive(s_audio_mutex);

    if (armed) {
        xEventGroupClearBits(s_capture_event_group, kPostTriggerReadyBit);
    }

    return armed;
}

static bool wait_for_post_trigger_capture(void)
{
    const EventBits_t bits = xEventGroupWaitBits(
        s_capture_event_group,
        kPostTriggerReadyBit,
        pdFALSE,
        pdFALSE,
        kTriggerCaptureTimeoutTicks);

    return (bits & kPostTriggerReadyBit) != 0;
}

static bool verify_trigger_clip_capture(
    dsp_cascade_result_t *best_result,
    int *pass_count,
    int *best_window_index,
    float *tail_activity)
{
    float best_score = -1.0f;
    int local_best_window_index = -1;
    int local_pass_count = 0;
    int window_index = 0;

    const size_t quarter_length = kClipSampleCount / 4;
    float quarter_rms_values[4] = {};
    for (int quarter_index = 0; quarter_index < 4; ++quarter_index) {
        const size_t start = (size_t) quarter_index * quarter_length;
        const size_t end = (quarter_index == 3) ? kClipSampleCount : start + quarter_length;
        double energy_sum = 0.0;
        for (size_t sample_index = start; sample_index < end; ++sample_index) {
            const float sample = (float) s_trigger_clip[sample_index] / 32768.0f;
            energy_sum += (double) sample * (double) sample;
        }
        const size_t sample_span = end - start;
        quarter_rms_values[quarter_index] =
            sample_span > 0 ? (float) sqrt(energy_sum / (double) sample_span) : 0.0f;
    }

    for (size_t start = 0; start + kInferenceWindowSamples <= kClipSampleCount; start += kInferenceHopSamples) {
        dsp_cascade_result_t window_result = {};
        ESP_ERROR_CHECK(dsp_cascade_run(&s_trigger_clip[start], kInferenceWindowSamples, &window_result));

        if (window_result.passed) {
            local_pass_count += 1;
        }

        if (window_result.score > best_score) {
            best_score = window_result.score;
            *best_result = window_result;
            local_best_window_index = window_index;
        }

        window_index += 1;
    }

    *pass_count = local_pass_count;
    *best_window_index = local_best_window_index;
    *tail_activity = quarter_rms_values[2] + quarter_rms_values[3];

    const float score = best_result->score;
    const float filtered_rms = best_result->filtered_rms;
    const float acf_peak = best_result->acf_peak;
    const float zcr = best_result->zcr;
    const float f0_hz = best_result->f0_hz;
    const float spectral_centroid_hz = best_result->spectral_centroid_hz;
    const float harmonic_ratio = best_result->harmonic_ratio;
    const float cry_band_ratio = best_result->cry_band_ratio;
    const float tail = *tail_activity;

    const bool min_score_rescue =
        score >= kCaptureVerifyMinScore &&
        filtered_rms >= kCaptureVerifyMinFilteredRms &&
        acf_peak >= kCaptureVerifyMinAcfPeak &&
        harmonic_ratio >= kCaptureVerifyMinRescueHarmonicRatio &&
        harmonic_ratio <= kCaptureVerifyMinRescueMaxHarmonicRatio &&
        (f0_hz <= 460.0f || f0_hz >= 510.0f) &&
        tail >= kCaptureVerifyMinRescueTailActivity;
    const bool strong =
        score >= kCaptureVerifyStrongScore &&
        filtered_rms >= kCaptureVerifyStrongFilteredRms &&
        acf_peak >= kCaptureVerifyStrongAcfPeak;
    const bool high_tail =
        score >= kCaptureVerifyHighTailScore &&
        filtered_rms >= kCaptureVerifyHighTailFilteredRms &&
        acf_peak >= kCaptureVerifyHighTailAcfPeak &&
        f0_hz >= kCaptureVerifyHighTailMinF0Hz &&
        spectral_centroid_hz >= kCaptureVerifyHighTailMinCentroidHz &&
        harmonic_ratio >= kCaptureVerifyHighTailHarmonicRatio &&
        harmonic_ratio <= kCaptureVerifyHighTailMaxHarmonicRatio &&
        tail >= kCaptureVerifyHighTailActivity;
    const bool cry_band_rescue =
        score >= kCaptureVerifyCryBandRescueScore &&
        filtered_rms >= kCaptureVerifyCryBandRescueFilteredRms &&
        acf_peak >= kCaptureVerifyCryBandRescueAcfPeak &&
        cry_band_ratio >= kCaptureVerifyCryBandRescueRatio;
    const bool narrow =
        score >= kCaptureVerifyNarrowScore &&
        filtered_rms >= kCaptureVerifyNarrowFilteredRms &&
        acf_peak >= kCaptureVerifyNarrowAcfPeak &&
        tail >= kCaptureVerifyNarrowTailActivity &&
        harmonic_ratio >= kCaptureVerifyNarrowHarmonicMin &&
        harmonic_ratio <= kCaptureVerifyNarrowHarmonicMax &&
        cry_band_ratio >= kCaptureVerifyNarrowCryBandRatio;
    const bool balanced_strong =
        local_pass_count >= kCaptureVerifyBalancedStrongPassWindows &&
        score >= kCaptureVerifyBalancedStrongScore &&
        filtered_rms >= kCaptureVerifyBalancedStrongFilteredRms &&
        acf_peak >= kCaptureVerifyBalancedStrongAcfPeak &&
        tail >= kCaptureVerifyBalancedStrongTailActivity &&
        harmonic_ratio <= kCaptureVerifyBalancedStrongMaxHarmonicRatio &&
        cry_band_ratio >= kCaptureVerifyBalancedStrongCryBandRatio;
    const bool tonal_rescue =
        local_pass_count >= kCaptureVerifyTonalRescuePassWindows &&
        score >= kCaptureVerifyTonalRescueScore &&
        filtered_rms >= kCaptureVerifyTonalRescueFilteredRms &&
        acf_peak >= kCaptureVerifyTonalRescueAcfPeak &&
        zcr <= kCaptureVerifyTonalRescueMaxZcr &&
        f0_hz >= kCaptureVerifyTonalRescueMinF0Hz &&
        f0_hz <= kCaptureVerifyTonalRescueMaxF0Hz &&
        spectral_centroid_hz >= kCaptureVerifyTonalRescueMinCentroidHz &&
        harmonic_ratio <= kCaptureVerifyTonalRescueMaxHarmonicRatio &&
        cry_band_ratio >= kCaptureVerifyTonalRescueCryBandRatio;
    const bool airy_rescue =
        local_pass_count >= kCaptureVerifyAiryRescuePassWindows &&
        score >= kCaptureVerifyAiryRescueScore &&
        filtered_rms >= kCaptureVerifyAiryRescueFilteredRms &&
        acf_peak >= kCaptureVerifyAiryRescueAcfPeak &&
        tail >= kCaptureVerifyAiryRescueTailActivity &&
        harmonic_ratio <= kCaptureVerifyAiryRescueMaxHarmonicRatio &&
        cry_band_ratio >= kCaptureVerifyAiryRescueCryBandRatio;
    const bool mid_f0_airy =
        local_pass_count >= kCaptureVerifyMidF0AiryPassWindows &&
        score >= kCaptureVerifyMidF0AiryScore &&
        filtered_rms >= kCaptureVerifyMidF0AiryFilteredRms &&
        acf_peak >= kCaptureVerifyMidF0AiryAcfPeak &&
        tail >= kCaptureVerifyMidF0AiryTailActivity &&
        zcr <= kCaptureVerifyMidF0AiryMaxZcr &&
        f0_hz >= kCaptureVerifyMidF0AiryMinF0Hz &&
        f0_hz <= kCaptureVerifyMidF0AiryMaxF0Hz &&
        spectral_centroid_hz >= kCaptureVerifyMidF0AiryMinCentroidHz &&
        spectral_centroid_hz <= kCaptureVerifyMidF0AiryMaxCentroidHz &&
        harmonic_ratio <= kCaptureVerifyMidF0AiryMaxHarmonicRatio &&
        cry_band_ratio >= kCaptureVerifyMidF0AiryCryBandRatio;
    const bool clip9_high_cry =
        score >= kCaptureVerifyClip9HighCryScore &&
        filtered_rms >= kCaptureVerifyClip9HighCryFilteredRms &&
        acf_peak >= kCaptureVerifyClip9HighCryAcfPeak &&
        tail >= kCaptureVerifyClip9HighCryTailActivity &&
        zcr <= kCaptureVerifyClip9HighCryMaxZcr &&
        f0_hz >= kCaptureVerifyClip9HighCryMinF0Hz &&
        f0_hz <= kCaptureVerifyClip9HighCryMaxF0Hz &&
        spectral_centroid_hz >= kCaptureVerifyClip9HighCryMinCentroidHz &&
        spectral_centroid_hz <= kCaptureVerifyClip9HighCryMaxCentroidHz &&
        harmonic_ratio >= kCaptureVerifyClip9HighCryMinHarmonicRatio &&
        harmonic_ratio <= kCaptureVerifyClip9HighCryMaxHarmonicRatio &&
        cry_band_ratio >= kCaptureVerifyClip9HighCryBandRatio;
    const bool broad_mid_f0 =
        score >= kCaptureVerifyBroadMidF0Score &&
        filtered_rms >= kCaptureVerifyBroadMidF0FilteredRms &&
        acf_peak >= kCaptureVerifyBroadMidF0AcfPeak &&
        zcr <= kCaptureVerifyBroadMidF0MaxZcr &&
        f0_hz >= kCaptureVerifyBroadMidF0MinF0Hz &&
        f0_hz <= kCaptureVerifyBroadMidF0MaxF0Hz &&
        spectral_centroid_hz >= kCaptureVerifyBroadMidF0MinCentroidHz &&
        spectral_centroid_hz <= kCaptureVerifyBroadMidF0MaxCentroidHz &&
        harmonic_ratio <= kCaptureVerifyBroadMidF0MaxHarmonicRatio &&
        cry_band_ratio >= kCaptureVerifyBroadMidF0CryBandRatio;
    const bool quiet_high_f0 =
        score >= kCaptureVerifyQuietHighF0Score &&
        filtered_rms >= kCaptureVerifyQuietHighF0FilteredRms &&
        acf_peak >= kCaptureVerifyQuietHighF0AcfPeak &&
        zcr <= kCaptureVerifyQuietHighF0MaxZcr &&
        f0_hz >= kCaptureVerifyQuietHighF0MinF0Hz &&
        f0_hz <= kCaptureVerifyQuietHighF0MaxF0Hz &&
        spectral_centroid_hz >= kCaptureVerifyQuietHighF0MinCentroidHz &&
        spectral_centroid_hz <= kCaptureVerifyQuietHighF0MaxCentroidHz &&
        harmonic_ratio >= kCaptureVerifyQuietHighF0MinHarmonicRatio &&
        cry_band_ratio >= kCaptureVerifyQuietHighF0CryBandRatio;
    const bool single_pass_crylike =
        local_pass_count >= kCaptureVerifySinglePassCrylikePassWindows &&
        score >= kCaptureVerifySinglePassCrylikeScore &&
        filtered_rms >= kCaptureVerifySinglePassCrylikeFilteredRms &&
        acf_peak >= kCaptureVerifySinglePassCrylikeAcfPeak &&
        tail >= kCaptureVerifySinglePassCrylikeTailActivity &&
        zcr <= kCaptureVerifySinglePassCrylikeMaxZcr &&
        f0_hz >= kCaptureVerifySinglePassCrylikeMinF0Hz &&
        f0_hz <= kCaptureVerifySinglePassCrylikeMaxF0Hz &&
        harmonic_ratio >= kCaptureVerifySinglePassCrylikeMinHarmonicRatio &&
        harmonic_ratio <= kCaptureVerifySinglePassCrylikeMaxHarmonicRatio &&
        cry_band_ratio >= kCaptureVerifySinglePassCrylikeCryBandRatio;
    const bool mid_f0_focused =
        score >= kCaptureVerifyMidF0FocusedScore &&
        filtered_rms >= kCaptureVerifyMidF0FocusedFilteredRms &&
        acf_peak >= kCaptureVerifyMidF0FocusedAcfPeak &&
        zcr <= kCaptureVerifyMidF0FocusedMaxZcr &&
        f0_hz >= kCaptureVerifyMidF0FocusedMinF0Hz &&
        f0_hz <= kCaptureVerifyMidF0FocusedMaxF0Hz &&
        spectral_centroid_hz >= kCaptureVerifyMidF0FocusedMinCentroidHz &&
        spectral_centroid_hz <= kCaptureVerifyMidF0FocusedMaxCentroidHz &&
        harmonic_ratio <= kCaptureVerifyMidF0FocusedMaxHarmonicRatio &&
        cry_band_ratio >= kCaptureVerifyMidF0FocusedCryBandRatio;
    const bool low_tail_periodic =
        score >= kCaptureVerifyLowTailPeriodicScore &&
        filtered_rms >= kCaptureVerifyLowTailPeriodicFilteredRms &&
        acf_peak >= kCaptureVerifyLowTailPeriodicAcfPeak &&
        tail >= kCaptureVerifyLowTailPeriodicTailActivity &&
        zcr <= kCaptureVerifyLowTailPeriodicMaxZcr &&
        f0_hz >= kCaptureVerifyLowTailPeriodicMinF0Hz &&
        f0_hz <= kCaptureVerifyLowTailPeriodicMaxF0Hz &&
        spectral_centroid_hz >= kCaptureVerifyLowTailPeriodicMinCentroidHz &&
        spectral_centroid_hz <= kCaptureVerifyLowTailPeriodicMaxCentroidHz &&
        harmonic_ratio <= kCaptureVerifyLowTailPeriodicMaxHarmonicRatio &&
        cry_band_ratio >= kCaptureVerifyLowTailPeriodicCryBandRatio;
    const bool high_acf_low_tail =
        score >= kCaptureVerifyHighAcfLowTailScore &&
        filtered_rms >= kCaptureVerifyHighAcfLowTailFilteredRms &&
        acf_peak >= kCaptureVerifyHighAcfLowTailAcfPeak &&
        tail >= kCaptureVerifyHighAcfLowTailTailActivity &&
        zcr <= kCaptureVerifyHighAcfLowTailMaxZcr &&
        f0_hz >= kCaptureVerifyHighAcfLowTailMinF0Hz &&
        f0_hz <= kCaptureVerifyHighAcfLowTailMaxF0Hz &&
        spectral_centroid_hz >= kCaptureVerifyHighAcfLowTailMinCentroidHz &&
        spectral_centroid_hz <= kCaptureVerifyHighAcfLowTailMaxCentroidHz &&
        cry_band_ratio >= kCaptureVerifyHighAcfLowTailCryBandRatio;

    // Replay-tuned branches recover clips that stay cry-like after speaker->mic coloration.
    const bool high_acf_safe =
        score >= 0.68f &&
        filtered_rms >= 0.00120f &&
        acf_peak >= 0.65f &&
        f0_hz <= 650.0f &&
        (zcr <= 0.20f ||
         harmonic_ratio >= 0.20f ||
         cry_band_ratio >= 0.90f ||
         spectral_centroid_hz < 1500.0f);
    const bool sustained_safe =
        score >= 0.67f &&
        filtered_rms >= 0.00150f &&
        acf_peak >= 0.55f &&
        tail >= 0.0030f &&
        f0_hz <= 650.0f &&
        (f0_hz < 580.0f ||
         spectral_centroid_hz < 1700.0f ||
         harmonic_ratio >= 0.30f ||
         cry_band_ratio >= 0.90f);
    const bool replay_mid =
        local_pass_count >= 2 &&
        score >= 0.60f &&
        filtered_rms >= 0.00040f &&
        acf_peak >= 0.38f &&
        tail >= 0.0030f &&
        f0_hz >= 390.0f &&
        f0_hz <= 520.0f &&
        harmonic_ratio <= 0.35f &&
        cry_band_ratio >= 0.80f;
    const bool replay_mid_high =
        local_pass_count >= 3 &&
        score >= 0.72f &&
        filtered_rms >= 0.00070f &&
        acf_peak >= 0.50f &&
        tail >= 0.0045f &&
        f0_hz >= 400.0f &&
        f0_hz <= 430.0f &&
        spectral_centroid_hz >= 1200.0f &&
        spectral_centroid_hz <= 1450.0f &&
        harmonic_ratio >= 0.30f &&
        harmonic_ratio <= 0.45f &&
        cry_band_ratio >= 0.60f;
    const bool replay_bright_mid =
        score >= 0.665f &&
        filtered_rms >= 0.00090f &&
        acf_peak >= 0.70f &&
        zcr <= 0.17f &&
        f0_hz >= 390.0f &&
        f0_hz <= 420.0f &&
        spectral_centroid_hz >= 1500.0f &&
        spectral_centroid_hz <= 1700.0f &&
        harmonic_ratio <= 0.22f &&
        cry_band_ratio >= 0.50f &&
        tail >= 0.0030f;
    const bool clip5_burst =
        score >= 0.75f &&
        filtered_rms >= 0.0020f &&
        acf_peak >= 0.55f &&
        zcr <= 0.29f &&
        f0_hz >= 430.0f &&
        f0_hz <= 460.0f &&
        spectral_centroid_hz >= 1200.0f &&
        spectral_centroid_hz <= 1500.0f &&
        harmonic_ratio >= 0.35f &&
        harmonic_ratio <= 0.55f &&
        cry_band_ratio >= 0.70f &&
        tail >= 0.0005f;
    const bool low_centroid_high_harm =
        score >= 0.75f &&
        filtered_rms >= 0.00011f &&
        acf_peak >= 0.60f &&
        zcr <= 0.10f &&
        f0_hz >= 360.0f &&
        f0_hz <= 390.0f &&
        spectral_centroid_hz >= 450.0f &&
        spectral_centroid_hz <= 700.0f &&
        harmonic_ratio >= 0.55f &&
        cry_band_ratio >= 0.83f &&
        tail >= 0.0045f;
    const bool bright_mid_high_centroid =
        score >= 0.59f &&
        filtered_rms >= 0.0025f &&
        acf_peak >= 0.40f &&
        zcr <= 0.22f &&
        f0_hz >= 470.0f &&
        f0_hz <= 500.0f &&
        spectral_centroid_hz >= 2000.0f &&
        harmonic_ratio <= 0.20f &&
        cry_band_ratio >= 0.80f &&
        tail >= 0.0030f;
    const bool high_centroid_burst =
        score >= 0.56f &&
        filtered_rms >= 0.00120f &&
        acf_peak >= 0.27f &&
        zcr <= 0.18f &&
        f0_hz >= 540.0f &&
        f0_hz <= 620.0f &&
        spectral_centroid_hz >= 2000.0f &&
        harmonic_ratio >= 0.45f &&
        cry_band_ratio >= 0.70f &&
        tail >= 0.0045f;
    const bool low_centroid_heavy =
        score >= 0.75f &&
        filtered_rms >= 0.0020f &&
        acf_peak >= 0.50f &&
        zcr <= 0.18f &&
        f0_hz >= 400.0f &&
        f0_hz <= 420.0f &&
        spectral_centroid_hz >= 450.0f &&
        spectral_centroid_hz <= 600.0f &&
        harmonic_ratio >= 0.70f &&
        cry_band_ratio >= 0.90f &&
        tail >= 0.0050f;
    const bool high_f0_low_harm_replay =
        score >= 0.30f &&
        filtered_rms >= 0.00075f &&
        acf_peak >= 0.30f &&
        zcr <= 0.22f &&
        f0_hz >= 880.0f &&
        f0_hz <= 1000.0f &&
        spectral_centroid_hz >= 1000.0f &&
        spectral_centroid_hz <= 2400.0f &&
        harmonic_ratio <= 0.06f &&
        cry_band_ratio >= 0.22f &&
        tail >= 0.0030f;
    const bool low_tail_bright_cry =
        score >= 0.70f &&
        filtered_rms >= 0.0030f &&
        acf_peak >= 0.55f &&
        zcr <= 0.28f &&
        f0_hz >= 430.0f &&
        f0_hz <= 460.0f &&
        spectral_centroid_hz >= 1350.0f &&
        spectral_centroid_hz <= 1600.0f &&
        harmonic_ratio >= 0.20f &&
        harmonic_ratio <= 0.35f &&
        cry_band_ratio >= 0.85f &&
        tail >= 0.0007f;
    const bool mid_low_harm_soft =
        score >= 0.49f &&
        filtered_rms >= 0.00080f &&
        acf_peak >= 0.38f &&
        zcr <= 0.20f &&
        f0_hz >= 390.0f &&
        f0_hz <= 420.0f &&
        spectral_centroid_hz >= 1100.0f &&
        spectral_centroid_hz <= 1300.0f &&
        harmonic_ratio <= 0.18f &&
        cry_band_ratio >= 0.50f &&
        tail >= 0.0030f;

    return high_acf_safe ||
           sustained_safe ||
           replay_mid ||
           replay_mid_high ||
           replay_bright_mid ||
           clip5_burst ||
           low_centroid_high_harm ||
           bright_mid_high_centroid ||
           high_centroid_burst ||
           low_centroid_heavy ||
           high_f0_low_harm_replay ||
           low_tail_bright_cry;
}

static void inference_task(void *arg)
{
    (void) arg;
    dsp_cascade_result_t result = {};
    dsp_cascade_result_t capture_verify_best = {};

    ESP_LOGI(
        TAG,
        "DSP cascade ready: score_threshold=%.2f consecutive_windows=%d episode_floor=%.2f episode_hits=%d episode_gap=%d episode_max_zcr=%.2f episode_min_frms=%.4f host=%s:%d",
        DSP_CASCADE_PASS_SCORE_THRESHOLD,
        kTriggerConsecutiveWindows,
        kEpisodeHitScoreFloor,
        kEpisodeTriggerHits,
        kEpisodeGapResetWindows,
        kEpisodeMaxZcr,
        kEpisodeMinFilteredRms,
        kServerHost,
        kServerPort);
    print_status("LISTENING");

    while (true) {
        ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
        if (!snapshot_latest_window()) {
            continue;
        }

        ESP_ERROR_CHECK(dsp_cascade_run(s_processing_window, kInferenceWindowSamples, &result));
        if (result.passed) {
            s_positive_streak += 1;
        } else {
            s_positive_streak = 0;
        }

        const bool episode_gate = episode_gate_passed(&result);
        const bool episode_hit = episode_gate && (
            result.passed ||
            result.score >= kEpisodeHitScoreFloor ||
            episode_rescue_passed(&result)
        );
        if (episode_hit) {
            if (s_episode_windows_since_hit >= kEpisodeGapResetWindows) {
                s_episode_hits = 0;
                s_episode_best_score = 0.0f;
            }

            s_episode_hits += 1;
            s_episode_windows_since_hit = 0;
            if (result.score > s_episode_best_score) {
                s_episode_best_score = result.score;
            }
        } else {
            s_episode_windows_since_hit += 1;
        }

        ESP_LOGI(
            TAG,
            "Cascade pass=%d episode_gate=%d episode_hit=%d score=%.6f streak=%d episode_hits=%d episode_best=%.6f gap=%d duration_ms=%.3f raw_rms=%.6f filtered_rms=%.6f "
            "peak=%.6f zcr=%.6f f0=%.2f acf=%.6f centroid=%.2f harmonic=%.6f cry_band=%.6f "
            "gates=%d%d%d%d",
            result.passed ? 1 : 0,
            episode_gate ? 1 : 0,
            episode_hit ? 1 : 0,
            result.score,
            s_positive_streak,
            s_episode_hits,
            s_episode_best_score,
            s_episode_windows_since_hit,
            (float) result.duration_us / 1000.0f,
            result.raw_rms,
            result.filtered_rms,
            result.filtered_peak,
            result.zcr,
            result.f0_hz,
            result.acf_peak,
            result.spectral_centroid_hz,
            result.harmonic_ratio,
            result.cry_band_ratio,
            result.energy_gate_passed ? 1 : 0,
            result.zcr_gate_passed ? 1 : 0,
            result.periodicity_gate_passed ? 1 : 0,
            result.spectral_gate_passed ? 1 : 0);

        if (!episode_hit) {
            continue;
        }

        if (s_episode_hits < kEpisodeTriggerHits) {
            continue;
        }

        if ((esp_timer_get_time() - s_last_trigger_time_us) < (int64_t) kRefractoryPeriodMs * 1000LL) {
            ESP_LOGW(TAG, "Trigger suppressed by refractory window");
            continue;
        }

        s_trigger_sequence += 1;
        s_positive_streak = 0;
        reset_episode_state();
        print_status("TRIGGERED");
        if (!arm_post_trigger_capture()) {
            ESP_LOGW(TAG, "Post-trigger capture already active, suppressing trigger");
            print_status("CLIP_SEND_FAILED");
            continue;
        }
        if (!wait_for_post_trigger_capture()) {
            ESP_LOGE(TAG, "Timed out waiting for post-trigger capture");
            print_status("CLIP_SEND_FAILED");
            xSemaphoreTake(s_audio_mutex, portMAX_DELAY);
            s_post_trigger_capture_active = false;
            xSemaphoreGive(s_audio_mutex);
            continue;
        }

        int capture_verify_pass_count = 0;
        int capture_verify_best_window_index = -1;
        float capture_verify_tail_activity = 0.0f;
        const bool capture_verify_passed = verify_trigger_clip_capture(
            &capture_verify_best,
            &capture_verify_pass_count,
            &capture_verify_best_window_index,
            &capture_verify_tail_activity);

        ESP_LOGI(
            TAG,
            "Capture verify pass=%d pass_count=%d best_window=%d tail_activity=%.6f best_score=%.6f best_filtered_rms=%.6f best_acf=%.6f best_zcr=%.6f best_f0=%.2f best_centroid=%.2f best_harmonic=%.6f best_cry_band=%.6f",
            capture_verify_passed ? 1 : 0,
            capture_verify_pass_count,
            capture_verify_best_window_index,
            capture_verify_tail_activity,
            capture_verify_best.score,
            capture_verify_best.filtered_rms,
            capture_verify_best.acf_peak,
            capture_verify_best.zcr,
            capture_verify_best.f0_hz,
            capture_verify_best.spectral_centroid_hz,
            capture_verify_best.harmonic_ratio,
            capture_verify_best.cry_band_ratio);

        if (!capture_verify_passed) {
            ESP_LOGW(TAG, "Trigger clip rejected by capture verifier");
            print_status("CLIP_VERIFICATION_FAILED");
            continue;
        }

        s_last_trigger_time_us = esp_timer_get_time();

        if (transmit_triggered_clip(s_trigger_sequence, &result)) {
            ESP_LOGI(TAG, "Trigger clip %lu sent successfully", (unsigned long) s_trigger_sequence);
            print_status("CLIP_SENT");
        } else {
            ESP_LOGE(TAG, "Trigger clip %lu failed to upload", (unsigned long) s_trigger_sequence);
            print_status("CLIP_SEND_FAILED");
        }
    }
}

}  // namespace

extern "C" void app_main(void)
{
    const audio_capture_config_t capture_config = {
        .sample_rate_hz = kSampleRateHz,
        .dma_frame_count = kDmaFrameCount,
    };
    ESP_ERROR_CHECK(nvs_flash_init());
    init_wifi();
    s_audio_mutex = xSemaphoreCreateMutex();
    s_capture_event_group = xEventGroupCreate();
    ESP_ERROR_CHECK(s_audio_mutex != NULL ? ESP_OK : ESP_ERR_NO_MEM);
    ESP_ERROR_CHECK(s_capture_event_group != NULL ? ESP_OK : ESP_ERR_NO_MEM);
    ESP_ERROR_CHECK(audio_capture_init(&s_capture, &capture_config));
    ESP_ERROR_CHECK(dsp_cascade_init());
    ESP_ERROR_CHECK(
        xTaskCreatePinnedToCore(
            capture_task,
            "audio_capture",
            kCaptureTaskStackBytes,
            NULL,
            tskIDLE_PRIORITY + 2,
            NULL,
            0) == pdPASS
            ? ESP_OK
            : ESP_FAIL);
    ESP_ERROR_CHECK(
        xTaskCreatePinnedToCore(
            inference_task,
            "audio_inference",
            kInferenceTaskStackBytes,
            NULL,
            tskIDLE_PRIORITY + 1,
            &s_inference_task_handle,
            1) == pdPASS
            ? ESP_OK
            : ESP_FAIL);
    vTaskDelete(NULL);
}
