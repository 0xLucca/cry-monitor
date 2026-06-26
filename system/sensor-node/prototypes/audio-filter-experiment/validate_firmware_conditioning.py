#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
ML_ROOT = REPO_ROOT / "ml" / "esp32_trigger_model"
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))
CONDITIONING_ROOT = REPO_ROOT / "system" / "sensor-node" / "prototypes" / "audio-input-conditioning"
if str(CONDITIONING_ROOT) not in sys.path:
    sys.path.insert(0, str(CONDITIONING_ROOT))

from esp32_trigger.frontend import center_crop_or_pad_pcm16, compute_frontend_features, load_frontend_config
from preprocess_rerecorded_dataset import build_sos, condition_audio

from generate_assets import (
    CONFIG_PATH,
    HostModelRunner,
    LOWPASS_HZ,
    MAX_GAIN_DB,
    MODEL_PATH,
    PAD_LENGTH,
    TARGET_PEAK,
    TARGET_RMS,
    load_float_audio,
    load_pcm16,
)


PCM_SCALE = 32768.0
MIN_FLOAT_PCM = -1.0
MAX_FLOAT_PCM = 0.9999695
GENERAL_LOWPASS_STAGES = np.asarray(
    [
        [0.0465829066, 0.0931658133, 0.0465829066, -0.3289756774, 0.0645876549, 0.2067186059, 0.0302227560],
        [1.0, 2.0, 1.0, -0.4531195207, 0.4663255708, 0.7466984875, -0.2130240582],
    ],
    dtype=np.float64,
)


def float_to_pcm16(samples: np.ndarray) -> np.ndarray:
    clipped = np.clip(samples, MIN_FLOAT_PCM, MAX_FLOAT_PCM)
    return np.round(clipped * PCM_SCALE).astype(np.int16)


def build_odd_extension_in_place(centered: np.ndarray, pad_length: int) -> np.ndarray:
    if pad_length <= 0 or centered.size <= 1:
        return centered.copy()

    extended = np.empty(centered.size + 2 * pad_length, dtype=np.float64)
    extended[pad_length:pad_length + centered.size] = centered
    first = centered[0]
    last = centered[-1]
    for index in range(pad_length):
        extended[pad_length - 1 - index] = 2.0 * first - centered[index + 1]
        extended[pad_length + centered.size + index] = 2.0 * last - centered[centered.size - 2 - index]
    return extended


def apply_sos_forward(buffer: np.ndarray, stages: np.ndarray, initial_scale: float) -> np.ndarray:
    z1 = stages[:, 5] * initial_scale
    z2 = stages[:, 6] * initial_scale
    output = np.asarray(buffer, dtype=np.float64).copy()

    for sample_index in range(output.size):
        sample = output[sample_index]
        for stage_index, stage in enumerate(stages):
            b0, b1, b2, a1, a2, _, _ = stage
            output_sample = b0 * sample + z1[stage_index]
            z1[stage_index] = b1 * sample - a1 * output_sample + z2[stage_index]
            z2[stage_index] = b2 * sample - a2 * output_sample
            sample = output_sample
        output[sample_index] = sample

    return output


def emulate_firmware_conditioning(recorded_pcm: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    audio = recorded_pcm.astype(np.float64) / PCM_SCALE
    input_rms = float(np.sqrt(np.mean(np.square(audio))))
    centered = audio - float(np.mean(audio))
    extended = build_odd_extension_in_place(centered, PAD_LENGTH)

    filtered = apply_sos_forward(extended, GENERAL_LOWPASS_STAGES, float(extended[0]))
    filtered = filtered[::-1].copy()
    filtered = apply_sos_forward(filtered, GENERAL_LOWPASS_STAGES, float(filtered[0]))
    filtered = filtered[::-1].copy()
    filtered = filtered[PAD_LENGTH:PAD_LENGTH + recorded_pcm.size]

    filtered_rms = float(np.sqrt(np.mean(np.square(filtered))))
    max_gain_linear = 10.0 ** (MAX_GAIN_DB / 20.0)
    gain_linear = 1.0
    if filtered_rms > 0.0 and TARGET_RMS > 0.0:
        gain_linear = min(TARGET_RMS / filtered_rms, max_gain_linear)

    peak_after_gain = float(np.max(np.abs(filtered))) * gain_linear
    limiter_scale = 1.0
    if peak_after_gain > TARGET_PEAK and TARGET_PEAK > 0.0:
        limiter_scale = TARGET_PEAK / peak_after_gain

    total_scale = gain_linear * limiter_scale
    conditioned = np.clip(filtered * total_scale, MIN_FLOAT_PCM, MAX_FLOAT_PCM)
    metrics = {
        "input_rms": input_rms,
        "filtered_rms": filtered_rms,
        "output_rms": float(np.sqrt(np.mean(np.square(conditioned)))),
        "output_peak": float(np.max(np.abs(conditioned))),
        "applied_gain_db": float(20.0 * math.log10(max(total_scale, 1e-12))),
    }
    return float_to_pcm16(conditioned), metrics


def compute_feature_similarity(reference: np.ndarray, candidate: np.ndarray) -> dict[str, float]:
    diff = candidate - reference
    reference_norm = float(np.linalg.norm(reference))
    candidate_norm = float(np.linalg.norm(candidate))
    cosine = 0.0
    if reference_norm > 0.0 and candidate_norm > 0.0:
        cosine = float(np.sum(reference * candidate) / (reference_norm * candidate_norm))
    return {
        "mae": float(np.mean(np.abs(diff))),
        "rmse": float(np.sqrt(np.mean(np.square(diff)))),
        "cosine_similarity": cosine,
    }


def compute_pcm_similarity(reference_pcm: np.ndarray, candidate_pcm: np.ndarray) -> dict[str, float]:
    reference = reference_pcm.astype(np.float64) / PCM_SCALE
    candidate = candidate_pcm.astype(np.float64) / PCM_SCALE
    diff = candidate - reference
    reference_norm = float(np.linalg.norm(reference))
    candidate_norm = float(np.linalg.norm(candidate))
    cosine = 0.0
    if reference_norm > 0.0 and candidate_norm > 0.0:
        cosine = float(np.sum(reference * candidate) / (reference_norm * candidate_norm))
    return {
        "mae": float(np.mean(np.abs(diff))),
        "rmse": float(np.sqrt(np.mean(np.square(diff)))),
        "max_abs": float(np.max(np.abs(diff))),
        "cosine_similarity": cosine,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare firmware and host conditioning on paired WAV files.")
    parser.add_argument("--original-wav", required=True, type=Path)
    parser.add_argument("--recorded-wav", required=True, type=Path)
    args = parser.parse_args()
    config = load_frontend_config(CONFIG_PATH)
    sample_rate_hz = config.sample_rate_hz
    model_runner = HostModelRunner(MODEL_PATH)

    original_pcm = load_pcm16(args.original_wav, sample_rate_hz)[: sample_rate_hz * 3]
    recorded_pcm = load_pcm16(args.recorded_wav, sample_rate_hz)[: sample_rate_hz * 3]
    recorded_audio = load_float_audio(args.recorded_wav, sample_rate_hz)[: sample_rate_hz * 3]

    highpass_sos, lowpass_sos = build_sos(
        sample_rate_hz=sample_rate_hz,
        highpass_hz=0.0,
        highpass_order=2,
        lowpass_hz=LOWPASS_HZ,
        lowpass_order=4,
    )
    python_conditioned_audio, python_gain_db = condition_audio(
        recorded_audio,
        highpass_sos=highpass_sos,
        lowpass_sos=lowpass_sos,
        target_rms=TARGET_RMS,
        max_gain_db=MAX_GAIN_DB,
        target_peak=TARGET_PEAK,
    )
    python_conditioned_pcm = float_to_pcm16(python_conditioned_audio)
    firmware_conditioned_pcm, firmware_metrics = emulate_firmware_conditioning(recorded_pcm)

    reference_center = center_crop_or_pad_pcm16(original_pcm, config.input_samples)
    python_center = center_crop_or_pad_pcm16(python_conditioned_pcm, config.input_samples)
    firmware_center = center_crop_or_pad_pcm16(firmware_conditioned_pcm, config.input_samples)

    reference_features = compute_frontend_features(reference_center, config)
    python_features = compute_frontend_features(python_center, config)
    firmware_features = compute_frontend_features(firmware_center, config)

    python_score = model_runner.run(python_features["normalized_log_mel"])
    firmware_score = model_runner.run(firmware_features["normalized_log_mel"])

    result = {
        "reference_source": str(args.original_wav),
        "recorded_source": str(args.recorded_wav),
        "conditioning": {
            "lowpass_hz": LOWPASS_HZ,
            "target_rms": TARGET_RMS,
            "max_gain_db": MAX_GAIN_DB,
            "target_peak": TARGET_PEAK,
            "pad_length": PAD_LENGTH,
        },
        "python_gain_db": float(python_gain_db),
        "firmware_metrics": firmware_metrics,
        "python_vs_firmware_pcm": compute_pcm_similarity(python_center, firmware_center),
        "python_vs_firmware_features": compute_feature_similarity(
            python_features["normalized_log_mel"],
            firmware_features["normalized_log_mel"],
        ),
        "scores": {
            "reference": model_runner.run(reference_features["normalized_log_mel"]),
            "python": python_score,
            "firmware": firmware_score,
            "python_firmware_abs_delta": float(abs(firmware_score - python_score)),
        },
        "feature_stats": {
            "reference_mean": float(reference_features["mean"]),
            "reference_std": float(reference_features["std"]),
            "python_mean": float(python_features["mean"]),
            "python_std": float(python_features["std"]),
            "firmware_mean": float(firmware_features["mean"]),
            "firmware_std": float(firmware_features["std"]),
        },
    }

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
