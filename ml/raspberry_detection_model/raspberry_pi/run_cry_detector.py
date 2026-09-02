#!/usr/bin/env python3
"""Run the EfficientAT infant-cry detector on WAV files or an ALSA microphone.

This runtime intentionally uses NumPy and ONNX Runtime rather than PyTorch. Its
frontend reproduces the training-time TorchAudio sinc resampler, pre-emphasis,
STFT, Kaldi-compatible mel bank, log transform, and EfficientAT normalization.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import time
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import soundfile as sf

SOURCE_SAMPLE_RATE = 16_000
MODEL_SAMPLE_RATE = 32_000
INSTANCE_SECONDS = 2.0
INSTANCE_HOP_SECONDS = 1.0
N_FFT = 1024
WIN_LENGTH = 800
HOP_LENGTH = 320
N_MELS = 128
MEL_MIN_HZ = 0.0
MEL_MAX_HZ = 15_000.0
FALLBACK_MODEL_SHA256 = (
    "d6e6db5daaf3ca87ca77435a5a1cc59b5a84c6ec9c5f4eef7a59696322795495"
)
FALLBACK_SHARED_PREFIX_SHA256 = (
    "0e3cdf98e9fea9c30cd9953f5b2d868fdd4a9cc54b91d3b214a4dedd627e41c8"
)
FALLBACK_BINARY_TAIL_SHA256 = (
    "d42c96c7779523d4c63a8b32cc33c0159d713f4c373188f315a1ca78d3e719cc"
)
FALLBACK_SILENCE_SCORE = 0.0
FALLBACK_THRESHOLDS = {
    "conservative": 0.5,
    "balanced": 0.18269042670726776,
    "high_sensitivity": 0.035304587334394455,
    "maximum_sensitivity": 0.007654128130525351,
}
RUNTIME_CONFIG_PATH = Path(__file__).resolve().with_name("runtime_config.json")
RUNTIME_CONFIG = (
    json.loads(RUNTIME_CONFIG_PATH.read_text(encoding="utf-8"))
    if RUNTIME_CONFIG_PATH.is_file()
    else {}
)
EXPECTED_MODEL_SHA256 = RUNTIME_CONFIG.get("model_sha256", FALLBACK_MODEL_SHA256)
EXPECTED_SHARED_PREFIX_SHA256 = RUNTIME_CONFIG.get(
    "shared_prefix_sha256", FALLBACK_SHARED_PREFIX_SHA256
)
EXPECTED_BINARY_TAIL_SHA256 = RUNTIME_CONFIG.get(
    "binary_tail_sha256", FALLBACK_BINARY_TAIL_SHA256
)
EXPECTED_SILENCE_SCORE = float(
    RUNTIME_CONFIG.get("runtime_parity", {}).get(
        "self_test_silence_score", FALLBACK_SILENCE_SCORE
    )
)
THRESHOLDS = {
    name: float(value)
    for name, value in RUNTIME_CONFIG.get("thresholds", FALLBACK_THRESHOLDS).items()
}
PACKAGED_MODEL = (
    Path(__file__).resolve().with_name("efficientat_mn10_cry_instance.onnx")
)
REPOSITORY_MODEL = (
    Path(__file__).resolve().parents[1]
    / "artifacts"
    / "efficientat_mn10_binary_v2"
    / "efficientat_mn10_cry_instance.onnx"
)
DEFAULT_MODEL = PACKAGED_MODEL if PACKAGED_MODEL.is_file() else REPOSITORY_MODEL
PACKAGED_SHARED_PREFIX = (
    Path(__file__).resolve().with_name("efficientat_mn10_shared_prefix.onnx")
)
PACKAGED_BINARY_TAIL = (
    Path(__file__).resolve().with_name("efficientat_mn10_cry_binary_tail.onnx")
)
REPOSITORY_SHARED_ROOT = (
    Path(__file__).resolve().parents[1]
    / "artifacts"
    / "efficientat_mn10_shared_prefix_v1"
)
REPOSITORY_SHARED_PREFIX = REPOSITORY_SHARED_ROOT / PACKAGED_SHARED_PREFIX.name
REPOSITORY_BINARY_TAIL = REPOSITORY_SHARED_ROOT / PACKAGED_BINARY_TAIL.name
DEFAULT_SHARED_PREFIX = (
    PACKAGED_SHARED_PREFIX
    if PACKAGED_SHARED_PREFIX.is_file()
    else REPOSITORY_SHARED_PREFIX
)
DEFAULT_BINARY_TAIL = (
    PACKAGED_BINARY_TAIL if PACKAGED_BINARY_TAIL.is_file() else REPOSITORY_BINARY_TAIL
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sinc_resample_16k_to_32k(waveform: np.ndarray) -> np.ndarray:
    """Match TorchAudio's default 16 kHz to 32 kHz sinc interpolation."""
    if waveform.ndim != 1:
        raise ValueError("The resampler expects one mono waveform")
    waveform = np.asarray(waveform, dtype=np.float32)

    # Frequencies reduce by gcd(16000, 32000) to orig=1 and new=2.
    orig_freq = 1
    new_freq = 2
    lowpass_filter_width = 6
    base_freq = min(orig_freq, new_freq) * 0.99
    width = math.ceil(lowpass_filter_width * orig_freq / base_freq)

    indices = (
        np.arange(-width, width + orig_freq, dtype=np.float32)[None, None, :]
        / orig_freq
    )
    offsets = np.arange(0, -new_freq, -1, dtype=np.float32)[:, None, None] / new_freq
    values = (offsets + indices) * np.float32(base_freq)
    values = np.clip(values, -lowpass_filter_width, lowpass_filter_width)
    window = (
        np.cos(values * np.float32(np.pi / lowpass_filter_width / 2.0)).astype(
            np.float32
        )
        ** 2
    )
    radians = values * np.float32(np.pi)
    sinc = np.ones_like(radians)
    nonzero = radians != 0
    sinc[nonzero] = np.sin(radians[nonzero]) / radians[nonzero]
    kernels = (sinc * window * np.float32(base_freq / orig_freq)).reshape(new_freq, -1)

    padded = np.pad(waveform, (width, width + orig_freq), mode="constant")
    channels = [
        np.correlate(padded, kernel, mode="valid").astype(np.float32)
        for kernel in kernels
    ]
    resampled = np.stack(channels, axis=1).reshape(-1)
    return resampled[: new_freq * len(waveform)]


def _mel_scale(frequency_hz: np.ndarray | float) -> np.ndarray:
    return np.float32(1127.0) * np.log1p(
        np.asarray(frequency_hz, dtype=np.float32) / np.float32(700.0)
    )


def _kaldi_mel_basis() -> np.ndarray:
    """Reproduce torchaudio.compliance.kaldi.get_mel_banks for this model."""
    fft_bins_without_nyquist = N_FFT // 2
    mel_low = _mel_scale(MEL_MIN_HZ)
    mel_high = _mel_scale(MEL_MAX_HZ)
    delta = (mel_high - mel_low) / np.float32(N_MELS + 1)

    bins = np.arange(N_MELS, dtype=np.float32)[:, None]
    left = mel_low + bins * delta
    center = mel_low + (bins + np.float32(1.0)) * delta
    right = mel_low + (bins + np.float32(2.0)) * delta
    fft_width_hz = np.float32(MODEL_SAMPLE_RATE / N_FFT)
    mel_frequencies = _mel_scale(
        fft_width_hz * np.arange(fft_bins_without_nyquist, dtype=np.float32)
    )[None, :]
    up = (mel_frequencies - left) / (center - left)
    down = (right - mel_frequencies) / (right - center)
    basis = np.maximum(np.float32(0.0), np.minimum(up, down))
    # Kaldi omits Nyquist; EfficientAT pads one zero column before matmul.
    return np.pad(basis, ((0, 0), (0, 1)), mode="constant").astype(np.float32)


MEL_BASIS = _kaldi_mel_basis()
STFT_WINDOW = np.pad(
    np.hanning(WIN_LENGTH).astype(np.float32),
    (
        (N_FFT - WIN_LENGTH) // 2,
        N_FFT - WIN_LENGTH - (N_FFT - WIN_LENGTH) // 2,
    ),
    mode="constant",
)


def efficientat_spectrogram(waveform_16khz: np.ndarray) -> np.ndarray:
    """Convert a two-second 16 kHz waveform to shape (1, 128, 200)."""
    expected_samples = round(SOURCE_SAMPLE_RATE * INSTANCE_SECONDS)
    waveform = np.asarray(waveform_16khz, dtype=np.float32).reshape(-1)
    if len(waveform) != expected_samples:
        raise ValueError(
            f"Expected {expected_samples} samples, received {len(waveform)}"
        )

    resampled = _sinc_resample_16k_to_32k(waveform)
    preemphasized = resampled[1:] - np.float32(0.97) * resampled[:-1]
    padded = np.pad(preemphasized, (N_FFT // 2, N_FFT // 2), mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(padded, N_FFT)[::HOP_LENGTH]
    frames = frames * STFT_WINDOW[None, :]
    spectrum = np.fft.rfft(frames, n=N_FFT, axis=1).astype(np.complex64)
    power = (spectrum.real**2 + spectrum.imag**2).astype(np.float32)
    mel = np.matmul(MEL_BASIS, power.T)
    log_mel = np.log(mel + np.float32(1e-5))
    normalized = (log_mel + np.float32(4.5)) / np.float32(5.0)
    if normalized.shape != (N_MELS, 200):
        raise RuntimeError(
            f"Unexpected frontend shape {normalized.shape}; expected (128, 200)"
        )
    return normalized[None, :, :].astype(np.float32, copy=False)


def temporal_instances(
    waveform: np.ndarray,
) -> tuple[np.ndarray, list[float]]:
    """Split an arbitrary recording into overlapping two-second instances."""
    waveform = np.asarray(waveform, dtype=np.float32).reshape(-1)
    length = round(SOURCE_SAMPLE_RATE * INSTANCE_SECONDS)
    hop = round(SOURCE_SAMPLE_RATE * INSTANCE_HOP_SECONDS)
    if len(waveform) < length:
        waveform = np.pad(waveform, (0, length - len(waveform)))
    last_start = max(0, len(waveform) - length)
    starts = list(range(0, last_start + 1, hop))
    if not starts or starts[-1] != last_start:
        starts.append(last_start)
    instances = np.stack([waveform[start : start + length] for start in starts])
    return instances, [start / SOURCE_SAMPLE_RATE for start in starts]


def linear_softmax(probabilities: np.ndarray) -> float:
    values = np.asarray(probabilities, dtype=np.float32).reshape(-1)
    denominator = max(float(values.sum()), 1e-7)
    return float(np.square(values).sum() / denominator)


@dataclass(frozen=True)
class PreparedEfficientATInput:
    """Frontend output that can be reused by compatible EfficientAT models."""

    features: np.ndarray
    starts: tuple[float, ...]
    audio_duration_s: float
    audio_rms: float
    frontend_ms: float
    preprocessing_ms: float


@dataclass(frozen=True)
class EncodedEfficientATInput:
    """Shared EfficientAT prefix output plus the original audio metadata."""

    embeddings: np.ndarray
    starts: tuple[float, ...]
    audio_duration_s: float
    audio_rms: float
    frontend_ms: float
    preprocessing_ms: float
    shared_prefix_ms: float


def prepare_efficientat_input(waveform: np.ndarray) -> PreparedEfficientATInput:
    """Window and transform one waveform once for all Raspberry models."""
    preprocessing_started = time.perf_counter()
    waveform = np.asarray(waveform, dtype=np.float32).reshape(-1)
    instances, starts = temporal_instances(waveform)
    frontend_started = time.perf_counter()
    features = np.stack([efficientat_spectrogram(instance) for instance in instances])
    frontend_ms = (time.perf_counter() - frontend_started) * 1000.0
    return PreparedEfficientATInput(
        features=features,
        starts=tuple(starts),
        audio_duration_s=len(waveform) / SOURCE_SAMPLE_RATE,
        audio_rms=float(np.sqrt(np.mean(np.square(waveform), dtype=np.float64))),
        frontend_ms=frontend_ms,
        preprocessing_ms=(time.perf_counter() - preprocessing_started) * 1000.0,
    )


def validate_prepared_input(prepared: PreparedEfficientATInput) -> None:
    if prepared.features.ndim != 4 or prepared.features.shape[1:] != (
        1,
        N_MELS,
        200,
    ):
        raise ValueError(
            "Expected EfficientAT features with shape [instances, 1, 128, 200], "
            f"got {prepared.features.shape}"
        )
    if len(prepared.starts) != len(prepared.features):
        raise ValueError("Every EfficientAT feature must have a start time")


def validate_encoded_input(encoded: EncodedEfficientATInput) -> None:
    if encoded.embeddings.ndim != 4 or encoded.embeddings.shape[1:] != (
        112,
        8,
        13,
    ):
        raise ValueError(
            "Expected shared embeddings with shape [instances, 112, 8, 13], "
            f"got {encoded.embeddings.shape}"
        )
    if len(encoded.starts) != len(encoded.embeddings):
        raise ValueError("Every shared embedding must have a start time")


def session_options(threads: int) -> ort.SessionOptions:
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return options


class SharedEfficientATEncoder:
    def __init__(
        self,
        model_path: Path,
        *,
        threads: int,
        verify_model: bool,
    ) -> None:
        if not model_path.is_file():
            raise FileNotFoundError(model_path)
        model_digest = sha256(model_path)
        if verify_model and model_digest != EXPECTED_SHARED_PREFIX_SHA256:
            raise RuntimeError(
                "Shared-prefix model SHA-256 mismatch. Use --allow-unverified-model "
                "only when intentionally testing another export.\n"
                f"Expected: {EXPECTED_SHARED_PREFIX_SHA256}\nReceived: {model_digest}"
            )
        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=session_options(threads),
            providers=["CPUExecutionProvider"],
        )
        model_input = self.session.get_inputs()[0]
        model_output = self.session.get_outputs()[0]
        if model_input.name != "mel_spectrogram":
            raise RuntimeError(f"Unexpected shared-prefix input: {model_input.name}")
        if model_output.name != "shared_embedding":
            raise RuntimeError(f"Unexpected shared-prefix output: {model_output.name}")
        self.input_name = model_input.name
        self.output_name = model_output.name
        self.model_path = model_path
        self.model_sha256 = model_digest

    def encode(self, prepared: PreparedEfficientATInput) -> EncodedEfficientATInput:
        validate_prepared_input(prepared)
        started = time.perf_counter()
        embeddings = self.session.run(
            [self.output_name], {self.input_name: prepared.features}
        )[0]
        shared_prefix_ms = (time.perf_counter() - started) * 1000.0
        encoded = EncodedEfficientATInput(
            embeddings=np.asarray(embeddings, dtype=np.float32),
            starts=prepared.starts,
            audio_duration_s=prepared.audio_duration_s,
            audio_rms=prepared.audio_rms,
            frontend_ms=prepared.frontend_ms,
            preprocessing_ms=prepared.preprocessing_ms,
            shared_prefix_ms=shared_prefix_ms,
        )
        validate_encoded_input(encoded)
        return encoded


class CryDetector:
    def __init__(
        self,
        model_path: Path,
        *,
        threshold: float,
        threads: int,
        verify_model: bool,
    ) -> None:
        if not model_path.is_file():
            raise FileNotFoundError(model_path)
        model_digest = sha256(model_path)
        expected_digests = {EXPECTED_MODEL_SHA256, EXPECTED_BINARY_TAIL_SHA256}
        if verify_model and model_digest not in expected_digests:
            raise RuntimeError(
                "Model SHA-256 mismatch. Use --allow-unverified-model only "
                "when intentionally testing another export.\n"
                f"Expected one of: {sorted(expected_digests)}\nReceived: {model_digest}"
            )
        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=session_options(threads),
            providers=["CPUExecutionProvider"],
        )
        model_input = self.session.get_inputs()[0]
        model_output = self.session.get_outputs()[0]
        if model_input.name not in {"mel_spectrogram", "shared_embedding"}:
            raise RuntimeError(f"Unexpected model input: {model_input.name}")
        if model_output.name != "cry_probability":
            raise RuntimeError(f"Unexpected model output: {model_output.name}")
        self.input_name = model_input.name
        self.output_name = model_output.name
        self.threshold = threshold
        self.model_path = model_path
        self.model_sha256 = model_digest

    def prepare(self, waveform: np.ndarray) -> PreparedEfficientATInput:
        return prepare_efficientat_input(waveform)

    def score(self, waveform: np.ndarray) -> dict[str, Any]:
        return self.score_prepared(self.prepare(waveform))

    def score_prepared(
        self,
        prepared: PreparedEfficientATInput,
    ) -> dict[str, Any]:
        if self.input_name != "mel_spectrogram":
            raise RuntimeError("This detector tail requires score_encoded()")
        validate_prepared_input(prepared)
        return self._score_values(
            prepared.features,
            starts=prepared.starts,
            audio_duration_s=prepared.audio_duration_s,
            audio_rms=prepared.audio_rms,
            frontend_ms=prepared.frontend_ms,
            preprocessing_ms=prepared.preprocessing_ms,
            shared_prefix_ms=0.0,
            inference_mode="full_model",
        )

    def score_encoded(
        self,
        encoded: EncodedEfficientATInput,
    ) -> dict[str, Any]:
        if self.input_name != "shared_embedding":
            raise RuntimeError("This full detector requires score_prepared()")
        validate_encoded_input(encoded)
        return self._score_values(
            encoded.embeddings,
            starts=encoded.starts,
            audio_duration_s=encoded.audio_duration_s,
            audio_rms=encoded.audio_rms,
            frontend_ms=encoded.frontend_ms,
            preprocessing_ms=encoded.preprocessing_ms,
            shared_prefix_ms=encoded.shared_prefix_ms,
            inference_mode="shared_prefix_tail",
        )

    def _score_values(
        self,
        values: np.ndarray,
        *,
        starts: tuple[float, ...],
        audio_duration_s: float,
        audio_rms: float,
        frontend_ms: float,
        preprocessing_ms: float,
        shared_prefix_ms: float,
        inference_mode: str,
    ) -> dict[str, Any]:
        processing_started = time.perf_counter()
        inference_started = time.perf_counter()
        instance_scores = self.session.run(
            [self.output_name], {self.input_name: values}
        )[0].reshape(-1)
        tail_inference_ms = (time.perf_counter() - inference_started) * 1000.0
        if len(instance_scores) != len(values):
            raise RuntimeError(
                f"Unexpected detector output count {len(instance_scores)}; "
                f"expected {len(values)}"
            )
        bag_score = linear_softmax(instance_scores)
        return {
            "cry_detected": bag_score >= self.threshold,
            "score": bag_score,
            "threshold": self.threshold,
            "instance_scores": [
                {
                    "start_s": start,
                    "end_s": start + INSTANCE_SECONDS,
                    "score": float(score),
                }
                for start, score in zip(starts, instance_scores, strict=True)
            ],
            "audio_duration_s": audio_duration_s,
            "audio_rms": audio_rms,
            "frontend_ms": frontend_ms,
            "shared_prefix_ms": shared_prefix_ms,
            "tail_inference_ms": tail_inference_ms,
            "inference_ms": shared_prefix_ms + tail_inference_ms,
            "inference_mode": inference_mode,
            "total_ms": preprocessing_ms
            + shared_prefix_ms
            + (time.perf_counter() - processing_started) * 1000.0,
        }


def load_wav(path: Path) -> np.ndarray:
    waveform, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    if sample_rate != SOURCE_SAMPLE_RATE:
        raise ValueError(
            f"{path} is {sample_rate} Hz; convert it to 16 kHz before inference"
        )
    if waveform.shape[1] > 1:
        waveform = waveform.mean(axis=1, dtype=np.float32)
    else:
        waveform = waveform[:, 0]
    return np.asarray(waveform, dtype=np.float32)


def _read_exact(stream: Any, byte_count: int) -> bytes:
    chunks: list[bytes] = []
    remaining = byte_count
    while remaining:
        chunk = stream.read(remaining)
        if not chunk:
            raise RuntimeError("ALSA capture ended before enough audio arrived")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def microphone_stream(
    *,
    device: str,
    buffer_seconds: float,
    hop_seconds: float,
) -> Iterator[np.ndarray]:
    if shutil.which("arecord") is None:
        raise RuntimeError("arecord is not installed. Run: sudo apt install alsa-utils")
    buffer_samples = round(buffer_seconds * SOURCE_SAMPLE_RATE)
    hop_samples = round(hop_seconds * SOURCE_SAMPLE_RATE)
    if buffer_samples < round(INSTANCE_SECONDS * SOURCE_SAMPLE_RATE):
        raise ValueError("Microphone buffer must be at least two seconds")
    if not 0 < hop_samples <= buffer_samples:
        raise ValueError("Microphone hop must be positive and no longer than buffer")

    command = [
        "arecord",
        "-q",
        "-D",
        device,
        "-t",
        "raw",
        "-f",
        "S16_LE",
        "-r",
        str(SOURCE_SAMPLE_RATE),
        "-c",
        "1",
    ]
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    if process.stdout is None:
        raise RuntimeError("Could not open ALSA capture output")
    try:
        first = _read_exact(process.stdout, buffer_samples * 2)
        buffer = np.frombuffer(first, dtype="<i2").astype(np.float32) / np.float32(
            32768.0
        )
        yield buffer.copy()
        while True:
            raw = _read_exact(process.stdout, hop_samples * 2)
            new = np.frombuffer(raw, dtype="<i2").astype(np.float32) / np.float32(
                32768.0
            )
            buffer = np.concatenate((buffer[hop_samples:], new))
            yield buffer.copy()
    finally:
        process.terminate()
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()


def display_result(result: dict[str, Any], *, json_output: bool) -> None:
    if json_output:
        print(json.dumps(result, sort_keys=True), flush=True)
        return
    decision = "CRY" if result["cry_detected"] else "non-cry"
    print(
        f"{decision:7s} score={result['score']:.6f} "
        f"threshold={result['threshold']:.6f} "
        f"latency={result['total_ms']:.1f} ms",
        flush=True,
    )
    for instance in result["instance_scores"]:
        print(
            f"  {instance['start_s']:5.2f}-{instance['end_s']:5.2f}s "
            f"{instance['score']:.6f}",
            flush=True,
        )


def result_metadata(
    result: dict[str, Any],
    *,
    source: str,
    detector: CryDetector,
) -> dict[str, Any]:
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "source": source,
        "model_sha256": detector.model_sha256,
        **result,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "wav",
        nargs="*",
        type=Path,
        help="One or more mono/stereo 16 kHz WAV files.",
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument(
        "--sensitivity",
        choices=sorted(THRESHOLDS),
        default="balanced",
        help="Validation-selected operating mode (default: balanced).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        help="Override the selected operating mode with an exact threshold.",
    )
    parser.add_argument(
        "--record",
        action="store_true",
        help="Score one live microphone buffer.",
    )
    parser.add_argument(
        "--continuous",
        action="store_true",
        help="Continuously score a rolling ALSA microphone buffer.",
    )
    parser.add_argument(
        "--device",
        default="default",
        help="ALSA capture device passed to arecord (default: default).",
    )
    parser.add_argument(
        "--buffer-seconds",
        type=float,
        default=5.0,
        help="Rolling microphone buffer duration (default: 5).",
    )
    parser.add_argument(
        "--hop-seconds",
        type=float,
        default=1.0,
        help="Continuous microphone update interval (default: 1).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=max(1, min(4, os.cpu_count() or 1)),
        help="ONNX Runtime CPU threads (default: min(4, CPU count)).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit one machine-readable JSON object per result.",
    )
    parser.add_argument(
        "--allow-unverified-model",
        action="store_true",
        help="Allow a model whose SHA-256 differs from the validated export.",
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="Run 'arecord -l' and exit.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run a deterministic silence inference and verify its score.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.list_devices:
        raise SystemExit(subprocess.call(["arecord", "-l"]))
    if not args.wav and not args.record and not args.continuous and not args.self_test:
        raise SystemExit("Provide a WAV file, --record, --continuous, or --self-test.")
    if args.record and args.continuous:
        raise SystemExit("Choose either --record or --continuous, not both.")
    threshold = (
        float(args.threshold)
        if args.threshold is not None
        else THRESHOLDS[args.sensitivity]
    )
    if not 0.0 <= threshold <= 1.0:
        raise SystemExit("Threshold must be between zero and one.")

    detector = CryDetector(
        args.model,
        threshold=threshold,
        threads=args.threads,
        verify_model=not args.allow_unverified_model,
    )
    if not args.json:
        print(
            f"Model: {detector.model_path}\n"
            f"SHA-256: {detector.model_sha256}\n"
            f"Mode: {args.sensitivity}, threshold={threshold:.9f}",
            flush=True,
        )

    if args.self_test:
        silence = np.zeros(5 * SOURCE_SAMPLE_RATE, dtype=np.float32)
        result = result_metadata(
            detector.score(silence),
            source="self-test:silence",
            detector=detector,
        )
        error = abs(result["score"] - EXPECTED_SILENCE_SCORE)
        result["self_test_expected_score"] = EXPECTED_SILENCE_SCORE
        result["self_test_absolute_error"] = error
        result["self_test_passed"] = error <= 1e-5
        display_result(result, json_output=args.json)
        if not result["self_test_passed"]:
            raise SystemExit("Self-test failed: silence score is outside tolerance")
        if not args.json:
            print(
                f"Self-test passed (absolute error={error:.3e}).",
                flush=True,
            )

    for path in args.wav:
        waveform = load_wav(path)
        result = result_metadata(
            detector.score(waveform),
            source=str(path),
            detector=detector,
        )
        display_result(result, json_output=args.json)

    if args.record or args.continuous:
        stream = microphone_stream(
            device=args.device,
            buffer_seconds=args.buffer_seconds,
            hop_seconds=args.hop_seconds,
        )
        try:
            for index, waveform in enumerate(stream):
                result = result_metadata(
                    detector.score(waveform),
                    source=f"alsa:{args.device}",
                    detector=detector,
                )
                display_result(result, json_output=args.json)
                if args.record or (not args.continuous and index == 0):
                    break
        except KeyboardInterrupt:
            if not args.json:
                print("\nStopped.", flush=True)


if __name__ == "__main__":
    main()
