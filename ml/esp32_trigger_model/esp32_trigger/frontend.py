from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import wave

import numpy as np
import yaml


LOG_EPSILON = np.float32(1e-6)
MEL_BREAK_FREQUENCY_HERTZ = np.float32(700.0)
MEL_HIGH_FREQUENCY_Q = np.float32(1127.0)


@dataclass(frozen=True)
class FrontendConfig:
    sample_rate_hz: int
    clip_duration_s: float
    frame_length: int
    frame_step: int
    fft_length: int
    num_mel_bins: int
    lower_hz: float
    upper_hz: float

    @property
    def input_samples(self) -> int:
        return int(round(self.sample_rate_hz * self.clip_duration_s))

    @property
    def spectrogram_bins(self) -> int:
        return (self.fft_length // 2) + 1

    @property
    def frame_count(self) -> int:
        return 1 + ((self.input_samples - self.frame_length) // self.frame_step)


def load_frontend_config(config_path: str | Path) -> FrontendConfig:
    with Path(config_path).open("r", encoding="utf-8") as handle:
        raw_config = yaml.safe_load(handle)

    data_config = raw_config["data"]
    return FrontendConfig(
        sample_rate_hz=int(data_config["sample_rate_hz"]),
        clip_duration_s=float(data_config["clip_duration_s"]),
        frame_length=int(data_config["frame_length"]),
        frame_step=int(data_config["frame_step"]),
        fft_length=int(data_config["fft_length"]),
        num_mel_bins=int(data_config["num_mel_bins"]),
        lower_hz=float(data_config["lower_hz"]),
        upper_hz=float(data_config["upper_hz"]),
    )


def find_latest_capture(captures_dir: str | Path) -> Path:
    directory = Path(captures_dir)
    captures = sorted(directory.glob("*.wav"), key=lambda path: path.stat().st_mtime)
    if not captures:
        raise FileNotFoundError(f"No WAV captures found under {directory}")
    return captures[-1]


def read_pcm16_mono_wav(wav_path: str | Path, expected_sample_rate_hz: int) -> np.ndarray:
    with wave.open(str(wav_path), "rb") as wav_file:
        channel_count = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        sample_rate = wav_file.getframerate()
        frame_count = wav_file.getnframes()
        frames = wav_file.readframes(frame_count)

    if channel_count != 1:
        raise ValueError(f"Expected mono WAV, got {channel_count} channels in {wav_path}")
    if sample_width != 2:
        raise ValueError(f"Expected PCM16 WAV, got sample width {sample_width} in {wav_path}")
    if sample_rate != expected_sample_rate_hz:
        raise ValueError(
            f"Expected {expected_sample_rate_hz} Hz WAV, got {sample_rate} Hz in {wav_path}"
        )

    return np.frombuffer(frames, dtype="<i2").astype(np.int16, copy=True)


def write_pcm16_mono_wav(wav_path: str | Path, pcm_samples: np.ndarray, sample_rate_hz: int) -> None:
    output_path = Path(wav_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = np.asarray(pcm_samples, dtype=np.int16)
    with wave.open(str(output_path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate_hz)
        wav_file.writeframes(payload.astype("<i2").tobytes())


def center_crop_or_pad_pcm16(pcm_samples: np.ndarray, target_samples: int) -> np.ndarray:
    current_length = int(pcm_samples.shape[0])
    if current_length >= target_samples:
        start = max((current_length - target_samples) // 2, 0)
        return np.asarray(pcm_samples[start:start + target_samples], dtype=np.int16)

    output = np.zeros(target_samples, dtype=np.int16)
    output[:current_length] = np.asarray(pcm_samples, dtype=np.int16)
    return output


def pcm16_to_float32(pcm_samples: np.ndarray) -> np.ndarray:
    return np.asarray(pcm_samples, dtype=np.float32) / np.float32(32768.0)


def periodic_hann_window(frame_length: int) -> np.ndarray:
    indices = np.arange(frame_length, dtype=np.float32)
    return np.asarray(
        0.5 - 0.5 * np.cos((2.0 * np.pi * indices) / np.float32(frame_length)),
        dtype=np.float32,
    )


def frame_audio(audio: np.ndarray, config: FrontendConfig) -> np.ndarray:
    frame_count = config.frame_count
    frames = np.zeros((frame_count, config.fft_length), dtype=np.float32)
    window = periodic_hann_window(config.frame_length)

    for frame_index in range(frame_count):
        start = frame_index * config.frame_step
        stop = start + config.frame_length
        frames[frame_index, :config.frame_length] = audio[start:stop] * window

    return frames


def hertz_to_mel(frequencies_hertz: np.ndarray) -> np.ndarray:
    frequencies = np.asarray(frequencies_hertz, dtype=np.float32)
    return np.asarray(
        MEL_HIGH_FREQUENCY_Q * np.log1p(frequencies / MEL_BREAK_FREQUENCY_HERTZ),
        dtype=np.float32,
    )


def mel_to_hertz(mel_values: np.ndarray) -> np.ndarray:
    values = np.asarray(mel_values, dtype=np.float32)
    return np.asarray(
        MEL_BREAK_FREQUENCY_HERTZ * (np.exp(values / MEL_HIGH_FREQUENCY_Q) - 1.0),
        dtype=np.float32,
    )


def tf_linear_to_mel_weight_matrix(config: FrontendConfig) -> np.ndarray:
    num_bins = config.spectrogram_bins
    nyquist_hertz = np.float32(config.sample_rate_hz / 2.0)
    linear_frequencies = np.linspace(
        0.0, nyquist_hertz, num_bins, dtype=np.float32
    )[1:]
    spectrogram_bins_mel = hertz_to_mel(linear_frequencies)[:, np.newaxis]

    band_edges = np.linspace(
        hertz_to_mel(np.array([config.lower_hz], dtype=np.float32))[0],
        hertz_to_mel(np.array([config.upper_hz], dtype=np.float32))[0],
        config.num_mel_bins + 2,
        dtype=np.float32,
    )
    lower_edge_mel = band_edges[:-2][np.newaxis, :]
    center_mel = band_edges[1:-1][np.newaxis, :]
    upper_edge_mel = band_edges[2:][np.newaxis, :]

    lower_slopes = (spectrogram_bins_mel - lower_edge_mel) / (center_mel - lower_edge_mel)
    upper_slopes = (upper_edge_mel - spectrogram_bins_mel) / (upper_edge_mel - center_mel)
    weights = np.maximum(0.0, np.minimum(lower_slopes, upper_slopes)).astype(np.float32)

    return np.pad(weights, ((1, 0), (0, 0)), mode="constant").astype(np.float32)


def compute_frontend_features(
    pcm_samples: np.ndarray,
    config: FrontendConfig,
    mel_weight_matrix: np.ndarray | None = None,
) -> dict[str, np.ndarray | float]:
    if pcm_samples.shape[0] != config.input_samples:
        raise ValueError(
            f"Expected {config.input_samples} PCM samples, got {pcm_samples.shape[0]}"
        )

    audio = pcm16_to_float32(pcm_samples)
    framed_audio = frame_audio(audio, config)
    stft = np.fft.rfft(framed_audio, n=config.fft_length, axis=1)
    spectrogram = np.abs(stft).astype(np.float32)
    power_spectrogram = np.square(spectrogram, dtype=np.float32)

    mel_matrix = (
        np.asarray(mel_weight_matrix, dtype=np.float32)
        if mel_weight_matrix is not None
        else tf_linear_to_mel_weight_matrix(config)
    )
    mel_spectrogram = np.matmul(power_spectrogram, mel_matrix).astype(np.float32)
    raw_log_mel = np.log(mel_spectrogram + LOG_EPSILON).astype(np.float32)

    mean = np.float32(raw_log_mel.mean(dtype=np.float32))
    std = np.float32(raw_log_mel.std(dtype=np.float32))
    normalized_log_mel = ((raw_log_mel - mean) / (std + LOG_EPSILON)).astype(np.float32)

    return {
        "raw_log_mel": raw_log_mel,
        "normalized_log_mel": normalized_log_mel,
        "mean": float(mean),
        "std": float(std),
        "mel_weight_matrix": mel_matrix,
        "power_spectrogram": power_spectrogram,
    }
