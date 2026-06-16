from pathlib import Path

import pandas as pd
import tensorflow as tf

LABEL_TO_ID = {"non_cry": 0, "cry": 1}
ID_TO_LABEL = {value: key for key, value in LABEL_TO_ID.items()}


def load_manifest(path):
    manifest_path = Path(path)
    df = pd.read_csv(manifest_path)
    required = {"filepath", "label", "split"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Manifest is missing columns: {sorted(missing)}")
    invalid_labels = sorted(set(df["label"]) - set(LABEL_TO_ID))
    if invalid_labels:
        raise ValueError(f"Unsupported labels in manifest: {invalid_labels}")
    invalid_splits = sorted(set(df["split"]) - {"train", "val", "test"})
    if invalid_splits:
        raise ValueError(f"Unsupported splits in manifest: {invalid_splits}")
    df = df.copy()
    df["filepath"] = df["filepath"].astype(str)
    df["label_id"] = df["label"].map(LABEL_TO_ID).astype("int32")
    return df


def _crop_or_pad(audio, target_samples, training):
    length = tf.shape(audio)[0]

    def crop():
        if training:
            max_offset = length - target_samples
            start = tf.random.uniform([], 0, max_offset + 1, dtype=tf.int32)
        else:
            start = tf.maximum((length - target_samples) // 2, 0)
        return audio[start:start + target_samples]

    def pad():
        pad_amount = target_samples - length
        return tf.pad(audio, [[0, pad_amount]])

    return tf.cond(length >= target_samples, crop, pad)


def _apply_augmentations(audio, config):
    if not config["augment"]["enabled"]:
        return audio
    gain_db_max = float(config["augment"]["gain_db_max"])
    noise_stddev = float(config["augment"]["noise_stddev"])

    gain_db = tf.random.uniform([], -gain_db_max, gain_db_max)
    gain = tf.pow(tf.constant(10.0, dtype=tf.float32), gain_db / 20.0)
    audio = audio * gain

    noise = tf.random.normal(tf.shape(audio), stddev=noise_stddev)
    audio = audio + noise
    return tf.clip_by_value(audio, -1.0, 1.0)


def _build_log_mel_fn(config):
    sample_rate = int(config["data"]["sample_rate_hz"])
    frame_length = int(config["data"]["frame_length"])
    frame_step = int(config["data"]["frame_step"])
    fft_length = int(config["data"]["fft_length"])
    num_mel_bins = int(config["data"]["num_mel_bins"])
    lower_hz = float(config["data"]["lower_hz"])
    upper_hz = float(config["data"]["upper_hz"])
    num_spectrogram_bins = fft_length // 2 + 1

    mel_matrix = tf.signal.linear_to_mel_weight_matrix(
        num_mel_bins=num_mel_bins,
        num_spectrogram_bins=num_spectrogram_bins,
        sample_rate=sample_rate,
        lower_edge_hertz=lower_hz,
        upper_edge_hertz=upper_hz,
    )

    def to_log_mel(audio):
        stft = tf.signal.stft(
            audio,
            frame_length=frame_length,
            frame_step=frame_step,
            fft_length=fft_length,
            window_fn=tf.signal.hann_window,
            pad_end=False,
        )
        spectrogram = tf.abs(stft)
        mel = tf.matmul(tf.square(spectrogram), mel_matrix)
        log_mel = tf.math.log(mel + 1e-6)
        mean = tf.reduce_mean(log_mel)
        std = tf.math.reduce_std(log_mel)
        normalized = (log_mel - mean) / (std + 1e-6)
        return normalized[..., tf.newaxis]

    return to_log_mel


def _decode_example(path, label, config, training, to_log_mel):
    audio_bytes = tf.io.read_file(path)
    audio, sample_rate = tf.audio.decode_wav(audio_bytes, desired_channels=1)
    audio = tf.squeeze(audio, axis=-1)
    sample_rate = tf.cast(sample_rate, tf.int32)
    tf.debugging.assert_equal(sample_rate, int(config["data"]["sample_rate_hz"]))

    target_samples = int(config["data"]["sample_rate_hz"] * config["data"]["clip_duration_s"])
    audio = _crop_or_pad(audio, target_samples, training)
    if training:
        audio = _apply_augmentations(audio, config)
    features = to_log_mel(audio)
    return features, tf.cast(label, tf.float32)


def _make_dataset(df, config, split):
    training = split == "train"
    paths = df["filepath"].tolist()
    labels = df["label_id"].tolist()
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))

    if training:
        dataset = dataset.shuffle(
            int(config["data"]["shuffle_buffer"]),
            seed=int(config["seed"]),
            reshuffle_each_iteration=True,
        )

    to_log_mel = _build_log_mel_fn(config)
    dataset = dataset.map(
        lambda path, label: _decode_example(path, label, config, training, to_log_mel),
        num_parallel_calls=tf.data.AUTOTUNE,
    )

    if split == "val" and config["data"]["cache_validation"]:
        dataset = dataset.cache()
    if split == "test" and config["data"]["cache_test"]:
        dataset = dataset.cache()

    dataset = dataset.batch(int(config["data"]["batch_size"]))
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    return dataset


def build_datasets(config):
    manifest = load_manifest(config["data"]["manifest_path"])
    train_df = manifest[manifest["split"] == "train"].reset_index(drop=True)
    val_df = manifest[manifest["split"] == "val"].reset_index(drop=True)
    test_df = manifest[manifest["split"] == "test"].reset_index(drop=True)

    if train_df.empty or val_df.empty:
        raise ValueError("Manifest must contain non-empty train and val splits.")

    train_ds = _make_dataset(train_df, config, "train")
    val_ds = _make_dataset(val_df, config, "val")
    test_ds = _make_dataset(test_df, config, "test") if not test_df.empty else None

    return {
        "manifest": manifest,
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
        "train_ds": train_ds,
        "val_ds": val_ds,
        "test_ds": test_ds,
    }
