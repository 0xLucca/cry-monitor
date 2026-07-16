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
    dataset_root = manifest_path.parent.parent
    df["filepath"] = df["filepath"].astype(str).map(
        lambda value: str(
            (dataset_root / value).resolve()
            if not Path(value).is_absolute()
            else Path(value).resolve()
        )
    )
    df["label_id"] = df["label"].map(LABEL_TO_ID).astype("int32")
    if "sample_weight" not in df.columns:
        df["sample_weight"] = 1.0
    df["sample_weight"] = df["sample_weight"].astype("float32")
    return df


def _apply_augmentations(audio, config):
    if not config["augment"]["enabled"]:
        return audio
    gain_db_max = float(config["augment"]["gain_db_max"])
    noise_stddev = float(config["augment"]["noise_stddev"])

    gain_db = tf.random.uniform([], -gain_db_max, gain_db_max)
    gain = tf.pow(tf.constant(10.0, dtype=tf.float32), gain_db / 20.0)
    audio = audio * gain

    noise = tf.random.normal(tf.shape(audio), stddev=noise_stddev)
    return tf.clip_by_value(audio + noise, -1.0, 1.0)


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
        if bool(config["data"].get("remove_dc", False)):
            audio = audio - tf.reduce_mean(audio)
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


def _extract_windows(audio, target_samples, hop_samples):
    """Return overlapping windows, including a final window aligned to the file end."""
    length = tf.shape(audio)[0]
    padded_length = tf.maximum(length, target_samples)
    audio = tf.pad(audio, [[0, padded_length - length]])
    final_start = padded_length - target_samples

    starts = tf.range(0, final_start + 1, hop_samples)
    starts = tf.cond(
        tf.equal(starts[-1], final_start),
        lambda: starts,
        lambda: tf.concat([starts, [final_start]], axis=0),
    )
    windows = tf.map_fn(
        lambda start: audio[start:start + target_samples],
        starts,
        fn_output_signature=tf.TensorSpec(shape=(target_samples,), dtype=tf.float32),
    )
    return windows


def _decode_file(path, label, config, training, to_log_mel):
    audio_bytes = tf.io.read_file(path)
    audio, sample_rate = tf.audio.decode_wav(audio_bytes, desired_channels=1)
    audio = tf.squeeze(audio, axis=-1)
    sample_rate = tf.cast(sample_rate, tf.int32)
    tf.debugging.assert_equal(sample_rate, int(config["data"]["sample_rate_hz"]))

    sample_rate_hz = int(config["data"]["sample_rate_hz"])
    target_samples = int(sample_rate_hz * config["data"]["clip_duration_s"])
    hop_samples = int(sample_rate_hz * config["data"]["window_hop_s"])
    if hop_samples <= 0 or hop_samples > target_samples:
        raise ValueError("data.window_hop_s must be greater than 0 and no longer than clip_duration_s.")

    if training:
        audio = _apply_augmentations(audio, config)
    windows = _extract_windows(audio, target_samples, hop_samples)

    feature_shape = (
        1 + (target_samples - int(config["data"]["frame_length"]))
        // int(config["data"]["frame_step"]),
        int(config["data"]["num_mel_bins"]),
        1,
    )
    features = tf.map_fn(
        to_log_mel,
        windows,
        fn_output_signature=tf.TensorSpec(shape=feature_shape, dtype=tf.float32),
    )
    mask = tf.ones([tf.shape(features)[0]], dtype=tf.bool)
    return (features, mask), tf.cast(label, tf.float32)


def _shuffle_training_rows(df, seed):
    """Globally mix manifest rows before tf.data's bounded shuffle buffer.

    The fixed-v2 manifest is intentionally sorted for reproducibility. Without
    this full-dataframe shuffle, a bounded tf.data shuffle buffer can still
    expose long single-label runs to the optimizer.
    """
    return df.sample(frac=1.0, random_state=int(seed)).reset_index(drop=True)


def _make_file_dataset(df, config, split):
    training = split == "train"
    if training:
        df = _shuffle_training_rows(df, config["seed"])
    use_manifest_weights = (
        training and config["training"].get("sample_weighting") == "manifest"
    )
    if use_manifest_weights:
        dataset = tf.data.Dataset.from_tensor_slices(
            (
                df["filepath"].tolist(),
                df["label_id"].tolist(),
                df["sample_weight"].tolist(),
            )
        )
    else:
        dataset = tf.data.Dataset.from_tensor_slices(
            (df["filepath"].tolist(), df["label_id"].tolist())
        )

    if training:
        dataset = dataset.shuffle(
            int(config["data"]["shuffle_buffer"]),
            seed=int(config["seed"]),
            reshuffle_each_iteration=True,
        )

    to_log_mel = _build_log_mel_fn(config)
    if use_manifest_weights:
        def decode_with_weight(path, label, sample_weight):
            inputs, decoded_label = _decode_file(
                path, label, config, training, to_log_mel
            )
            return inputs, decoded_label, tf.cast(sample_weight, tf.float32)

        dataset = dataset.map(
            decode_with_weight,
            num_parallel_calls=tf.data.AUTOTUNE,
        )
    else:
        dataset = dataset.map(
            lambda path, label: _decode_file(path, label, config, training, to_log_mel),
            num_parallel_calls=tf.data.AUTOTUNE,
        )

    if split == "val" and config["data"]["cache_validation"]:
        dataset = dataset.cache()
    if split == "test" and config["data"]["cache_test"]:
        dataset = dataset.cache()

    feature_shape = (
        None,
        None,
        int(config["data"]["num_mel_bins"]),
        1,
    )
    batch_size = int(
        config["data"].get("file_batch_size", config["data"]["batch_size"])
    )
    if use_manifest_weights:
        dataset = dataset.padded_batch(
            batch_size,
            padded_shapes=((feature_shape, [None]), [], []),
            padding_values=(
                (tf.constant(0.0), tf.constant(False)),
                tf.constant(0.0),
                tf.constant(1.0),
            ),
        )
    else:
        dataset = dataset.padded_batch(
            batch_size,
            padded_shapes=((feature_shape, [None]), []),
            padding_values=((tf.constant(0.0), tf.constant(False)), tf.constant(0.0)),
        )
    return dataset.prefetch(tf.data.AUTOTUNE)


def _make_representative_window_dataset(df, config):
    """Build unaugmented individual windows for TFLite calibration."""
    dataset = tf.data.Dataset.from_tensor_slices(
        (df["filepath"].tolist(), df["label_id"].tolist())
    )
    to_log_mel = _build_log_mel_fn(config)
    dataset = dataset.map(
        lambda path, label: _decode_file(path, label, config, False, to_log_mel),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    dataset = dataset.flat_map(
        lambda inputs, label: tf.data.Dataset.from_tensor_slices(
            (inputs[0], tf.repeat(label, tf.shape(inputs[0])[0]))
        )
    )
    dataset = dataset.shuffle(
        int(config["data"]["shuffle_buffer"]),
        seed=int(config["seed"]),
        reshuffle_each_iteration=False,
    )
    return dataset.batch(int(config["data"]["batch_size"])).prefetch(tf.data.AUTOTUNE)


def build_datasets(config):
    manifest = load_manifest(config["data"]["manifest_path"])
    train_df = manifest[manifest["split"] == "train"].reset_index(drop=True)
    val_df = manifest[manifest["split"] == "val"].reset_index(drop=True)
    test_df = manifest[manifest["split"] == "test"].reset_index(drop=True)

    if train_df.empty or val_df.empty:
        raise ValueError("Manifest must contain non-empty train and val splits.")

    train_ds = _make_file_dataset(train_df, config, "train")
    val_ds = _make_file_dataset(val_df, config, "val")
    test_ds = _make_file_dataset(test_df, config, "test") if not test_df.empty else None

    return {
        "manifest": manifest,
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
        "train_ds": train_ds,
        "val_ds": val_ds,
        "test_ds": test_ds,
        "representative_window_ds": _make_representative_window_dataset(train_df, config),
    }
