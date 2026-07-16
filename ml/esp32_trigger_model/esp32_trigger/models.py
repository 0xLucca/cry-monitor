import tensorflow as tf


def _tiny_cnn(input_shape, config):
    channels = config["model"]["conv_channels"]
    dropout_rate = float(config["model"]["dropout_rate"])
    dense_units = int(config["model"]["dense_units"])

    inputs = tf.keras.Input(shape=input_shape, name="log_mel")
    x = inputs

    for index, filters in enumerate(channels):
        x = tf.keras.layers.Conv2D(
            filters,
            kernel_size=(3, 3),
            padding="same",
            use_bias=False,
            name=f"conv_{index}",
        )(x)
        x = tf.keras.layers.BatchNormalization(name=f"bn_{index}")(x)
        x = tf.keras.layers.ReLU(name=f"relu_{index}")(x)
        if index < len(channels) - 1:
            x = tf.keras.layers.MaxPool2D(pool_size=(2, 2), name=f"pool_{index}")(x)

    x = tf.keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = tf.keras.layers.Dense(dense_units, activation="relu", name="dense")(x)
    x = tf.keras.layers.Dropout(dropout_rate, name="dropout")(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="cry_probability")(x)
    return tf.keras.Model(inputs=inputs, outputs=outputs, name="esp32_trigger_tiny_cnn")


def _ds_cnn(input_shape, config):
    channels = config["model"]["conv_channels"]
    dropout_rate = float(config["model"]["dropout_rate"])

    inputs = tf.keras.Input(shape=input_shape, name="log_mel")
    x = tf.keras.layers.Conv2D(
        channels[0],
        kernel_size=(3, 3),
        strides=(2, 2),
        padding="same",
        use_bias=False,
        name="stem_conv",
    )(inputs)
    x = tf.keras.layers.BatchNormalization(name="stem_bn")(x)
    x = tf.keras.layers.ReLU(name="stem_relu")(x)

    for index, filters in enumerate(channels[1:]):
        x = tf.keras.layers.SeparableConv2D(
            filters,
            kernel_size=(3, 3),
            padding="same",
            use_bias=False,
            name=f"ds_conv_{index}",
        )(x)
        x = tf.keras.layers.BatchNormalization(name=f"ds_bn_{index}")(x)
        x = tf.keras.layers.ReLU(name=f"ds_relu_{index}")(x)

    x = tf.keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = tf.keras.layers.Dropout(dropout_rate, name="dropout")(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="cry_probability")(x)
    return tf.keras.Model(inputs=inputs, outputs=outputs, name="esp32_trigger_ds_cnn")


def _ds_cnn_v2(input_shape, config):
    """Higher-capacity depthwise-separable CNN for the corrected dataset."""
    channels = [int(value) for value in config["model"]["conv_channels"]]
    if len(channels) < 3:
        raise ValueError("ds_cnn_v2 requires at least three channel values.")
    dropout_rate = float(config["model"]["dropout_rate"])

    inputs = tf.keras.Input(shape=input_shape, name="log_mel")
    x = tf.keras.layers.Conv2D(
        channels[0],
        kernel_size=(3, 3),
        strides=(2, 2),
        padding="same",
        use_bias=False,
        name="stem_conv",
    )(inputs)
    x = tf.keras.layers.BatchNormalization(name="stem_bn")(x)
    x = tf.keras.layers.ReLU(name="stem_relu")(x)

    for index, filters in enumerate(channels[1:]):
        first_stride = (2, 2) if index == 0 else (1, 1)
        x = tf.keras.layers.SeparableConv2D(
            filters,
            kernel_size=(3, 3),
            strides=first_stride,
            padding="same",
            use_bias=False,
            name=f"ds_block_{index}_expand",
        )(x)
        x = tf.keras.layers.BatchNormalization(name=f"ds_block_{index}_expand_bn")(x)
        x = tf.keras.layers.ReLU(name=f"ds_block_{index}_expand_relu")(x)
        x = tf.keras.layers.SeparableConv2D(
            filters,
            kernel_size=(3, 3),
            padding="same",
            use_bias=False,
            name=f"ds_block_{index}_refine",
        )(x)
        x = tf.keras.layers.BatchNormalization(name=f"ds_block_{index}_refine_bn")(x)
        x = tf.keras.layers.ReLU(name=f"ds_block_{index}_refine_relu")(x)

    x = tf.keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = tf.keras.layers.Dropout(dropout_rate, name="dropout")(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="cry_probability")(x)
    return tf.keras.Model(inputs=inputs, outputs=outputs, name="esp32_trigger_ds_cnn_v2")


def build_model(input_shape, config):
    architecture = config["model"]["architecture"]
    if architecture == "tiny_cnn":
        return _tiny_cnn(input_shape, config)
    if architecture == "ds_cnn":
        return _ds_cnn(input_shape, config)
    if architecture == "ds_cnn_v2":
        return _ds_cnn_v2(input_shape, config)
    raise ValueError(f"Unsupported model architecture: {architecture}")
