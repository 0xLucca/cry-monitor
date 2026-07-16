import argparse
from pathlib import Path

import tensorflow as tf

from esp32_trigger import export_c_array_header, export_tflite_models, load_config
from esp32_trigger.data import build_datasets


def parse_args():
    parser = argparse.ArgumentParser("Export a trained ESP32 trigger model to TFLite and C header")
    parser.add_argument("--config", default="./configs/default.yaml", help="Path to the YAML config file.")
    parser.add_argument("--model", required=True, help="Path to a saved Keras model.")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    datasets = build_datasets(config)
    model = tf.keras.models.load_model(args.model)
    tflite_paths = export_tflite_models(
        model,
        datasets["representative_window_ds"],
        config["export"],
    )
    header_path = export_c_array_header(
        tflite_paths["int8_tflite_path"],
        Path(config["export"]["output_dir"]) / config["export"]["c_header_name"],
        config["export"]["c_array_name"],
    )
    print(tflite_paths["float_tflite_path"])
    print(tflite_paths["int8_tflite_path"])
    print(header_path)


if __name__ == "__main__":
    main()
