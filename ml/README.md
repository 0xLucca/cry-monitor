# Model training

Use Python 3.11 in a virtual environment. Supply the training audio separately and keep generated files outside the source tree.

## ESP32 trigger

From `ml/esp32_trigger_model`, install `requirements.txt`. Configure the dataset path and output directory in a local copy of a YAML file from `configs/`. Train with `python train.py --config /path/to/config.yaml`. Export the saved Keras model with `python export_tflite.py --config /path/to/config.yaml --model /path/to/model.keras`.
