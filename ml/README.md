# Model training

Use Python 3.11 in a virtual environment. Supply the training audio separately and keep generated files outside the source tree.

## ESP32 trigger

From `ml/esp32_trigger_model`, install `requirements.txt`. Configure the dataset path and output directory in a local copy of a YAML file from `configs/`. Train with `python train.py --config /path/to/config.yaml`. Export the saved Keras model with `python export_tflite.py --config /path/to/config.yaml --model /path/to/model.keras`.

For the final trigger, prepare source-disjoint splits with `build_fixed_dataset.py`. Use `mine_hard_negatives.py` and `build_hard_negative_dataset.py` to prepare the fine-tuning set. The V2 and V3 notebooks show the sequence, including representative samples for int8 calibration. The firmware embeds the V3 export.

## Raspberry Pi detector

From `ml/raspberry_detection_model`, install `requirements-colab.txt` and obtain the EfficientAT source and pretrained weights specified by the training notebook. Use the dataset preparation script for the selected configuration. Run `python train_efficientat_detector.py --dataset-root DATASET --config CONFIG --efficientat-root EFFICIENTAT --output-root OUTPUT`. The `raspberry_pi/` directory contains the ONNX Runtime inference entry point and its runtime requirements.

## Cry-type classifier

From `ml/raspberry_classification_model`, install `requirements-efficientat-colab.txt`. Supply labeled audio, build the split manifests with the matching `prepare_cry_type_*.py` script, and run `python train_efficientat_type_classifier.py --dataset-root DATASET --config CONFIG --efficientat-root EFFICIENTAT --output-root OUTPUT`. Pass the matching JSON file from `configs/` to each trainer. The runtime label map fixes the output class order.

For a portable runtime archive, run `python ml/raspberry_detection_model/build_raspberry_runtime.py --output-root /tmp/cry-monitor-runtime` from the repository root with `onnx` installed. Extract the archive and run `python run_cry_detector.py --self-test` in its package directory.

The receiver image runs `build_shared_onnx_pipeline.py` on the two deployment models to generate one shared feature encoder and two output heads. To exercise the same graphs on a workstation, install the receiver requirements and `onnx`, then run `python -m unittest discover -s ml/raspberry_detection_model/tests` from the repository root.
