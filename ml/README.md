# Model training

The repository includes the exports used by the firmware and the receiver. Use these notebooks when you want to reproduce or update the models. Supply the training audio separately.

Use Python 3.11 in a virtual environment for local dataset preparation. The notebooks use `MyDrive/cry-monitor` as their example workspace. Set the Drive paths in each notebook to match where you keep the inputs.

## Microphone recordings

The training runs used recordings made with the ESP32 microphone. Follow the [rerecording guide](../system/sensor-node/prototypes/audio-dataset-rerecord/README.md#run-the-host-script) to play the source WAVs through a speaker and capture them. The script preserves the class folders and appends `_rerecorded` to each filename. The output paths below are relative to `ml/datasets`.

| Audio to play | Output folder |
| --- | --- |
| Cleaned Donate-a-Cry class folders | `donateacry-corpus-rerecorded-mic/donateacry_corpus_cleaned_and_updated_data` |
| ESC-50 and UrbanSound8K clips from the [normalized dataset](esp32_trigger_model/prepare_flat_dataset.py), using `--label non_cry` | `esp32_trigger_dataset_rerecorded_mic_noncry_random_run` |
| InfantCry-DBL Tier 1 class folders used by the cry-type classifier | `infantcry-dbl-tier1-rerecorded-mic` |

## ESP32 trigger

Use the [ESP32 cry detection notebook](esp32_trigger_model/train_trigger.ipynb) on a Colab GPU runtime with Python 3.12. Set the path to the source audio, then run the cells in order. The notebook builds the grouped V2 dataset, trains V2, mines hard negatives, and fine-tunes V3 from the V2 checkpoint. It saves the V3 manifest, int8 TFLite model, and firmware header in the run folder. [Colab runtime versions](https://research.google.com/colaboratory/runtime-version-faq.html).

To train from the command line, install `requirements.txt` from `ml/esp32_trigger_model` and run `python train.py --config /path/to/config.yaml`. In your config, set the manifest and output paths. For V3, set `initial_model_path` to the V2 checkpoint. Relative paths are resolved from the directory where you run the command.

## Receiver detector

The [receiver cry detection notebook](raspberry_detection_model/colab/train_detector.ipynb) trains and exports EfficientAT Binary V2. Place ICSD, ESC-50, UrbanSound8K, the cleaned Donate-a-Cry originals and the microphone recordings under `ml/datasets`. From `ml/raspberry_detection_model`, install `requirements-colab.txt` and run the following commands with the manifest exported by the ESP32 V3 notebook.

```sh
python ../raspberry_classification_model/prepare_yamnet_e1_dataset.py --donate-only --output-root generated/donateacry
python download_hard_negative_sources.py
python prepare_binary_dataset_v2.py --prepared-v1-root generated/donateacry --v3-manifest /path/to/dataset_manifest.csv
python build_colab_uploads_v2.py
```

The first command creates the Donate-a-Cry manifest and its five-second audio clips. For a corpus stored elsewhere, pass `--datasets-root` to the download and detector preparation commands and use `--donate-root` and `--donate-rerecorded-root` for the first command. Keep the folder layout recorded in the V3 manifest.

New builds select and crop local negatives using corpus-relative filenames. With the thesis inputs, this yields 43,677 examples. The bundled detector was trained on 43,672. To package that exact training set from a saved copy, run `python build_colab_uploads_v2.py --dataset-root /path/to/prepared/raspberry_binary_v2`. Copy the two ZIP files and `upload_manifest_v2.json` from `uploads/` to the notebook’s Drive upload folder.

## Cry-type classifier

The [receiver cry classification notebook](raspberry_classification_model/colab/train_classifier.ipynb) trains and exports EfficientAT Double-Tier V3. From `ml/raspberry_classification_model`, install `requirements-efficientat-colab.txt` and prepare the uploads.

```sh
python prepare_cry_type_dbl_tier12_v3.py
python build_cry_type_v3_uploads.py
```

Use `prepare_cry_type_dbl_tier12_v3.py --help` to set the labeled audio, microphone recordings, and background audio paths. Copy the two ZIP files and `cry_type_upload_manifest_v3.json` from `uploads/` to the notebook's Drive upload folder. The export includes the label map that fixes the output class order.

## Receiver runtime

For a portable runtime archive, run `python ml/raspberry_detection_model/build_raspberry_runtime.py --output-root /tmp/cry-monitor-runtime` from the repository root with `onnx` installed. Extract the archive and run `python run_cry_detector.py --self-test` in its package directory.

The receiver image runs `build_shared_onnx_pipeline.py` on the two deployment models to generate one shared feature encoder and two output heads. To exercise the same graphs on a workstation, install the receiver requirements and `onnx`, then run `python -m unittest discover -s ml/raspberry_detection_model/tests` from the repository root.
