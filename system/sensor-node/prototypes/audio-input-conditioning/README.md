# Audio input conditioning

Process recorded microphone WAVs on the host so they more closely match the normalized reference audio. The tool writes conditioned WAVs and a summary of their levels and feature differences.

## Run the host experiment

Install the [ESP32 training dependencies](../../../../ml/README.md#esp32-trigger). Use matching filenames for the microphone recordings and reference WAVs, then replace the two input paths below. Run from `system/sensor-node`.

```sh
python prototypes/audio-input-conditioning/preprocess_rerecorded_dataset.py \
  --recorded-dir /path/to/microphone-wavs --reference-dir /path/to/reference-wavs \
  --output-dir /tmp/cry-conditioning/wavs \
  --summary-json /tmp/cry-conditioning/summary.json \
  --summary-csv /tmp/cry-conditioning/summary.csv
```

Review the summary to compare levels before and after conditioning. `compare_inference_against_references.py --help` lists the options for comparing trigger scores.

## Collect input over serial

The host scripts work from saved WAV files. For fresh recordings, use the [dataset rerecording guide](../audio-dataset-rerecord/README.md) to build and upload its capture firmware and connect to its serial port.
