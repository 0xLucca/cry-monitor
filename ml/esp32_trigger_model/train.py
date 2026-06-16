import argparse
import json

from esp32_trigger import load_config, run_training


def parse_args():
    parser = argparse.ArgumentParser("Train the ESP32 cry trigger model")
    parser.add_argument("--config", default="./configs/default.yaml", help="Path to the YAML config file.")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    results = run_training(config)

    summary = {
        "output_dir": str(results["output_dir"]),
        "best_model_path": str(results["best_model_path"]),
        "float_tflite_path": str(results["float_tflite_path"]),
        "int8_tflite_path": str(results["int8_tflite_path"]),
        "c_header_path": str(results["c_header_path"]),
        "evaluation": results["evaluation"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
