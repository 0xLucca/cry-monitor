from pathlib import Path

import tensorflow as tf


def export_tflite_models(model, representative_window_ds, export_config):
    output_dir = Path(export_config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    float_tflite_path = output_dir / export_config["tflite_float_name"]
    int8_tflite_path = output_dir / export_config["tflite_int8_name"]
    rep_count = int(export_config["representative_samples"])

    float_converter = tf.lite.TFLiteConverter.from_keras_model(model)
    float_tflite = float_converter.convert()
    float_tflite_path.write_bytes(float_tflite)

    def representative_dataset():
        count = 0
        for features, _ in representative_window_ds.unbatch().batch(1):
            yield [features]
            count += 1
            if count >= rep_count:
                break

    int8_converter = tf.lite.TFLiteConverter.from_keras_model(model)
    int8_converter.optimizations = [tf.lite.Optimize.DEFAULT]
    int8_converter.representative_dataset = representative_dataset
    int8_converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    int8_converter.inference_input_type = tf.int8
    int8_converter.inference_output_type = tf.int8
    int8_tflite = int8_converter.convert()
    int8_tflite_path.write_bytes(int8_tflite)

    return {
        "float_tflite_path": float_tflite_path,
        "int8_tflite_path": int8_tflite_path,
    }


def export_c_array_header(tflite_path, header_path, array_name):
    model_bytes = Path(tflite_path).read_bytes()
    header_path = Path(header_path)
    header_path.parent.mkdir(parents=True, exist_ok=True)

    byte_lines = []
    for index in range(0, len(model_bytes), 12):
        chunk = model_bytes[index:index + 12]
        byte_lines.append(", ".join(f"0x{value:02x}" for value in chunk))

    guard = header_path.stem.upper() + "_H"
    header = [
        f"#ifndef {guard}",
        f"#define {guard}",
        "",
        "#include <stddef.h>",
        "#include <stdint.h>",
        "",
        f"const unsigned char {array_name}[] = {{",
    ]
    header.extend(f"    {line}," for line in byte_lines)
    header.extend(
        [
            "};",
            f"const unsigned int {array_name}_len = {len(model_bytes)};",
            "",
            f"#endif  /* {guard} */",
            "",
        ]
    )
    header_path.write_text("\n".join(header))
    return header_path
