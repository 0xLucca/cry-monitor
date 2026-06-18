from .config import load_config, merge_overrides


def build_datasets(*args, **kwargs):
    from .data import build_datasets as _build_datasets

    return _build_datasets(*args, **kwargs)


def load_manifest(*args, **kwargs):
    from .data import load_manifest as _load_manifest

    return _load_manifest(*args, **kwargs)


def export_c_array_header(*args, **kwargs):
    from .export import export_c_array_header as _export_c_array_header

    return _export_c_array_header(*args, **kwargs)


def export_tflite_models(*args, **kwargs):
    from .export import export_tflite_models as _export_tflite_models

    return _export_tflite_models(*args, **kwargs)


def build_model(*args, **kwargs):
    from .models import build_model as _build_model

    return _build_model(*args, **kwargs)


def run_training(*args, **kwargs):
    from .training import run_training as _run_training

    return _run_training(*args, **kwargs)


__all__ = [
    "build_datasets",
    "build_model",
    "export_c_array_header",
    "export_tflite_models",
    "load_config",
    "load_manifest",
    "merge_overrides",
    "run_training",
]
