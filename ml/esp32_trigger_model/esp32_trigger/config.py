from copy import deepcopy
from pathlib import Path

import yaml


def merge_overrides(base, overrides):
    result = deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge_overrides(result[key], value)
        else:
            result[key] = value
    return result


def load_config(path, overrides=None):
    config_path = Path(path)
    config = yaml.safe_load(config_path.read_text())
    if overrides:
        config = merge_overrides(config, overrides)
    return config
