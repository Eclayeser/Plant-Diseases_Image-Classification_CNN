"""Load experiment settings and define shared project paths."""

from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "deployment" / "model"
MODEL_FILE = "model.onnx"
LABELS_FILE = "labels.json"
MODEL_CONFIG_FILE = "model_config.json"


def load_config(path):
    """
    Load a YAML config file and return it as a dict.
    """
    import yaml  # important to keep inside the function; the deployed app without pyyaml

    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)      # turns the YAML into a normal Python dict
    return cfg

def load_model_registry(path=None):
    """Read the model configuration and validate selectable models."""
    path = Path(path) if path is not None else MODEL_DIR.parent / "model.lock.json"

    with path.open(encoding="utf-8") as file:
        registry = json.load(file)

    default_model_id = registry["model_id"]

    if "models" not in registry:
        registry["models"] = [
            {"name": "Default", "model_id": default_model_id}
        ]

    models = registry["models"]

    if not isinstance(models, list) or not models:
        raise ValueError("models must be a non-empty list")

    names = []
    model_ids = []

    for model in models:
        if not isinstance(model, dict):
            raise ValueError("each model must be an object")

        name = model.get("name")
        model_id = model.get("model_id")

        if not isinstance(name, str) or not name.strip():
            raise ValueError("each model must have a valid name")
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("each model must have a valid model_id")

        names.append(name)
        model_ids.append(model_id)

    if len(names) != len(set(names)):
        raise ValueError("duplicate model names are not allowed")
    if len(model_ids) != len(set(model_ids)):
        raise ValueError("duplicate model IDs are not allowed")
    if default_model_id not in model_ids:
        raise ValueError("default model must be registered")
    return registry