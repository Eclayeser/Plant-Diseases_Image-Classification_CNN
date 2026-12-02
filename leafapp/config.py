"""Load experiment settings and define shared project paths and constants."""

from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "deployment" / "model"
MODEL_FILE = "model.onnx"
LABELS_FILE = "labels.json"
MODEL_CONFIG_FILE = "model_config.json"
NUM_CLASSES = 39  # labels in plant_village, including the class for photos without a leaf
DEFAULT_IMAGE_SIZE = 128  # side in pixels of the square images the loaders produce and the models expect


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

    models = registry.get("models")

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
    return registry