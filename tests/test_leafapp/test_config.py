"""Check that YAML experiment settings load into a dictionary."""

import yaml
import json
import pytest
from leafapp.config import load_config, load_model_registry
from tests.shared_helpers import make_train_cfg


def test_load_config_reads_yaml_back_into_the_same_dict(tmp_path):
    cfg = make_train_cfg(tmp_path / "checkpoints")
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    assert load_config(path) == cfg, "Loaded config should match the YAML that was written"

MODELS = [
    {"name": f"Model {i}", "model_id": f"model-{i}"}
    for i in range(1, 4)
]

def test_load_legacy_single_model(tmp_path):
    path = tmp_path / "model.lock.json"
    path.write_text(json.dumps({"model_id": "model-1"}))
    assert load_model_registry(path) == {
        "model_id": "model-1",
        "models": [{"name": "Default", "model_id": "model-1"}],
    }

def test_load_three_models(tmp_path):
    path = tmp_path / "model.lock.json"
    registry = {"model_id": "model-1", "models": MODELS}
    path.write_text(json.dumps(registry))
    assert load_model_registry(path) == registry

@pytest.mark.parametrize("models, error", [
    ([MODELS[0], {**MODELS[1], "name": "Model 1"}], "duplicate model names"),
    ([MODELS[1]], "default"),
    ([{"name": "", "model_id": "model-1"}], "valid name"),
    ([{"name": 123, "model_id": "model-1"}], "valid name"),
    ([{"name": "Model 1", "model_id": ""}], "valid model_id"),
    ([{"name": "Model 1", "model_id": None}], "valid model_id"),
    ([MODELS[0], {**MODELS[1], "model_id": "model-1"}], "duplicate model IDs"),
    ([], "non-empty list"),
    ({}, "non-empty list"),
    (["invalid"], "each model must be an object"),
])

def test_invalid_registry(tmp_path, models, error):
    path = tmp_path / "model.lock.json"
    path.write_text(json.dumps({
        "model_id": "model-1",
        "models": models,
    }))

    with pytest.raises(ValueError, match=error):
        load_model_registry(path)

def test_load_model_registry_default_path(tmp_path, monkeypatch):
    import leafapp.config as config

    model_dir = tmp_path / "model"
    model_dir.mkdir()

    registry = {
        "model_id": "model-1",
        "models": MODELS,
    }

    (tmp_path / "model.lock.json").write_text(
        json.dumps(registry), encoding="utf-8"
    )

    monkeypatch.setattr(config, "MODEL_DIR", model_dir)

    assert load_model_registry() == registry