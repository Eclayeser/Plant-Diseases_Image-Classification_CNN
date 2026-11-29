import json
import pytest

import leafapp.config as config
from leafapp.config import MODEL_FILE, LABELS_FILE, MODEL_CONFIG_FILE
from scripts import fetch_models_from_clearml as fetch

@pytest.mark.parametrize("count", [1, 3])
def test_download_configured_models(tmp_path, monkeypatch, count):
    model_ids = [f"model-{i}" for i in range(count)]
    registry = {
        "models": [
            {"name": f"Model {i}", "model_id": model_id}
            for i, model_id in enumerate(model_ids)
        ]
    }

    destination = tmp_path / "deployment" / "model"
    destination.parent.mkdir(parents=True)
    lock_file = destination.parent / "model.lock.json"
    lock_file.write_text(json.dumps(registry))
    monkeypatch.setattr(config, "MODEL_DIR", destination)
    monkeypatch.setattr(fetch, "MODEL_DIR", destination)

    downloaded = []
    files = (MODEL_FILE, LABELS_FILE, MODEL_CONFIG_FILE)

    def fake_download(model_id):
        downloaded.append(model_id)
        package = tmp_path / model_id
        package.mkdir()

        for name in files:
            (package / name).write_text(model_id)

        return package

    monkeypatch.setattr(fetch, "download_onnx_model_from_clearml", fake_download)

    fetch.main()

    assert downloaded == model_ids

    for model_id in model_ids:
        folder = destination if count == 1 else destination / model_id

        for name in files:
            assert (folder / name).read_text() == model_id

    if count > 1:
        assert not (destination / MODEL_FILE).exists()