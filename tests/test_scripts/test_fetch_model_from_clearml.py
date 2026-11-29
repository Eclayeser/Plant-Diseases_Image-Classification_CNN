import json
import pytest

from leafapp.config import MODEL_FILE, LABELS_FILE, MODEL_CONFIG_FILE
from scripts import fetch_model_from_clearml as fetch

@pytest.mark.parametrize("count", [1, 3])
def test_download_configured_models(tmp_path, monkeypatch, count):
    model_ids = [f"model-{i}" for i in range(count)]
    registry = {"model_id": model_ids[0]}

    if count > 1:
        registry["models"] = [
            {"name": f"Model {i}", "model_id": model_id}
            for i, model_id in enumerate(model_ids)
        ]

    lock_file = tmp_path / "model.lock.json"
    lock_file.write_text(json.dumps(registry))
    destination = tmp_path / "deployment" / "model"
    monkeypatch.setattr(fetch, "LOCK_FILE", lock_file)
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

    for i, model_id in enumerate(model_ids):
        folder = destination if count == 1 else destination / f"model_{i}"

        for name in files:
            assert (folder / name).read_text() == model_id

    if count > 1:
        assert not (destination / MODEL_FILE).exists()