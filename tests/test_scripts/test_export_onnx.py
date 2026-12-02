"""Check the ONNX export: its arguments, input normalisation, parity check and ClearML upload."""

import copy
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from torch import nn
from torchvision import transforms

from leafapp.checkpoints import load_checkpoint, save_checkpoint
from leafapp.config import LABELS_FILE, MODEL_CONFIG_FILE, MODEL_DIR, MODEL_FILE
from leafapp.data import IMAGENET_MEAN, IMAGENET_STD, PLANT_VILLAGE_MEAN, PLANT_VILLAGE_STD
from leafapp.tracking import DEFAULT_ARTIFACT
from scripts import export_onnx
from scripts.export_onnx import build_export_model, check_parity, parse_args
from tests.shared_helpers import FAKE_CLASS_NAMES, FAKE_IMAGE_SIZE, VALID_NAME, make_tiny_model, make_train_cfg

TASK_ID = "abc123def456"


def patch_tiny_checkpoint(tmp_path, monkeypatch, data=None):
    """Save a tiny untrained checkpoint and make the script download it from a fake ClearML task.

    data adds settings to the checkpoint's data config. Without it the config has no
    normalize setting, like a checkpoint saved before that setting existed.
    """
    checkpoint_path = tmp_path / "tiny_best.pt"
    cfg = make_train_cfg(tmp_path, data=data, model={"channels": [8]})
    save_checkpoint(checkpoint_path, make_tiny_model(), cfg, FAKE_CLASS_NAMES, history_metrics={})
    training_task = SimpleNamespace(name="BasicCNN - tiny", id=TASK_ID)
    monkeypatch.setattr(export_onnx, "get_task", lambda task_id: training_task)
    monkeypatch.setattr(export_onnx, "download_checkpoint", lambda task, artifact: checkpoint_path)
    return checkpoint_path, training_task


@pytest.fixture
def tiny_checkpoint(tmp_path, monkeypatch):
    return patch_tiny_checkpoint(tmp_path, monkeypatch)


@pytest.mark.parametrize("normalize, mean, std", [
    ("imagenet", IMAGENET_MEAN, IMAGENET_STD),
    (True, IMAGENET_MEAN, IMAGENET_STD),        # older configs
    ("plant_village", PLANT_VILLAGE_MEAN, PLANT_VILLAGE_STD),
])
def test_build_export_model_prepends_normalization(normalize, mean, std):
    x = torch.rand(1, 3, FAKE_IMAGE_SIZE, FAKE_IMAGE_SIZE)
    model = make_tiny_model().eval()
    out = build_export_model(model, normalize)(x)
    normalised = (x - torch.tensor(mean).view(1, 3, 1, 1)) / torch.tensor(std).view(1, 3, 1, 1)
    assert torch.allclose(out, model(normalised), atol=1e-6), "The export should normalise, then run the model"


def test_build_export_model_without_normalization_leaves_input_unchanged():
    x = torch.rand(1, 3, 8, 8)
    model = build_export_model(nn.Identity(), False)
    assert torch.equal(model(x), x)
    assert not model.training


def test_parse_args_reads_the_task_id_and_defaults():
    args = parse_args(["--task-id", TASK_ID])
    assert args.task_id == TASK_ID
    assert args.out == MODEL_DIR
    assert args.upload is False
    assert args.responsible is None


def test_parse_args_requires_a_task_id():
    with pytest.raises(SystemExit):
        parse_args([])


def test_parse_args_upload_requires_responsible():
    with pytest.raises(SystemExit):
        parse_args(["--task-id", TASK_ID, "--upload"])


def test_parse_args_accepts_upload_with_responsible():
    args = parse_args(["--task-id", TASK_ID, "--upload", "--responsible", VALID_NAME])
    assert args.upload is True
    assert args.responsible == VALID_NAME


def test_check_parity_rejects_a_model_that_differs_from_the_onnx_file(tiny_checkpoint, tmp_path):
    checkpoint_path, _ = tiny_checkpoint
    out_dir = tmp_path / "export"
    export_onnx.main(TASK_ID, out_dir=out_dir)
    model = load_checkpoint(checkpoint_path)[0]
    different = copy.deepcopy(model)
    with torch.no_grad():
        different.head[-1].bias += 1.0
    sample = torch.rand(1, 3, FAKE_IMAGE_SIZE, FAKE_IMAGE_SIZE)

    check_parity(model, out_dir / MODEL_FILE, sample)  # the exported model matches its own ONNX file
    with pytest.raises(ValueError, match="ONNX output differs from PyTorch"):
        check_parity(different, out_dir / MODEL_FILE, sample)


@pytest.mark.filterwarnings("ignore::torch.jit.TracerWarning")  # it notes that the mean and std become constants
def test_main_puts_the_checkpoint_normalisation_into_the_onnx_graph(tmp_path, monkeypatch):
    checkpoint_path, _ = patch_tiny_checkpoint(tmp_path, monkeypatch, data={"normalize": "plant_village"})
    out_dir = tmp_path / "export"

    export_onnx.main(TASK_ID, out_dir=out_dir)

    model = load_checkpoint(checkpoint_path)[0]
    normalise_then_model = nn.Sequential(transforms.Normalize(PLANT_VILLAGE_MEAN, PLANT_VILLAGE_STD), model)
    pixels = torch.rand(1, 3, FAKE_IMAGE_SIZE, FAKE_IMAGE_SIZE)  # values from 0 to 1, as the app sends them
    check_parity(normalise_then_model, out_dir / MODEL_FILE, pixels)  # raises if the ONNX file gives other scores
    model_config = json.loads((out_dir / MODEL_CONFIG_FILE).read_text())
    assert model_config["normalization_in_graph"] == "plant_village"


def test_main_uploads_the_exported_files_when_asked(tiny_checkpoint, tmp_path, monkeypatch, capsys):
    _, training_task = tiny_checkpoint
    upload_export = MagicMock(return_value="model-id-1")
    monkeypatch.setattr(export_onnx, "upload_export", upload_export)
    out_dir = tmp_path / "export"

    export_onnx.main(TASK_ID, out_dir=out_dir, upload=True, responsible=VALID_NAME, run_type="production")

    sent = upload_export.call_args.kwargs
    assert sent["training_task"] is training_task
    assert sent["files"] == [out_dir / MODEL_FILE, out_dir / LABELS_FILE, out_dir / MODEL_CONFIG_FILE]
    assert all(path.is_file() for path in sent["files"])
    assert sent["responsible"] == VALID_NAME
    assert sent["model_config"]["source_task_id"] == TASK_ID
    assert "Uploaded and published ClearML model model-id-1" in capsys.readouterr().out


def test_upload_export_publishes_the_files_as_one_clearml_model(monkeypatch, tmp_path):
    training_task = SimpleNamespace(name="BasicCNN - tiny", id=TASK_ID)
    export_task = MagicMock()
    initialise_task = MagicMock(return_value=(export_task, {}))
    upload_model = MagicMock(return_value="model-id-1")
    close_task = MagicMock()
    monkeypatch.setattr(export_onnx, "initialise_task", initialise_task)
    monkeypatch.setattr(export_onnx, "upload_onnx_model_to_clearml", upload_model)
    monkeypatch.setattr(export_onnx, "close_task", close_task)
    config = {"model": {"type": "BasicCNN"}}
    files = [tmp_path / MODEL_FILE]

    model_id = export_onnx.upload_export(
        training_task, config, files, VALID_NAME, "production", "SGP-104", {"image_size": FAKE_IMAGE_SIZE},
    )

    assert model_id == "model-id-1"
    task_settings = initialise_task.call_args.kwargs
    assert task_settings["task_name"] == "BasicCNN - tiny - abc123 - onnx"
    assert task_settings["config"] == {
        "export": {"source_task_id": TASK_ID, "source_artifact": DEFAULT_ARTIFACT},
        "training": config,
    }
    assert task_settings["tags"] == [
        "@run-type:production",
        "@model:BasicCNN",
        "@responsible:mark-tarnavskyi",
        "@task-type:export_onnx.py",
        "@issue:SGP-104",
    ]
    published = upload_model.call_args.kwargs
    assert published["task"] is export_task
    assert published["files"] == files
    assert published["config"] == {"image_size": FAKE_IMAGE_SIZE}
    close_task.assert_called_once_with(export_task)
