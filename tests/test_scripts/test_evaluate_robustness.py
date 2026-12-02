"""Check robustness evaluation settings, metrics and CSV output."""

import csv
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from datasets import Dataset
from PIL import Image

from leafapp.checkpoints import save_checkpoint
from scripts import evaluate_robustness
from scripts.evaluate_robustness import (
    add_accuracy_drops,
    corruption_settings,
    evaluate_setting,
    parse_args,
    save_results,
)
from tests.shared_helpers import FAKE_CLASS_NAMES, VALID_NAME, make_tiny_model, make_train_cfg

TASK_ID = "abc123def456"


def patch_robustness_run(monkeypatch, tmp_path):
    """Make main use a tiny checkpoint, five fake photos per split and a fake ClearML task."""
    checkpoint_path = tmp_path / "tiny_best.pt"
    cfg = make_train_cfg(tmp_path, model={"channels": [8]})
    save_checkpoint(checkpoint_path, make_tiny_model(), cfg, FAKE_CLASS_NAMES, history_metrics={})
    images = [Image.new("RGB", (40, 40), color=(30 * i, 120, 60)) for i in range(5)]
    photos = Dataset.from_dict({"image": images, "label": [0, 1, 2, 3, 4]})
    task = MagicMock()
    monkeypatch.setattr(evaluate_robustness, "get_task", lambda task_id: SimpleNamespace(name="Wider CNN"))
    monkeypatch.setattr(evaluate_robustness, "download_checkpoint", lambda training_task, artifact: checkpoint_path)
    monkeypatch.setattr(evaluate_robustness, "load_subset", MagicMock(return_value="rows"))
    monkeypatch.setattr(evaluate_robustness, "split", MagicMock(return_value=(None, photos, photos)))
    monkeypatch.setattr(evaluate_robustness, "initialise_task", MagicMock(return_value=(task, {})))
    monkeypatch.setattr(evaluate_robustness, "upload_file", MagicMock())
    monkeypatch.setattr(evaluate_robustness, "close_task", MagicMock())
    monkeypatch.setattr(evaluate_robustness, "RESULTS_DIR", tmp_path / "robustness")
    return task


def test_settings_start_with_clean_then_every_severity():
    assert corruption_settings(["blur", "noise"]) == [
        ("none", 0),
        ("blur", 1), ("blur", 2), ("blur", 3),
        ("noise", 1), ("noise", 2), ("noise", 3),
    ]


def test_accuracy_drop_is_measured_from_the_clean_result():
    results = add_accuracy_drops([
        {"corruption": "none", "severity": 0, "accuracy": 0.97},
        {"corruption": "blur", "severity": 1, "accuracy": 0.90},
    ])
    assert [r["accuracy_drop"] for r in results] == [0.0, 7.0]


def test_parse_args_defaults_to_validation_and_all_corruptions():
    args = parse_args(["--task-id", "abc", "--responsible", VALID_NAME])
    assert args.split == "validation", "The test set should only be used when asked for"
    assert args.corruptions == ["brightness", "rotation", "blur", "noise", "jpeg"]
    assert args.limit is None


def test_save_results_writes_a_csv(tmp_path):
    results = [{"corruption": "none", "severity": 0, "accuracy": 0.97}]
    path = save_results(results, tmp_path / "out" / "results.csv")
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert rows == [{"corruption": "none", "severity": "0", "accuracy": "0.97"}]


def test_evaluate_setting_returns_the_metrics_for_one_corruption():
    images = [Image.new("RGB", (40, 40), color=(30 * i, 120, 60)) for i in range(5)]
    dataset = Dataset.from_dict({"image": images, "label": [0, 1, 2, 3, 4]})
    config = {"data": {"image_size": 32, "batch_size": 2, "normalize": False}}

    metrics = evaluate_setting(make_tiny_model(), dataset, config, FAKE_CLASS_NAMES,
                               torch.device("cpu"), "blur", 2)

    assert set(metrics) == {"accuracy", "top-5-accuracy", "f1"}
    assert all(0.0 <= value <= 1.0 for value in metrics.values()), "Metrics should be fractions"
    assert metrics["top-5-accuracy"] == 1.0, "With 5 classes the right one is always in the top 5"


def test_evaluate_setting_applies_its_corruption_and_the_checkpoint_normalisation(monkeypatch):
    images = [Image.new("RGB", (40, 40), color=(30 * i, 120, 60)) for i in range(5)]
    dataset = Dataset.from_dict({"image": images, "label": [0, 1, 2, 3, 4]})
    real_make_corrupted_transform = evaluate_robustness.make_corrupted_transform
    transforms_made = []

    def recording_make_corrupted_transform(*settings):
        transforms_made.append(settings)
        return real_make_corrupted_transform(*settings)

    monkeypatch.setattr(evaluate_robustness, "make_corrupted_transform", recording_make_corrupted_transform)
    normalised = {"data": {"image_size": 32, "batch_size": 2, "normalize": "plant_village"}}
    older_checkpoint = {"data": {"image_size": 32, "batch_size": 2}}  # saved before normalize was a setting

    for config, name, severity in [(normalised, "blur", 2), (older_checkpoint, "none", 0)]:
        evaluate_setting(make_tiny_model(), dataset, config, FAKE_CLASS_NAMES, torch.device("cpu"), name, severity)

    assert transforms_made == [
        (32, "plant_village", "blur", 2),
        (32, False, None, 0),  # the clean setting has no corruption
    ]


def test_main_evaluates_every_setting_and_saves_the_results(monkeypatch, tmp_path):
    task = patch_robustness_run(monkeypatch, tmp_path)
    real_evaluate_setting = evaluate_robustness.evaluate_setting
    dataset_sizes = []

    def recording_evaluate_setting(model, dataset, *args):
        dataset_sizes.append(len(dataset))
        return real_evaluate_setting(model, dataset, *args)

    monkeypatch.setattr(evaluate_robustness, "evaluate_setting", recording_evaluate_setting)

    evaluate_robustness.main(TASK_ID, "validation", ["blur"], 3, VALID_NAME, "debugging", "")

    evaluate_robustness.load_subset.assert_called_once_with(1.0, 0)  # the checkpoint's fraction and seed
    evaluate_robustness.split.assert_called_once_with("rows", 0)
    assert dataset_sizes == [3, 3, 3, 3], "--limit keeps only the first 3 photos for every setting"
    results_path = tmp_path / "robustness" / "wider-cnn_abc123_robustness_validation.csv"
    with open(results_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [(row["corruption"], row["severity"]) for row in rows] == [
        ("none", "0"), ("blur", "1"), ("blur", "2"), ("blur", "3"),
    ]
    assert rows[0]["accuracy_drop"] == "0.0"
    task_settings = evaluate_robustness.initialise_task.call_args.kwargs
    assert task_settings["task_name"] == "BasicCNN - wider-cnn_abc123_robustness_validation"
    assert task_settings["config"]["robustness"] == {
        "task_id": TASK_ID, "split": "validation", "corruptions": ["blur"], "limit": 3,
    }
    assert "@split:validation" in task_settings["tags"]
    assert task.get_logger.return_value.report_scalar.call_count == 12, "3 metrics for each of the 4 settings"
    evaluate_robustness.upload_file.assert_called_once_with(task, results_path, "robustness_results")
    evaluate_robustness.close_task.assert_called_once_with(task)


def test_main_marks_the_task_failed_when_an_evaluation_fails(monkeypatch, tmp_path):
    task = patch_robustness_run(monkeypatch, tmp_path)

    def broken_evaluate_setting(*args):
        raise RuntimeError("evaluation failed")

    monkeypatch.setattr(evaluate_robustness, "evaluate_setting", broken_evaluate_setting)

    with pytest.raises(RuntimeError, match="evaluation failed"):
        evaluate_robustness.main(TASK_ID, "test", ["blur"], None, VALID_NAME, "debugging", "")

    evaluate_robustness.upload_file.assert_not_called()
    evaluate_robustness.close_task.assert_called_once_with(task, failed=True, message="evaluation failed")
