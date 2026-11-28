import csv

from scripts.evaluate_robustness import add_accuracy_drops, corruption_settings, parse_args, save_results
from tests.shared_helpers import VALID_NAME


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


import torch
from datasets import Dataset
from PIL import Image

from scripts.evaluate_robustness import evaluate_setting
from tests.shared_helpers import FAKE_CLASS_NAMES, make_tiny_model


def test_evaluate_setting_returns_the_metrics_for_one_corruption():
    images = [Image.new("RGB", (40, 40), color=(30 * i, 120, 60)) for i in range(5)]
    dataset = Dataset.from_dict({"image": images, "label": [0, 1, 2, 3, 4]})
    config = {"data": {"image_size": 32, "batch_size": 2, "normalize": False}}

    metrics = evaluate_setting(make_tiny_model(), dataset, config, FAKE_CLASS_NAMES,
                               torch.device("cpu"), "blur", 2)

    assert set(metrics) == {"accuracy", "top-5-accuracy", "f1"}
    assert all(0.0 <= value <= 1.0 for value in metrics.values()), "Metrics should be fractions"
    assert metrics["top-5-accuracy"] == 1.0, "With 5 classes the right one is always in the top 5"