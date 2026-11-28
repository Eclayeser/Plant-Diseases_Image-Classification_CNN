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