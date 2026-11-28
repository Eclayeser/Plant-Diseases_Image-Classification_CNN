"""Evaluate a trained model on corrupted copies of the validation or test split."""
import argparse
import csv
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from leafapp.config import ROOT
from leafapp.corruptions import CORRUPTIONS, SEVERITIES, make_corrupted_transform
from leafapp.tracking import NAMES, RUN_TYPES, validate_issue_id
from leafapp.data import make_batch_transform
from leafapp.eval_functions import calculate_metrics_per_loader

RESULTS_DIR = ROOT / "outputs" / "robustness"
SPLITS = ("validation", "test")
METRICS = ["accuracy", "top-5-accuracy", "f1"]


def parse_args(argv=None):
    """Read the command-line arguments and return them."""
    parser = argparse.ArgumentParser(description="Evaluate a trained model on corrupted images.")
    parser.add_argument("--task-id", required=True, help="ClearML training task ID.")
    parser.add_argument("--split", choices=SPLITS, default="validation", help="Split to corrupt (default: validation).")
    parser.add_argument("--corruptions", nargs="+", choices=list(CORRUPTIONS), default=list(CORRUPTIONS),
                        help="Corruptions to run (default: all).")
    parser.add_argument("--limit", type=int, default=None, help="Only use the first N images, for quick checks.")
    parser.add_argument("--responsible", required=True, choices=NAMES, help="Name who is responsible for the run.")
    parser.add_argument("--run-type", choices=RUN_TYPES, default="debugging", help="Describe the purpose of the run.")
    parser.add_argument("--issue-id", default="", type=validate_issue_id, help="Issue in format 'SGP-XXX'.")
    return parser.parse_args(argv)


def corruption_settings(names):
    """Return the settings to run: clean images first, then every severity of each corruption."""
    return [("none", 0)] + [(name, severity) for name in names for severity in SEVERITIES]


def add_accuracy_drops(results):
    """Add each result's accuracy drop in points, relative to the clean result (the first one)."""
    clean_accuracy = results[0]["accuracy"]
    for result in results:
        result["accuracy_drop"] = round((clean_accuracy - result["accuracy"]) * 100, 2)
    return results


def evaluate_setting(model, dataset, config, class_names, device, name, severity):
    """Run the model on the dataset with one corruption applied and return its metrics."""
    corruption = None if name == "none" else name
    transform = make_corrupted_transform(
        config["data"]["image_size"], config["data"].get("normalize", False), corruption, severity
    )
    dataset.set_transform(make_batch_transform(transform))
    loader = DataLoader(dataset, batch_size=config["data"]["batch_size"],
                        num_workers=config["data"].get("num_workers", 0))
    metrics = calculate_metrics_per_loader(
        model=model, loader=loader, device=device, class_names=class_names, metrics_list=METRICS
    )
    return {metric: float(metrics[metric]) for metric in METRICS}


def save_results(results, path):
    """Write the results to a CSV file and return its path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    return path