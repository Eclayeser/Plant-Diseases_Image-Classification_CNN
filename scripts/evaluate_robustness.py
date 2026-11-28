"""Evaluate a trained model on corrupted copies of the validation or test split."""
import argparse
import csv
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from leafapp.config import ROOT
from leafapp.corruptions import CORRUPTIONS, SEVERITIES, make_corrupted_transform
from leafapp.eval_functions import calculate_metrics_per_loader
from leafapp.checkpoints import load_checkpoint
from leafapp.data import load_subset, make_batch_transform, split
from leafapp.tracking import (
    DEFAULT_ARTIFACT,
    NAMES,
    PROJECT_NAME,
    RUN_TYPES,
    build_tags,
    close_task,
    download_checkpoint,
    get_task,
    initialise_task,
    sanitise_name,
    upload_file,
    validate_issue_id,
)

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


def main(task_id, data_type, corruptions, limit, responsible, run_type, issue_id):
    """Evaluate the task's best checkpoint on clean and corrupted images, and log the results."""
    training_task = get_task(task_id)
    model, class_names, _, config = load_checkpoint(download_checkpoint(training_task, DEFAULT_ARTIFACT))
    config["data"].setdefault("num_workers", 0)

    # same split as evaluate.py: the seed and fraction come from the checkpoint's config
    _, val, test = split(load_subset(config["data"]["fraction"], config["seed"]), config["seed"])
    dataset = {"validation": val, "test": test}[data_type]
    if limit is not None:
        dataset = dataset.select(range(min(limit, len(dataset))))

    run_name = f"{sanitise_name(training_task.name)}_{task_id[:6]}_robustness_{data_type}"
    task, _ = initialise_task(
        config={
            "robustness": {"task_id": task_id, "split": data_type, "corruptions": corruptions, "limit": limit},
            "training": config,
        },
        project_name=PROJECT_NAME,
        task_name=f"{config['model']['type']} - {run_name}",
        tags=build_tags(run_type=run_type, model_type=config["model"]["type"], responsible=responsible,
                        task_type="evaluate_robustness.py", issue_id=issue_id, extra=[f"@split:{data_type}"]),
    )
    try:
        logger = task.get_logger()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)

        results = []
        for name, severity in corruption_settings(corruptions):
            metrics = evaluate_setting(model, dataset, config, class_names, device, name, severity)
            results.append({"corruption": name, "severity": severity, **metrics})
            print(f"{name:<10} severity {severity}: accuracy {metrics['accuracy']:.4f}, "
                  f"top-5 {metrics['top-5-accuracy']:.4f}, f1 {metrics['f1']:.4f}")
            # the clean result is logged at severity 0 of every corruption, so each line starts from it
            for series in (corruptions if name == "none" else [name]):
                for metric, value in metrics.items():
                    logger.report_scalar(title=metric, series=series, value=value, iteration=severity)

        results_path = save_results(add_accuracy_drops(results), RESULTS_DIR / f"{run_name}.csv")
        print(f"Saved results to {results_path}")
        upload_file(task, results_path, "robustness_results")
        close_task(task)
    except BaseException as exc:
        close_task(task, failed=True, message=str(exc))
        raise


if __name__ == "__main__":
    args = parse_args()
    main(args.task_id, args.split, args.corruptions, args.limit, args.responsible, args.run_type, args.issue_id)