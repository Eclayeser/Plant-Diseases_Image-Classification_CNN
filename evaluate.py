"""Evaluate a saved checkpoint and report metrics and classification errors."""

import argparse
import torch
from torch import nn
from pathlib import Path
from datetime import datetime
from leafapp.eval_functions import (
    calculate_metrics_per_loader,
    save_evaluation_report,
    calculate_most_confused_pairs,
    format_most_confused_pairs,
    collect_misclassified_images,
)
from leafapp.eval_plots import (
    plot_and_save_training_curve,
    plot_and_save_confusion_matrix,
    plot_and_save_misclassified_grid,
)
from leafapp.config import ROOT
from leafapp.data import get_loaders, get_normalization_stats
from leafapp.checkpoints import load_checkpoint
from leafapp.tracking import (
    sanitise_name,
    initialise_task,
    close_task,
    log_final_metrics,
    log_image,
    upload_file,
    get_task,
    download_checkpoint,
    DEFAULT_ARTIFACT,
    ARTIFACTS,
    build_tags,
    PROJECT_NAME,
    add_tracking_args,
)

REPORTS_DIR = ROOT / "outputs" / "eval_reports"
DIAGRAMS_DIR = ROOT / "outputs" / "diagrams"
ACCEPTED_DATA_TYPES = ("validation", "test")
METRICS_LIST = [
    "accuracy",
    "top-3-accuracy",
    "top-5-accuracy",
    "precision",
    "f1",
    "recall",
    "confusion-matrix",
    "per-class-metrics",
]


def parse_args(argv=None):
    """Read the command-line arguments (--checkpoint, --task-id, --split, --responsible, --run-type, --issue-id, --artifact) and return them."""

    parser = argparse.ArgumentParser(description="Evaluate a saved checkpoint on the validation or test set.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", help="Path to a local .pt checkpoint to evaluate.")
    source.add_argument("--task-id", help="ClearML training task ID to download the checkpoint from.")
    parser.add_argument("--split", choices=ACCEPTED_DATA_TYPES, default="validation", help="Which split to evaluate on (default: validation).")
    add_tracking_args(parser)
    parser.add_argument("--artifact", choices=ARTIFACTS, default=None, help=f"Which checkpoint artifact to download with --task-id (default: {DEFAULT_ARTIFACT}).")

    args = parser.parse_args(argv)

    if args.artifact is not None and args.task_id is None:
        parser.error("--artifact can only be used with --task-id")

    if args.artifact is None and args.task_id is not None:
        args.artifact = DEFAULT_ARTIFACT

    return args


def format_evaluation_report(
    checkpoint_path: str | Path,
    data_type: str,
    metrics: dict,
    confused_pairs: list[tuple[int, str, str]],
    *,
    curve_path: Path,
    matrix_path: Path,
    grid_path: Path,
) -> str:
    """Build the text report with diagram paths relative to the project root."""
    _, per_class_text = metrics["per-class-metrics"]
    return (
        f"---   Checkpoint: {checkpoint_path} | Data Set Chosen: {data_type.upper()}   ---\n"
        f"- Top-1 Accuracy: {metrics['accuracy']}\n"
        f"- Top-3 Accuracy: {metrics['top-3-accuracy']}\n"
        f"- Top-5 Accuracy: {metrics['top-5-accuracy']}\n"
        f"- Macro Precision: {metrics['precision']}\n"
        f"- Macro Recall: {metrics['recall']}\n"
        f"- Macro F1: {metrics['f1']}\n"
        "\n Per-Class Metrics:\n"
        f"{per_class_text}\n"
        " Most Confused Pairs (true -> predicted):\n"
        f"{format_most_confused_pairs(confused_pairs)}\n"
        "\n==============================   Diagrams   ==============================\n"
        f" - Training Curve (Historical Metrics): {curve_path.relative_to(ROOT)}\n"
        f" - Confusion Matrix: {matrix_path.relative_to(ROOT)}\n"
        f" - Misclassified Images: {grid_path.relative_to(ROOT)}\n"
    )


def resolve_checkpoint(checkpoint_path, task_id, artifact):
    """Return the local checkpoint path and a readable name, downloading from ClearML when a task ID is given."""
    if task_id is None:
        return checkpoint_path, Path(checkpoint_path).stem

    training_task = get_task(task_id)
    local_path = download_checkpoint(training_task, artifact)
    checkpoint_name = f"{sanitise_name(training_task.name)}_{task_id[:6]}_{artifact}"
    return local_path, checkpoint_name


def build_run_config(config, requested_checkpoint, task_id, artifact, data_type):
    """Return the configuration recorded on the ClearML evaluation task."""
    return {
        "evaluation": {
            "checkpoint": str(requested_checkpoint) if requested_checkpoint is not None else None,
            "task_id": task_id,
            "artifact": artifact,
            "split": data_type,
        },
        "training": config,
    }


def start_task(run_config, checkpoint_name, data_type, responsible, run_type, issue_id):
    """Create the ClearML evaluation task with its tags and return it."""
    model_type = run_config["training"]["model"]["type"]
    tags = build_tags(
        run_type=run_type,
        model_type=model_type,
        responsible=responsible,
        task_type="evaluate.py",
        issue_id=issue_id,
        extra=[f"@split:{data_type}"],
    )
    task, _ = initialise_task(
        config=run_config,
        project_name=PROJECT_NAME,
        task_name=f"{model_type} - {checkpoint_name} - {data_type}",
        tags=tags,
    )
    return task


def load_split(config, data_type):
    """Return the loader for the chosen split and the class names."""
    _, val_loader, test_loader, class_names = get_loaders(
        fraction=config["data"]["fraction"],
        image_size=config["data"]["image_size"],
        batch_size=config["data"]["batch_size"],
        seed=config["seed"],
        normalize=config["data"].get("normalize", False),
        num_workers=config["data"].get("num_workers", 0),
    )
    loaders = {"validation": val_loader, "test": test_loader}
    return loaders[data_type], class_names


def compute_metrics(model, loader, device, class_names):
    """Return every metric in METRICS_LIST for the model on the loader."""
    return calculate_metrics_per_loader(
        model=model,
        loader=loader,
        device=device,
        class_names=class_names,
        criterion=nn.CrossEntropyLoss(),
        metrics_list=METRICS_LIST,
    )


def find_misclassified_examples(model, loader, device, confused_pairs, class_names):
    """Return misclassified images for the most confused (true, predicted) class pairs."""
    wanted_pairs = {
        (class_names.index(true_name), class_names.index(predicted_name))
        for _, true_name, predicted_name in confused_pairs
    }
    return collect_misclassified_images(
        model=model,
        loader=loader,
        device=device,
        wanted_pairs=wanted_pairs,
    )


def make_run_name(checkpoint_name, data_type):
    """Return a unique, timestamped name for this evaluation's output files."""
    return f"{checkpoint_name}_{data_type}_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}"


def save_plots(run_name, history_metrics, metrics, class_names, misclassified, config):
    """Save the training curve, confusion matrix and misclassified grid, and return their paths."""
    plot_paths = {
        "curve_path": DIAGRAMS_DIR / f"{run_name}_training_curve.png",
        "matrix_path": DIAGRAMS_DIR / f"{run_name}_confusion_matrix.png",
        "grid_path": DIAGRAMS_DIR / f"{run_name}_misclassified_grid.png",
    }
    stats = get_normalization_stats(config["data"].get("normalize", False))
    mean, std = stats if stats is not None else (None, None)

    plot_and_save_training_curve(history_metrics, plot_paths["curve_path"])
    plot_and_save_confusion_matrix(metrics["confusion-matrix"], class_names, plot_paths["matrix_path"])
    plot_and_save_misclassified_grid(
        misclassified=misclassified,
        class_names=class_names,
        plot_path=plot_paths["grid_path"],
        mean=mean,
        std=std,
    )
    return plot_paths


def write_report(run_name, checkpoint_path, data_type, metrics, confused_pairs, plot_paths):
    """Save the text report locally and return its path."""
    report_path = REPORTS_DIR / f"{run_name}_report.txt"
    report = format_evaluation_report(checkpoint_path, data_type, metrics, confused_pairs, **plot_paths)
    save_evaluation_report(report, report_path)
    print(f"Saved evaluation report to {report_path.relative_to(ROOT)}")
    return report_path


def upload_results(task, logger, report_path, plot_paths):
    """Log the plots and upload the report to the ClearML task."""
    log_image(logger, "evaluation", "confusion_matrix", plot_paths["matrix_path"])
    log_image(logger, "evaluation", "misclassified_grid", plot_paths["grid_path"])
    if plot_paths["curve_path"].is_file():
        log_image(logger, "evaluation", "training_curve", plot_paths["curve_path"])
    upload_file(task, report_path, "evaluation_report")


def main(checkpoint_path: str | Path | None, data_type: str, responsible, run_type, issue_id, task_id, artifact):
    """
    Evaluate a saved checkpoint on the validation or test set.

    Log metrics to ClearML and save the text report, confusion matrix and
    misclassified-image grid locally and to the evaluation task. Include a
    training curve when the checkpoint contains metric history to plot.
    """
    if data_type not in ACCEPTED_DATA_TYPES:
        raise ValueError(f"data_type should be one of {ACCEPTED_DATA_TYPES}")

    requested_checkpoint = checkpoint_path

    checkpoint_path, checkpoint_name = resolve_checkpoint(checkpoint_path, task_id, artifact)

    # load checkpoint info
    model, _, history_metrics, config = load_checkpoint(checkpoint_path)

    # Set default value for num_workers to 0 if not present in config
    config["data"].setdefault("num_workers", 0)

    run_config = build_run_config(config, requested_checkpoint, task_id, artifact, data_type)
    task = start_task(run_config, checkpoint_name, data_type, responsible, run_type, issue_id)
    logger = task.get_logger()

    target_data, class_names = load_split(config, data_type)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    overall_metrics = compute_metrics(model, target_data, device, class_names)
    log_final_metrics(logger, overall_metrics)
    confused_pairs = calculate_most_confused_pairs(
        cm=overall_metrics["confusion-matrix"],
        class_names=class_names,
    )
    misclassified = find_misclassified_examples(model, target_data, device, confused_pairs, class_names)

    run_name = make_run_name(checkpoint_name, data_type)
    plot_paths = save_plots(run_name, history_metrics, overall_metrics, class_names, misclassified, config)
    report_path = write_report(run_name, checkpoint_path, data_type, overall_metrics, confused_pairs, plot_paths)
    upload_results(task, logger, report_path, plot_paths)

    close_task(task)


if __name__ == "__main__":
    args = parse_args()
    main(args.checkpoint, args.split, args.responsible, args.run_type, args.issue_id, args.task_id, args.artifact)
