"""Reusable ClearML helpers for experiment tracking."""
import argparse

import logging
from pathlib import Path
from typing import Any, Mapping
import numpy as np
from numpy.typing import ArrayLike


LOGGER = logging.getLogger(__name__)
RUN_TYPES = ("debugging", "exploring", "comparison", "production")    # see README.md to understand difference
NAMES = ("Mark Tarnavskyi", "Pranay Singh", "Illia Putintsev", "Javier Fimia", "Reon Carroll-Ito", "Gul Nil Kayalioglu", "Mario Westphalen Cavicchioli", "Karine Even-Mendoza", "Mina Lara Firat")
DEFAULT_ARTIFACT = "best_checkpoint"
ARTIFACTS = (DEFAULT_ARTIFACT, "final_checkpoint")
PROJECT_NAME = "Plant-Disease-Image-Classification"


def sanitise_name(value):
    """
    Sanitises name into lowercase kebab format.
    """
    slug = "-".join(value.lower().split())
    return slug


def validate_issue_id(value):
    """
    Ensures issue is in the right format. Raises otherwise
    """
    if value and not value.startswith("SGP-"):
        raise argparse.ArgumentTypeError("--issue-id must be in 'SGP-XXX' format.")
    return value


def add_tracking_args(
    parser,
    responsible_required=True,
    responsible_help="Name who is responsible for / triggered the run.",
):
    """Add the ClearML tracking arguments shared by the entry points: --responsible, --run-type and --issue-id."""
    parser.add_argument("--responsible", required=responsible_required, choices=NAMES, help=responsible_help)
    parser.add_argument("--run-type", choices=RUN_TYPES, default="debugging", help="Describe the purpose of the run.")
    parser.add_argument("--issue-id", default="", type=validate_issue_id, help="Pin issue identifier in format 'SGP-XXX'")


def initialise_task(
    config: Mapping[str, Any],
    project_name: str,
    task_name: str,
    tags: list[str] | None = None,
    output_uri: str | bool | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Create a ClearML task, connect the run configuration and return both.

    The returned config holds any values edited in the ClearML UI on a cloned
    task, so callers that build things from the config should use it.
    """
    from clearml import Task

    Task.set_random_seed(None)

    task = Task.init(
        project_name=project_name,
        task_name=task_name,
        tags=tags or [],
        auto_connect_frameworks=False,
        output_uri=output_uri,
        reuse_last_task_id=False,
    )
    connected_config = task.connect(dict(config))
    return task, to_plain_config(connected_config)


def get_task(task_id: str) -> Any:
    """Fetch an existing ClearML task by its ID."""
    from clearml import Task
    return Task.get_task(task_id=task_id)


def log_epoch_metrics(
    logger: Any,
    epoch: int,
    training_metrics: Mapping[str, float],
    validation_metrics: Mapping[str, float],
) -> None:
    """Report each training and validation metric for an epoch."""
    for phase, metrics in (
        ("training", training_metrics),
        ("validation", validation_metrics),
    ):
        for metric_name, value in metrics.items():
            logger.report_scalar(
                title=metric_name,
                series=phase,
                value=float(value),
                iteration=epoch,
            )


def build_non_zero_shapes(matrix: np.ndarray) -> list[dict[str, Any]]:
    """Create outlines around non-zero confusion matrix cells."""
    shapes = []
    for row_idx, row in enumerate(matrix):
        for col_idx, value in enumerate(row):
            if value > 0:
                shapes.append({
                    "type": "rect",
                    "x0": col_idx - 0.5,
                    "x1": col_idx + 0.5,
                    "y0": row_idx - 0.5,
                    "y1": row_idx + 0.5,
                    "line": {
                        "color": "rgba(60, 60, 60, 0.2)",
                        "width": 0.8,
                    },
                    "fillcolor": "rgba(0,0,0,0)",
                })
    return shapes


def build_confusion_layout(matrix: np.ndarray) -> dict[str, Any]:
    """Build cell labels and outlines from raw counts for the row-percentage heatmap."""

    layout = {
        "width": 1800,
        "height": 1500,
        "margin": {
            "l": 440,
            "r": 80,
            "t": 70,
            "b": 380,
        },
        "xaxis": {
            "tickangle": -60,
            "tickfont": {"size": 10},
            "automargin": True,
        },
        "yaxis": {
            "tickfont": {"size": 10},
            "automargin": True,
        },
        "colorscale": [
            [0.0, "#FFFFFF"],
            [0.15, "#FEE5D9"],
            [0.45, "#FC9272"],
            [0.75, "#DE2D26"],
            [1.0, "#7F0000"],
        ],
        "zmin": 0,
    }

    layout["shapes"] = build_non_zero_shapes(matrix)
    layout["text"] = [
        [str(int(value)) if value > 0 else "" for value in row]
        for row in matrix
    ]

    layout["texttemplate"] = "%{text}"
    layout["textfont"] = {"size": 10}

    return layout


def log_confusion_matrix(logger: Any, epoch: int, matrix: ArrayLike, class_names: list[str]) -> None:
    """Log a validation confusion matrix and the highest per-class error rates.

    Supply raw counts with true classes on rows and predictions on columns,
    both in class_names order. Cell labels show counts and colours show row percentages.
    """

    counts = np.asarray(matrix, dtype=float)
    row_totals = counts.sum(axis=1, keepdims=True)

    percentages = np.divide(
        counts,
        row_totals,
        out=np.zeros_like(counts),
        where=row_totals > 0,
    ) * 100

    layout = build_confusion_layout(counts)

    logger.report_confusion_matrix(
        title="Confusion Matrix (%)",
        series="validation",
        matrix=percentages,
        iteration=epoch,
        xaxis="Predicted label",
        yaxis="True label",
        xlabels=class_names,
        ylabels=class_names,
        yaxis_reversed=True,
        comment="Cell labels: raw counts. Colours: row-normalised percentages.",
        extra_layout={**layout, "zmax": 100},
    )

    log_class_error_rates(logger, epoch, counts, class_names)


def log_class_error_rates(logger: Any, epoch: int, matrix: ArrayLike, class_names: list[str]) -> None:
    """Log up to ten classes with the highest validation error rates.

    Rows of the raw count matrix are true classes and columns are predictions.
    Classes with no validation samples are excluded.
    """

    counts = np.asarray(matrix, dtype=float)
    row_counts = counts.sum(axis=1)
    correct_counts = np.diag(counts)

    error_rates = np.divide(
        row_counts - correct_counts,
        row_counts,
        out=np.zeros_like(row_counts),
        where=row_counts > 0,
    ) * 100

    valid_classes = np.flatnonzero(row_counts > 0)
    if len(valid_classes) == 0:
        return

    worst_classes = sorted(
        valid_classes,
        key=lambda i: (-error_rates[i], class_names[i]),
    )[:10]

    labels = [class_names[i] for i in worst_classes]
    values = [round(float(error_rates[i]), 2) for i in worst_classes]

    figure = {
        "data": [{
            "type": "bar",
            "orientation": "h",
            "x": values,
            "y": labels,
            "marker": {"color": "#B91C1C"},
            "hovertemplate": "%{y}: %{x:.2f}% misclassified<extra></extra>",
        }],
        "layout": {
            "height": 650,
            "margin": {"l": 420, "r": 70, "t": 60, "b": 70},
            "xaxis": {
                "title": "Misclassification rate (%)",
                "range": [0, 100],
            },
            "yaxis": {
                "title": "Actual class",
                "autorange": "reversed",
            },
            "showlegend": False,
        },
    }

    logger.report_plotly(
        title="Highest Class Error Rates",
        series="validation",
        figure=figure,
        iteration=epoch,
    )

def log_final_metrics(logger: Any, metrics: Mapping[str, Any]) -> None:
    """Report each single-number metric (e.g. accuracy, f1) as a ClearML single value."""
    for name, value in metrics.items():
        if not isinstance(value, (int, float)):
             continue
        logger.report_single_value(name=name, value=value)


def log_image(logger: Any, title: str, series: str, image_path: str | Path) -> None:
    """Log an image file to ClearML as a single evaluation image."""
    picture_path = Path(image_path)
    if not picture_path.is_file():
        raise FileNotFoundError(f"Image not found at {image_path}")
    logger.report_image(iteration=0, local_path=str(picture_path), title=title, series=series)


def upload_file(task: Any, path: str | Path, name: str) -> None:
    """Upload file as a ClearML task artifact."""
    artifact_path = Path(path)
    if not artifact_path.is_file():
        raise FileNotFoundError(f"File with name {name} not found at {path}")
    task.upload_artifact(
        name=name,
        artifact_object=artifact_path,
        wait_on_upload=True,
    )

def upload_checkpoint(task: Any, checkpoint_path: str | Path, name: str) -> None:
    """Upload a saved checkpoint as a ClearML task artifact."""
    upload_file(task, checkpoint_path, name)


def download_checkpoint(task: Any, artifact_name: str) -> Path:
    """Download a checkpoint artifact from a ClearML task and return its local path."""

    if artifact_name not in task.artifacts:
        raise KeyError(
            f"Task {task.id} has no artifact '{artifact_name}'. "
            f"Available: {list(task.artifacts)}"
        )

    local_path = task.artifacts[artifact_name].get_local_copy(raise_on_error=True)
    return Path(local_path)


def build_tags(run_type, model_type, responsible, task_type, issue_id="", extra=()):
    """Return the ClearML tags for a task."""
    tags = [
        f"@run-type:{run_type}",
        f"@model:{model_type}",
        f"@responsible:{sanitise_name(responsible)}",
        f"@task-type:{task_type}",
        *extra,
    ]
    if issue_id:
        tags.append(f"@issue:{issue_id}")
    return tags


def upload_onnx_model_to_clearml(
        task: Any,
        files: list[Path],
        name: str,
        tags: list[str],
        comment: str,
        config: dict
    ) -> str:
    """Upload files as one published ONNX model in the ClearML Models tab and return its ID."""
    from clearml import OutputModel

    model = OutputModel(
        task=task,
        name=name,
        tags=tags,
        framework="ONNX",
        config_dict=config
    )
    model.update_weights_package(
        weights_filenames=[str(path) for path in files],
        auto_delete_file=False,
        async_enable=False,
    )
    model.comment = comment
    model.publish()
    return model.id


def upload_dataset_to_clearml(folder: Path, name: str, tags: list[str], description: str) -> str:
    """Upload a folder as a finalised ClearML Dataset and return its ID."""
    from clearml import Dataset

    dataset = Dataset.create(
        dataset_name=name,
        dataset_project=PROJECT_NAME,
        dataset_tags=tags,
        description=description,
    )
    dataset.add_files(path=folder)  # keeps the <class name>/<n>.jpg layout
    dataset.upload()
    dataset.finalize()
    return dataset.id


def download_onnx_model_from_clearml(model_id: str) -> Path:
    """Download a published ClearML model package and return the folder it was extracted to."""
    from clearml import Model

    model = Model(model_id=model_id)
    return Path(model.get_weights_package(return_path=True, raise_on_error=True))


def download_dataset_from_clearml(dataset_id: str) -> Path:
    """Download a finalised ClearML Dataset and return the cached folder it was saved to."""
    from clearml import Dataset

    dataset = Dataset.get(dataset_id=dataset_id, only_completed=True)
    return Path(dataset.get_local_copy(raise_on_error=True))


def to_plain_config(value):
    """Recursively convert ClearML's connected proxy dicts into plain dicts and lists."""
    if isinstance(value, dict):
        return {key: to_plain_config(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_plain_config(item) for item in value]
    return value


def close_task(task: Any, *, failed: bool = False, message: str | None = None) -> None:
    """Close the ClearML task and mark it as failed when the run errors out."""
    if task is None:
        return

    if failed:
        try:
            task.add_tags("@status:failed")
        except Exception:
            LOGGER.exception("Could not add the @status:failed tag to the ClearML task")

        try:
            task.mark_failed(status_message=message or "Task failed")
        except Exception:
            LOGGER.exception("Could not mark the ClearML task as failed")
    try:
        task.close()
    except Exception:
        if failed:
            LOGGER.exception("Could not close the ClearML task after marking it as failed")
        else:
            raise
