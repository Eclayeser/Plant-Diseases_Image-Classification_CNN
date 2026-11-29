"""Train a classifier, log validation metrics and save checkpoints."""

import argparse
import logging
from pathlib import Path
from datetime import datetime
import uuid
from dataclasses import dataclass

import torch
from torch import nn
from leafapp.config import load_config, ROOT
from leafapp.model_constructor import build_model
from leafapp.models.cnn import DEFAULT_DROPOUT_P, DEFAULT_POOLING
from leafapp.optimizer_constructor import choose_optimizer, DEFAULT_OPTIMIZER
from leafapp.data import get_loaders, NO_NORMALIZATION
from leafapp.checkpoints import save_checkpoint
from leafapp.early_stopping import EarlyStopping
from leafapp.eval_functions import (
    calculate_metrics_per_loader,
    calculate_f1_score,
    calculate_accuracy,
)
from leafapp.tracking import (
    close_task,
    initialise_task,
    log_epoch_metrics,
    log_confusion_matrix,
    upload_checkpoint,
    build_tags,
    PROJECT_NAME,
    add_tracking_args,
)


LOGGER = logging.getLogger(__name__)
DEFAULT_CHECKPOINT_INTERVAL = 5
VALIDATION_METRICS = ["accuracy", "f1", "confusion-matrix"]

def parse_args(argv=None):
    """
    Read the command-line arguments and return them.
    
    If argv is None, the real command line is used.
    """

    parser = argparse.ArgumentParser(description="Train a CNN model and save a checkpoint.")
    parser.add_argument("--config", default="configs/prototype.yaml", help="Path to the YAML config file for this run.")
    add_tracking_args(parser)
    parser.add_argument(
        "--save-interval",
        default=DEFAULT_CHECKPOINT_INTERVAL,
        metavar="SAVE_INTERVAL",
        help="Save a checkpoint every N epochs (default: %(default)s).",
        type=validate_checkpoint_interval,
    )
    return parser.parse_args(argv)

def validate_checkpoint_interval(value):
    """
    Ensures checkpoint interval is a positive integer. Raises otherwise
    """
    ivalue = int(value)
    if ivalue <= 0:
        raise argparse.ArgumentTypeError("--save-interval must be a positive integer.")
    return ivalue

def parse_patience(value):
    """
    Return patience as a positive int, or None when early stopping is off.

    Values edited in the ClearML UI can arrive as strings, so they are converted here.
    """
    if value in (None, "", "None"):
        return None
    message = f"patience must be a positive integer or empty, got {value!r}"
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ValueError(message)
    try:
        patience = int(value)
    except ValueError:
        raise ValueError(message) from None
    if patience <= 0:
        raise ValueError(message)
    return patience

def parse_epochs(value):
    """Return epochs as a positive int, converting UI-edited strings. Raises ValueError otherwise."""
    message = f"epochs must be a positive integer, got {value!r}"
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ValueError(message)
    try:
        epochs = int(value)
    except ValueError:
        raise ValueError(message) from None
    if epochs <= 0:
        raise ValueError(message)
    return epochs

def train_one_epoch(model, loader, criterion, optimizer, device):
    """
    Train the model for one pass over the loader, updating its weights.
    
    Raises ValueError if the loader is empty.
    Returns a dict with the epoch's average "loss", "accuracy" and "f1" (macro).
    """
    model.train()

    total_loss, total = 0, 0
    all_preds, all_labels = [], []

    for batch in loader:
        images, labels = batch["pixels"], batch["label"]
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()             # clear last batch's gradients
        logits = model(images)            # predict
        loss = criterion(logits, labels)  # how wrong?
        loss.backward()                   # work out how each weight should change
        optimizer.step()                  # change them
 
        batch_size = labels.size(0)
        total += batch_size

        total_loss += loss.item() * batch_size
        all_preds.append(logits.argmax(dim=1).cpu())
        all_labels.append(labels.cpu())

    if total == 0:
        raise ValueError("The loader produced no samples, so the metrics can't be computed")

    true_labels, predicted_labels = torch.cat(all_labels), torch.cat(all_preds)
    f1 = calculate_f1_score(true_labels, predicted_labels)
    accuracy = calculate_accuracy(true_labels, predicted_labels)

    epoch_metrics = {
        "loss": total_loss / total,
        "accuracy": accuracy,
        "f1": f1
    }

    return epoch_metrics


@dataclass
class TrainingRun:
    """State built up during a training run, so a failure can save and upload what exists so far."""
    task: object = None
    cfg: dict | None = None
    model: nn.Module | None = None
    class_names: list[str] | None = None
    history_metrics: dict | None = None
    checkpoint_path: Path | None = None
    best_checkpoint_path: Path | None = None
    best_checkpoint_pending: bool = False
    final_checkpoint_uploaded: bool = False
    best_checkpoint_uploaded: bool = False
    best_validation_loss: float = float("inf")


def checkpoint_contents(run):
    """Return the save_checkpoint arguments, or None if the run failed before they all existed."""
    contents = {
        "model": run.model,
        "cfg": run.cfg,
        "class_names": run.class_names,
        "history_metrics": run.history_metrics,
    }
    if any(value is None for value in contents.values()):
        return None
    return contents


def retry_checkpoint_saves(run):
    """Save the final checkpoint and any pending best checkpoint that a failed run did not save."""
    contents = checkpoint_contents(run)
    if contents is None:
        return
    retries = (
        (not run.final_checkpoint_uploaded, run.checkpoint_path,
         "Could not save the final checkpoint while handling a failed run"),
        (run.best_checkpoint_pending, run.best_checkpoint_path,
         "Could not retry saving the pending best checkpoint while handling a failed run"),
    )
    for needed, path, error_message in retries:
        if not needed or path is None:
            continue
        try:
            save_checkpoint(path=path, **contents)
        except Exception:
            LOGGER.exception(error_message)


def report_saved_checkpoints(run):
    """Print which checkpoint files exist after a failed run."""
    for path, label in ((run.checkpoint_path, "Final"), (run.best_checkpoint_path, "Best")):
        if path is not None and path.is_file():
            print(f"{label} checkpoint saved to {path}")


def upload_remaining_checkpoints(run):
    """Upload each saved checkpoint that was not uploaded before the run failed."""
    for path, name, already_uploaded in (
        (run.checkpoint_path, "final_checkpoint", run.final_checkpoint_uploaded),
        (run.best_checkpoint_path, "best_checkpoint", run.best_checkpoint_uploaded),
    ):
        if path is None or already_uploaded or not path.is_file():
            continue
        try:
            upload_checkpoint(run.task, path, name)
        except Exception:
            LOGGER.exception(f"Could not upload the {name} checkpoint while handling a failed run")


def save_and_upload_failure_artifacts(run, exc):
    """
    Preserve available checkpoints and mark the ClearML task as failed.

    Retries saving the final checkpoint and any pending validation-best checkpoint, logs and uploads saved checkpoint files, then closes the task as failed.
    Does nothing if no ClearML task was created.
    """
    if run.task is None:
        return
    retry_checkpoint_saves(run)
    report_saved_checkpoints(run)
    upload_remaining_checkpoints(run)
    close_task(run.task, failed=True, message=str(exc))


def apply_training_defaults(cfg: dict) -> None:
    """Fill in missing settings in place and prepare normalisation for ClearML."""
    data = cfg["data"]
    data.setdefault("augment", True)
    data.setdefault("normalize", NO_NORMALIZATION)
    # ClearML casts UI edits to the original type, so keep normalize as a string.
    if data["normalize"] is False:
        data["normalize"] = NO_NORMALIZATION
    elif data["normalize"] is True:
        data["normalize"] = "imagenet"
    data.setdefault("num_workers", 0)

    training = cfg["train"]
    training.setdefault("optimizer", DEFAULT_OPTIMIZER)
    training.setdefault("patience", None)  # None disables early stopping.
    training.setdefault("min_delta", 0.0)  # Any decrease in validation loss counts as improvement.

    model = cfg["model"]
    if model["type"] in ("BasicCNN", "RegularisedCNN"):
        model.setdefault("pooling", DEFAULT_POOLING)  # Record the default so it is visible in ClearML.
    if model["type"] == "RegularisedCNN" and model.get("regularisation") == "dropout":
        model.setdefault("dropout_p", DEFAULT_DROPOUT_P)


def start_training_task(run, config_path, responsible, run_type, issue_id):
    """Load the config, connect it to a new ClearML task and keep the connected config on the run."""
    run.cfg = load_config(ROOT / config_path)
    apply_training_defaults(run.cfg)

    config_name = Path(config_path).stem
    tags = build_tags(
        run_type=run_type,
        model_type=run.cfg["model"]["type"],
        responsible=responsible,
        task_type="train.py",
        issue_id=issue_id,
        extra=[f"@config-name:{config_name}"],
    )
    run.task, run.cfg = initialise_task(
        config=run.cfg,
        project_name=PROJECT_NAME,
        task_name=f"{run.cfg['model']['type']} - {config_name}",
        tags=tags,
    )
    # Use the connected config so edits made to a cloned ClearML task take effect.
    run.cfg["train"]["patience"] = parse_patience(run.cfg["train"]["patience"])
    run.cfg["train"]["epochs"] = parse_epochs(run.cfg["train"]["epochs"])


def set_seed(seed):
    """Seed PyTorch and make cuDNN deterministic so runs with the same seed repeat."""
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_training_data(run):
    """Return the training and validation loaders, and keep the class names on the run."""
    data = run.cfg["data"]
    train_loader, val_loader, _, run.class_names = get_loaders(
        fraction=data["fraction"],
        image_size=data["image_size"],
        batch_size=data["batch_size"],
        seed=run.cfg["seed"],
        normalize=data["normalize"],
        augment=data["augment"],
        num_workers=data["num_workers"],
    )
    return train_loader, val_loader


def choose_device():
    """Return the GPU if one is available, otherwise the CPU, and print which is used."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print(f"Training device: GPU ({torch.cuda.get_device_name(device)})")
    else:
        print("Training device: CPU (CUDA unavailable; falling back to CPU)")
    return device


def empty_history():
    """Return the per-epoch metric history with an empty list for each split."""
    return {
        metric: {"training": [], "validation": []}
        for metric in ("losses", "accuracies", "f1s")
    }


def set_checkpoint_paths(run):
    """Create the checkpoint directory and give the run unique final and best checkpoint paths."""
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_id = uuid.uuid4().hex[:6]
    checkpoint_dir = ROOT / run.cfg["train"]["checkpoint_dir"]
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    run.checkpoint_path = checkpoint_dir / f"{run.cfg['model']['type'].lower()}_{timestamp}_{run_id}.pt"
    run.best_checkpoint_path = run.checkpoint_path.with_name(f"{run.checkpoint_path.stem}_best.pt")


def make_early_stopping(train_cfg):
    """Return an EarlyStopping tracker, or None when patience is not set."""
    if train_cfg["patience"] is None:
        return None
    return EarlyStopping(patience=train_cfg["patience"], min_delta=train_cfg["min_delta"])


def validate(run, val_loader, criterion, device):
    """Return the validation loss and VALIDATION_METRICS for the current model."""
    return calculate_metrics_per_loader(
        model=run.model,
        loader=val_loader,
        device=device,
        class_names=run.class_names,
        criterion=criterion,  # triggers loss calculation
        metrics_list=VALIDATION_METRICS,
    )


def record_epoch(history_metrics, train_metrics, val_metrics):
    """Append this epoch's training and validation loss, accuracy and F1 to the history."""
    for history_key, metric_key in (("losses", "loss"), ("accuracies", "accuracy"), ("f1s", "f1")):
        history_metrics[history_key]["training"].append(train_metrics[metric_key])
        history_metrics[history_key]["validation"].append(val_metrics[metric_key])


def save_run_checkpoint(run, path):
    """Save the run's model, config, class names and history to path."""
    save_checkpoint(
        path=path,
        model=run.model,
        cfg=run.cfg,
        class_names=run.class_names,
        history_metrics=run.history_metrics,
    )


def save_best_checkpoint_if_improved(run, validation_loss):
    """Save the best checkpoint whenever validation loss reaches a new low."""
    # Any new low earns a checkpoint. Only a drop greater than min_delta resets early-stopping patience.
    if not validation_loss < run.best_validation_loss:
        return
    run.best_validation_loss = validation_loss
    run.best_checkpoint_pending = True
    save_run_checkpoint(run, run.best_checkpoint_path)
    run.best_checkpoint_pending = False


def log_epoch(logger, epoch_number, train_metrics, val_metrics, class_names):
    """Report this epoch's metrics and validation confusion matrix to ClearML."""
    log_epoch_metrics(
        logger=logger,
        epoch=epoch_number,
        training_metrics=train_metrics,
        validation_metrics={
            name: value
            for name, value in val_metrics.items()
            if name != "confusion-matrix"
        },
    )
    log_confusion_matrix(
        logger=logger,
        epoch=epoch_number,
        matrix=val_metrics["confusion-matrix"],
        class_names=class_names,
    )


def save_periodic_checkpoint(run, epoch_number):
    """Save a numbered checkpoint and try to upload it; a failed upload is logged, not raised."""
    epoch_checkpoint_path = run.checkpoint_path.with_name(
        f"{run.checkpoint_path.stem}_epoch_{epoch_number}.pt"
    )
    save_run_checkpoint(run, epoch_checkpoint_path)
    print(f"Saved checkpoint to {epoch_checkpoint_path}")
    try:
        upload_checkpoint(run.task, epoch_checkpoint_path, f"checkpoint_epoch_{epoch_number}")
    except Exception:
        LOGGER.exception(
            "Could not upload periodic checkpoint for epoch %s; local checkpoint saved to %s",
            epoch_number,
            epoch_checkpoint_path,
        )


def print_epoch_summary(epoch_number, train_metrics, val_metrics):
    """Print this epoch's training and validation loss, accuracy and F1."""
    print(
        f"Epoch {epoch_number}: "
        f"train loss {train_metrics['loss']:.3f}, train acc {train_metrics['accuracy']:.3f}, train f1 {train_metrics['f1']:.3f} | "
        f"val loss {val_metrics['loss']:.3f}, val acc {val_metrics['accuracy']:.3f}, val f1 {val_metrics['f1']:.3f}"
    )


def should_stop_early(early_stopping, validation_loss, epoch_number, logger):
    """Return True, after reporting the stop, when early stopping says training should end."""
    if early_stopping is None or not early_stopping.step(validation_loss):
        return False
    print(f"Stopped early after epoch {epoch_number}: no improvement for {early_stopping.patience} epochs")
    logger.report_single_value("stopped_epoch", epoch_number)
    return True


def main(config_path, responsible, run_type, issue_id, checkpoint_interval=DEFAULT_CHECKPOINT_INTERVAL):
    """
    Create a ClearML task and train a model using the config at config_path.

    Log training and validation metrics each epoch. Save the best, periodic
    and final checkpoints in checkpoint_dir and upload them to ClearML.
    If training fails after task creation, try to save and upload available
    checkpoints and mark the task as failed before re-raising the exception.
    """
    run = TrainingRun()
    try:
        start_training_task(run, config_path, responsible, run_type, issue_id)
        logger = run.task.get_logger()

        set_seed(run.cfg["seed"])
        train_loader, val_loader = load_training_data(run)
        run.model = build_model(run.cfg["model"], run.cfg["data"], run.class_names)
        device = choose_device()
        run.model.to(device)
        optimizer = choose_optimizer(run.model.parameters(), run.cfg["train"])

        run.history_metrics = empty_history()
        criterion = nn.CrossEntropyLoss()
        set_checkpoint_paths(run)
        early_stopping = make_early_stopping(run.cfg["train"])

        for epoch_number in range(1, run.cfg["train"]["epochs"] + 1):
            train_metrics = train_one_epoch(run.model, train_loader, criterion, optimizer, device)
            val_metrics = validate(run, val_loader, criterion, device)
            record_epoch(run.history_metrics, train_metrics, val_metrics)
            save_best_checkpoint_if_improved(run, val_metrics["loss"])
            log_epoch(logger, epoch_number, train_metrics, val_metrics, run.class_names)
            if epoch_number % checkpoint_interval == 0:
                save_periodic_checkpoint(run, epoch_number)
            print_epoch_summary(epoch_number, train_metrics, val_metrics)
            if should_stop_early(early_stopping, val_metrics["loss"], epoch_number, logger):
                break

        save_checkpoint(
            path=run.checkpoint_path,
            model=run.model,
            cfg=run.cfg,
            class_names=run.class_names,
            history_metrics=run.history_metrics,
        )
        print(f"Saved checkpoint to {run.checkpoint_path}")
        upload_checkpoint(run.task, run.checkpoint_path, "final_checkpoint")
        run.final_checkpoint_uploaded = True
        upload_checkpoint(run.task, run.best_checkpoint_path, "best_checkpoint")
        run.best_checkpoint_uploaded = True
        close_task(run.task)
    except BaseException as exc:
        save_and_upload_failure_artifacts(run, exc)
        raise

if __name__ == "__main__":
    args = parse_args()
    main(args.config, args.responsible, args.run_type, args.issue_id, args.save_interval)
