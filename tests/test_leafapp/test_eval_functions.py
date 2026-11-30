"""Test classification metrics, error examples and report writing."""

import re

import pytest
import torch
from torch import nn
from torch.nn import functional as F
from leafapp.eval_functions import (
    calculate_metrics_per_loader,
    calculate_most_confused_pairs,
    collect_misclassified_images,
)

CLASS_NAMES = ["healthy", "rust", "blight"]


class ExplodingModel(nn.Module):
    """Fails the test if the code under test runs the model at all."""

    def forward(self, x):
        raise AssertionError("model must not run here")


def logits_batch(labels, predictions):
    """A batch whose pixels are the logits themselves, so nn.Identity() predicts exactly predictions."""
    logits = 3.0 * F.one_hot(torch.tensor(predictions), num_classes=len(CLASS_NAMES)).float()
    return {"pixels": logits, "label": torch.tensor(labels)}


def make_logits_loader():
    """Two uneven batches (4 + 2 samples) whose pixels are the logits themselves.

    Used together with nn.Identity() so predictions are known exactly:
    batch 1 gets 3/4 right, batch 2 gets 0/2 right -> 3/6 overall,
    which differs from the per-batch mean (0.375).
    """
    return [
        logits_batch([0, 1, 2, 0], [0, 1, 2, 1]),
        logits_batch([0, 1], [2, 2]),
    ]


def make_worked_example_loader():
    """Five photos with hand-worked precision, recall and F1.

    true:      healthy  healthy  healthy  rust     rust
    predicted: healthy  healthy  blight   healthy  healthy

    healthy: 2 of its 4 predictions are right (precision 1/2) and 2 of its 3 photos
    are found (recall 2/3), so F1 is 4/7. rust is never predicted and blight is
    never the true class, so their precision, recall and F1 all count as 0.
    """
    return [logits_batch([0, 0, 0, 1, 1], [0, 0, 2, 0, 0])]


def test_metrics_are_computed_over_whole_loader_not_per_batch():
    loader = make_logits_loader()
    criterion = nn.CrossEntropyLoss()

    metrics = calculate_metrics_per_loader(
        nn.Identity(), loader, "cpu", CLASS_NAMES,
        criterion=criterion, metrics_list=["accuracy"],
    )

    all_logits = torch.cat([b["pixels"] for b in loader])
    all_labels = torch.cat([b["label"] for b in loader])
    assert metrics["accuracy"] == 0.5
    assert metrics["loss"] == pytest.approx(F.cross_entropy(all_logits, all_labels).item())


def test_precision_recall_and_f1_are_averaged_over_the_classes():
    metrics = calculate_metrics_per_loader(
        nn.Identity(), make_worked_example_loader(), "cpu", CLASS_NAMES,
        metrics_list=["precision", "recall", "f1"],
    )

    assert metrics["precision"] == pytest.approx((1 / 2 + 0 + 0) / 3, abs=1e-6)
    assert metrics["recall"] == pytest.approx((2 / 3 + 0 + 0) / 3, abs=1e-6)
    assert metrics["f1"] == pytest.approx((4 / 7 + 0 + 0) / 3, abs=1e-6)


def test_per_class_report_gives_each_class_its_own_numbers():
    metrics = calculate_metrics_per_loader(
        nn.Identity(), make_worked_example_loader(), "cpu", CLASS_NAMES,
        metrics_list=["per-class-metrics"],
    )

    report, report_text = metrics["per-class-metrics"]
    assert report["healthy"] == pytest.approx({"precision": 1 / 2, "recall": 2 / 3, "f1-score": 4 / 7, "support": 3})
    assert report["rust"] == {"precision": 0.0, "recall": 0.0, "f1-score": 0.0, "support": 2}
    # the printed table shows precision, recall, F1 and the number of photos for each class
    assert re.search(r"healthy\s+0\.50\s+0\.67\s+0\.57\s+3", report_text)
    assert re.search(r"rust\s+0\.00\s+0\.00\s+0\.00\s+2", report_text), "A class that is never predicted should show 0"


def test_top_3_accuracy_counts_a_true_class_ranked_in_the_first_three():
    """Four classes, so a true class can fall outside the top 3."""
    scores = [4.0, 3.0, 2.0, 1.0]  # every photo ranks the classes 0, 1, 2, 3
    loader = [{"pixels": torch.tensor([scores] * 4), "label": torch.tensor([0, 2, 3, 1])}]

    metrics = calculate_metrics_per_loader(
        nn.Identity(), loader, "cpu", [*CLASS_NAMES, "scab"],
        metrics_list=["accuracy", "top-3-accuracy"],
    )

    assert metrics["accuracy"] == 0.25, "Only the photo of class 0 has its true class ranked first"
    assert metrics["top-3-accuracy"] == 0.75, "The photo of class 3 has its true class ranked fourth"


def test_confusion_matrix_keeps_a_row_for_a_class_with_no_photos():
    loader = [logits_batch([0, 1], [0, 0])]  # blight is neither a true class nor a prediction

    metrics = calculate_metrics_per_loader(
        nn.Identity(), loader, "cpu", CLASS_NAMES, metrics_list=["confusion-matrix"],
    )

    assert metrics["confusion-matrix"].tolist() == [[1, 0, 0], [1, 0, 0], [0, 0, 0]]


def test_returns_empty_dict_without_running_model_when_nothing_requested():
    metrics = calculate_metrics_per_loader(
        ExplodingModel(), make_logits_loader(), "cpu", CLASS_NAMES,
        criterion=None, metrics_list=None,
    )

    assert metrics == {}


def test_raises_on_unknown_metric_and_on_empty_loader():
    with pytest.raises(ValueError, match="not recognised"):
        calculate_metrics_per_loader(
            nn.Identity(), make_logits_loader(), "cpu", CLASS_NAMES,
            metrics_list=["accuracy", "not-a-metric"],
        )

    with pytest.raises(ValueError, match="no samples"):
        calculate_metrics_per_loader(
            nn.Identity(), [], "cpu", CLASS_NAMES, metrics_list=["accuracy"],
        )


def test_structured_metrics_have_expected_shape_and_content():
    metrics = calculate_metrics_per_loader(
        nn.Identity(), make_logits_loader(), "cpu", CLASS_NAMES,
        metrics_list=["top-3-accuracy", "confusion-matrix", "per-class-metrics"],
    )

    # with 3 classes the true class is always within the top 3
    assert metrics["top-3-accuracy"] == 1.0

    confusion = metrics["confusion-matrix"]
    assert confusion.shape == (3, 3)
    assert confusion.sum() == 6
    assert confusion.trace() == 3  # correct predictions sit on the diagonal

    report_dict, report_text = metrics["per-class-metrics"]
    assert all(name in report_dict for name in CLASS_NAMES)
    assert all(name in report_text for name in CLASS_NAMES)
    
    
def test_confused_pairs_sorted_biggest_first():
    cm = [[50, 2, 1], [3, 40, 9], [0, 12, 35]]
    pairs = calculate_most_confused_pairs(cm, CLASS_NAMES, top_k=2) 
    expected = [(12, "blight", "rust"), (9, "rust", "blight")]
    assert pairs == expected, "Should list (count, true, predicted), biggest first"
    
    
def test_confused_pairs_list_true_class_before_predicted():
    cm = [[40, 1], [0, 50]]  # a single mistake is still listed
    names = ["early blight", "late blight"]
    pairs = calculate_most_confused_pairs(cm, names, top_k=2)
    expected = [(1, "early blight", "late blight")]
    assert pairs == expected, "Should name the true class first, then the predicted one"


def test_misclassified_keeps_only_mistakes_from_wanted_pairs():
    # make_logits_loader's mistakes, in loader order: (0, 1), then (0, 2) and (1, 2)
    found = collect_misclassified_images(
        nn.Identity(), make_logits_loader(), "cpu", wanted_pairs={(0, 1), (1, 2)}
    )

    pairs = [(true_class, guessed_class) for _, true_class, guessed_class in found]
    assert pairs == [(0, 1), (1, 2)], (
        "Should keep only the wanted mistakes, in loader order"
    )
    # each photo's pixels are its logits here, so (0, 1) is the photo scored [0, 3, 0]
    assert torch.equal(found[0][0], torch.tensor([0.0, 3.0, 0.0])), (
        "Should store each mistake with its own photo"
    )


def test_misclassified_stops_reading_once_it_has_max_images():
    def loader():
        yield make_logits_loader()[0]  # its only mistake is (0, 1)
        raise AssertionError("asked for another batch after max_images was reached")

    found = collect_misclassified_images(
        nn.Identity(), loader(), "cpu", wanted_pairs={(0, 1), (1, 2)}, max_images=1
    )

    pairs = [(true_class, guessed_class) for _, true_class, guessed_class in found]
    assert pairs == [(0, 1)], "Should stop as soon as it has max_images mistakes"


def test_misclassified_returns_nothing_without_running_model_when_nothing_wanted():
    found_with_zero_limit = collect_misclassified_images(
        ExplodingModel(), make_logits_loader(), "cpu", wanted_pairs={(0, 1)}, max_images=0
    )
    found_with_no_pairs = collect_misclassified_images(
        ExplodingModel(), make_logits_loader(), "cpu", wanted_pairs=set()
    )

    assert found_with_zero_limit == [], "Should return nothing when max_images is 0"
    assert found_with_no_pairs == [], "Should return nothing when no pairs are wanted"


def test_misclassified_raises_on_negative_max_images():
    with pytest.raises(ValueError, match="0 or more"):
        collect_misclassified_images(
            nn.Identity(), make_logits_loader(), "cpu", wanted_pairs={(0, 1)}, max_images=-1
        )