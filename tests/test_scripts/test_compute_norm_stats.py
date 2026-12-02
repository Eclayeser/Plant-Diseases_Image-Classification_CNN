"""Check which training split supplies the normalisation statistics and how they are calculated."""

import re
from unittest.mock import Mock

import pytest
import torch

from scripts import compute_norm_stats


def flat_batch(images, red, green, blue):
    """A batch of 2x4 images in which every pixel has the same red, green and blue value."""
    return {"pixels": torch.tensor([red, green, blue]).view(1, 3, 1, 1).expand(images, 3, 2, 4)}


def printed_values(output, name):
    """The three channel values that the script printed after name."""
    line = next(line for line in output.splitlines() if line.startswith(f"{name}:"))
    return [float(number) for number in re.findall(r"-?\d+\.\d*", line)]


def test_stats_use_original_training_split_without_augmentation_or_normalisation(monkeypatch):
    train_batches = [{"pixels": torch.zeros(1, 3, 2, 2)}]
    loader = Mock(return_value=(train_batches, None, None, None))
    monkeypatch.setattr(compute_norm_stats, "get_loaders", loader)
    compute_norm_stats.main()

    loader.assert_called_once_with(
        fraction=0.2, image_size=128, batch_size=32, seed=42, augment=False, normalize=False,
    )


def test_stats_are_the_mean_and_standard_deviation_of_every_training_pixel(monkeypatch, capsys):
    """Worked example: a batch of one image, then a batch of two.

    Red is 0.5 and blue is 1 in every pixel, so neither varies. Green is 1 in the
    first image and 0 in the other two: its mean is 1/3 over all the pixels (the
    mean of the two batch means would be 1/2) and its variance is 1/3 - (1/3)^2 = 2/9.
    """
    train_batches = [
        flat_batch(1, red=0.5, green=1.0, blue=1.0),
        flat_batch(2, red=0.5, green=0.0, blue=1.0),
    ]
    monkeypatch.setattr(compute_norm_stats, "get_loaders", Mock(return_value=(train_batches, None, None, None)))

    compute_norm_stats.main()

    output = capsys.readouterr().out
    assert printed_values(output, "mean") == pytest.approx([0.5, 1 / 3, 1.0], abs=1e-4)
    assert printed_values(output, "std") == pytest.approx([0.0, (2 / 9) ** 0.5, 0.0], abs=1e-4)
