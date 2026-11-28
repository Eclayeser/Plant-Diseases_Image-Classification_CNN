import pytest
import torch

from leafapp.corruptions import Corrupt


def make_image(value=0.6):
    """A small 3-channel image with every pixel set to value."""
    return torch.full((3, 8, 8), value)


@pytest.mark.parametrize("severity, factor", [(1, 0.7), (2, 0.5), (3, 0.3)])
def test_brightness_darkens_by_the_severity_factor(severity, factor):
    corrupted = Corrupt("brightness", severity)(make_image(0.6))
    assert torch.allclose(corrupted, torch.full((3, 8, 8), 0.6 * factor)), "Brightness should scale every pixel"


def test_corruption_keeps_the_image_shape():
    corrupted = Corrupt("brightness", 2)(make_image())
    assert corrupted.shape == (3, 8, 8), "Corruption should not change the image shape"


def test_output_stays_between_zero_and_one():
    image = torch.linspace(0, 1, 3 * 8 * 8).reshape(3, 8, 8)
    corrupted = Corrupt("brightness", 3)(image)
    assert corrupted.min() >= 0 and corrupted.max() <= 1, "Pixels should stay in [0, 1]"


def test_unknown_corruption_is_rejected():
    with pytest.raises(ValueError, match="Unknown corruption"):
        Corrupt("snow", 1)


@pytest.mark.parametrize("severity", [0, 4, "2"])
def test_invalid_severity_is_rejected(severity):
    with pytest.raises(ValueError, match="severity must be one of"):
        Corrupt("brightness", severity)


def test_rotation_fills_the_corners_with_black():
    image = torch.ones(3, 32, 32)
    rotated = Corrupt("rotation", 3)(image)  # 45 degrees
    assert rotated[:, 0, 0].eq(0).all(), "The corner rotated out of view should be black"
    assert rotated[:, 16, 16].eq(1).all(), "The centre should still be image content"


def test_blur_spreads_a_bright_pixel_to_its_neighbours():
    image = torch.zeros(3, 32, 32)
    image[:, 16, 16] = 1.0
    blurred = Corrupt("blur", 2)(image)
    assert blurred[:, 16, 16].max() < 1.0, "The bright pixel should lose some of its brightness"
    assert blurred[:, 16, 17].min() > 0.0, "Its neighbours should get some of it"


def test_blur_leaves_a_flat_image_unchanged():
    image = torch.full((3, 32, 32), 0.6)
    assert torch.allclose(Corrupt("blur", 3)(image), image), "Blurring a single colour changes nothing"