"""Check image corruption transforms at different severities."""

import pickle

import pytest
import torch
from PIL import Image

from leafapp.corruptions import Corrupt, make_corrupted_transform
from leafapp.data import make_transforms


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


def test_stronger_blur_takes_more_from_a_bright_pixel():
    image = torch.zeros(3, 32, 32)
    image[:, 16, 16] = 1.0
    mild, medium, strong = (Corrupt("blur", severity)(image)[0, 16, 16] for severity in (1, 2, 3))
    assert mild > medium > strong, "Higher severity should blur more"


def test_stronger_rotation_turns_more_of_the_image_out_of_view():
    image = torch.ones(3, 32, 32)
    mild, medium, strong = ((Corrupt("rotation", severity)(image) == 0).sum() for severity in (1, 2, 3))
    assert mild < medium < strong, "Higher severity should leave more black corners"


def test_blur_leaves_a_flat_image_unchanged():
    image = torch.full((3, 32, 32), 0.6)
    assert torch.allclose(Corrupt("blur", 3)(image), image), "Blurring a single colour changes nothing"


def test_noise_is_the_same_for_the_same_seed():
    image = make_image(0.5)
    first = Corrupt("noise", 2, seed=7)(image)
    second = Corrupt("noise", 2, seed=7)(image)
    assert torch.equal(first, second), "The same seed should give identical noise"


def test_noise_differs_for_a_different_seed():
    image = make_image(0.5)
    assert not torch.equal(
        Corrupt("noise", 2, seed=7)(image), Corrupt("noise", 2, seed=8)(image)
    ), "A different seed should give different noise"


def test_stronger_noise_moves_pixels_further():
    image = torch.full((3, 64, 64), 0.5)
    mild = (Corrupt("noise", 1)(image) - image).abs().mean()
    strong = (Corrupt("noise", 3)(image) - image).abs().mean()
    assert strong > mild, "Higher severity should add more noise"


@pytest.mark.parametrize("value", [0.0, 1.0])  # noise pushes black pixels below 0 and white ones past 1
def test_noise_is_clamped_to_valid_pixels(value):
    image = torch.full((3, 32, 32), value)
    corrupted = Corrupt("noise", 3)(image)
    assert corrupted.max() <= 1 and corrupted.min() >= 0, "Noisy pixels should be clamped to [0, 1]"


def test_jpeg_keeps_shape_and_changes_a_detailed_image():
    image = torch.rand(3, 32, 32, generator=torch.Generator().manual_seed(0))  # random detail
    compressed = Corrupt("jpeg", 3)(image)
    assert compressed.shape == image.shape, "JPEG should keep the image shape"
    assert not torch.allclose(compressed, image, atol=0.01), "Quality 5 should visibly change a detailed image"


def test_lower_jpeg_quality_loses_more_detail():
    image = torch.rand(3, 32, 32, generator=torch.Generator().manual_seed(0))
    mild = (Corrupt("jpeg", 1)(image) - image).abs().mean()
    strong = (Corrupt("jpeg", 3)(image) - image).abs().mean()
    assert strong > mild, "Lower quality should change the image more"


@pytest.mark.parametrize("name", ["brightness", "rotation", "blur", "noise", "jpeg"])
def test_every_corruption_can_be_pickled(name):
    corrupt = Corrupt(name, 2)
    restored = pickle.loads(pickle.dumps(corrupt))
    image = make_image(0.5)
    assert torch.equal(restored(image), corrupt(image)), "A pickled corruption should behave the same"


def test_clean_transform_matches_the_evaluation_transform():
    image = Image.new("RGB", (64, 48), color=(120, 200, 80))
    _, eval_tf = make_transforms(32, augment=False, normalize="plant_village")
    clean_tf = make_corrupted_transform(32, "plant_village")
    assert torch.equal(clean_tf(image), eval_tf(image)), "Without a corruption it should match evaluate.py's transform"


def test_corrupted_transform_changes_the_result():
    image = Image.new("RGB", (64, 48), color=(120, 200, 80))
    clean = make_corrupted_transform(32, "plant_village")(image)
    dark = make_corrupted_transform(32, "plant_village", "brightness", 3)(image)
    assert not torch.equal(clean, dark), "A corruption should change the transformed image"


@pytest.mark.parametrize("size", [8, 10])
def test_strong_blur_works_on_small_images(size):
    image = torch.full((3, size, size), 0.6)
    assert Corrupt("blur", 3)(image).shape == (3, size, size), "Blur should not fail on small images"