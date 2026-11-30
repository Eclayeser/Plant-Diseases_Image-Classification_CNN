"""Check which photos the example-image script saves for the gallery and for each class."""

from unittest.mock import MagicMock

from datasets import ClassLabel, Dataset, Features
from datasets import Image as ImageFeature
from PIL import Image

from leafapp.data import DEFAULT_FRACTION, DEFAULT_SEED
from scripts import save_example_images

NO_LEAF_CLASS = "Background_without_leaves"
FIRST_PHOTO_GREEN = 0  # each class's first photo has no green; its later photos are fully green


def make_photos(class_names, per_class):
    """Return a dataset with per_class photos of every class; only the first photo of a class has no green."""
    images, labels = [], []
    for label in range(len(class_names)):
        for position in range(per_class):
            green = FIRST_PHOTO_GREEN if position == 0 else 255
            images.append(Image.new("RGB", (16, 16), (20 * label, green, 0)))
            labels.append(label)
    features = Features({"image": ImageFeature(), "label": ClassLabel(names=class_names)})
    return Dataset.from_dict({"image": images, "label": labels}, features=features)


def patch_data(monkeypatch, tmp_path, photos):
    """Make the script read photos for every split and write under tmp_path."""
    monkeypatch.setattr(save_example_images, "ROOT", tmp_path)
    monkeypatch.setattr(save_example_images, "load_subset", MagicMock(return_value="rows"))
    monkeypatch.setattr(save_example_images, "split", MagicMock(return_value=(photos, photos, photos)))


def test_main_saves_the_first_test_photo_of_each_gallery_class(monkeypatch, tmp_path):
    photos = make_photos([*save_example_images.classes, NO_LEAF_CLASS], per_class=2)
    patch_data(monkeypatch, tmp_path, photos)

    save_example_images.main()

    save_example_images.load_subset.assert_called_once_with(fraction=DEFAULT_FRACTION, seed=DEFAULT_SEED)
    save_example_images.split.assert_called_once_with("rows", seed=DEFAULT_SEED)
    gallery = tmp_path / "app" / "gallery"
    expected_names = [name.replace("___", "_").lower() + ".jpg" for name in save_example_images.classes]
    assert sorted(path.name for path in gallery.iterdir()) == sorted(expected_names)
    for path in gallery.iterdir():
        green = Image.open(path).getpixel((0, 0))[1]
        assert green < 128, f"{path.name} should be the first photo of its class"


def test_save_class_examples_saves_the_first_training_photos_of_each_leaf_class(monkeypatch, tmp_path):
    photos = make_photos(["Apple___Apple_scab", NO_LEAF_CLASS, "Tomato___healthy"], per_class=4)
    patch_data(monkeypatch, tmp_path, photos)

    save_example_images.save_class_examples()

    examples = tmp_path / "app" / "class_examples"
    assert sorted(folder.name for folder in examples.iterdir()) == ["Apple___Apple_scab", "Tomato___healthy"], (
        "The class for photos without a leaf gets no examples"
    )
    for folder in examples.iterdir():
        assert sorted(path.name for path in folder.iterdir()) == ["1.jpg", "2.jpg", "3.jpg"]


def test_save_class_examples_saves_the_number_asked_for(monkeypatch, tmp_path):
    patch_data(monkeypatch, tmp_path, make_photos(["Tomato___healthy"], per_class=4))

    save_example_images.save_class_examples(per_class=2)

    folder = tmp_path / "app" / "class_examples" / "Tomato___healthy"
    assert sorted(path.name for path in folder.iterdir()) == ["1.jpg", "2.jpg"]
