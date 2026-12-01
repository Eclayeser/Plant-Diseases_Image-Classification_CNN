"""Check which photos the example-image script saves for the gallery and for each class."""

from unittest.mock import MagicMock

from datasets import ClassLabel, Dataset, Features
from datasets import Image as ImageFeature
from PIL import Image

from leafapp.data import DEFAULT_FRACTION, DEFAULT_SEED
from scripts import save_example_images

NO_LEAF_CLASS = "Background_without_leaves"
FIRST_PHOTO_GREEN = 0  # each class's first photo has no green; its later photos are fully green
RED_PER_LABEL = 20  # a photo's red value says which class it belongs to
JPEG_TOLERANCE = 10  # saving as JPEG can shift a colour value slightly


def make_photos(class_names, per_class):
    """Return a dataset with per_class photos of every class.

    A photo's red value is RED_PER_LABEL times its label, and only the first photo of a class has no green.
    """
    images, labels = [], []
    for label in range(len(class_names)):
        for position in range(per_class):
            green = FIRST_PHOTO_GREEN if position == 0 else 255
            images.append(Image.new("RGB", (16, 16), (RED_PER_LABEL * label, green, 0)))
            labels.append(label)
    features = Features({"image": ImageFeature(), "label": ClassLabel(names=class_names)})
    return Dataset.from_dict({"image": images, "label": labels}, features=features)


def read_photo(path):
    """Return (label, is_first_photo) for a saved photo, worked out from its colour."""
    red, green, _ = Image.open(path).getpixel((0, 0))
    label = round(red / RED_PER_LABEL)
    assert abs(red - RED_PER_LABEL * label) < JPEG_TOLERANCE
    return label, green < 128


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
    for label, file_name in enumerate(expected_names):
        assert read_photo(gallery / file_name) == (label, True), f"{file_name} should be its class's first photo"


def test_save_class_examples_saves_the_first_training_photos_of_each_leaf_class(monkeypatch, tmp_path):
    photos = make_photos(["Apple___Apple_scab", NO_LEAF_CLASS, "Tomato___healthy"], per_class=4)
    patch_data(monkeypatch, tmp_path, photos)

    save_example_images.save_class_examples()

    save_example_images.load_subset.assert_called_once_with(fraction=DEFAULT_FRACTION, seed=DEFAULT_SEED)
    save_example_images.split.assert_called_once_with("rows", seed=DEFAULT_SEED)
    examples = tmp_path / "app" / "class_examples"
    assert sorted(folder.name for folder in examples.iterdir()) == ["Apple___Apple_scab", "Tomato___healthy"], (
        "The class for photos without a leaf gets no examples"
    )
    for label, name in [(0, "Apple___Apple_scab"), (2, "Tomato___healthy")]:
        assert sorted(path.name for path in (examples / name).iterdir()) == ["1.jpg", "2.jpg", "3.jpg"]
        saved = [read_photo(examples / name / f"{number}.jpg") for number in (1, 2, 3)]
        assert saved == [(label, True), (label, False), (label, False)], (
            f"{name} should get the first three photos of its own class, in order"
        )


def test_save_class_examples_saves_the_number_asked_for(monkeypatch, tmp_path):
    patch_data(monkeypatch, tmp_path, make_photos(["Tomato___healthy"], per_class=4))

    save_example_images.save_class_examples(per_class=2)

    folder = tmp_path / "app" / "class_examples" / "Tomato___healthy"
    assert sorted(path.name for path in folder.iterdir()) == ["1.jpg", "2.jpg"]
