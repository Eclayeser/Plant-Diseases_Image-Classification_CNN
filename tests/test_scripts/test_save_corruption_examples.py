"""Check which photo the corruption-examples script plots and where it saves the grid."""

from unittest.mock import MagicMock

from datasets import ClassLabel, Dataset, Features
from datasets import Image as ImageFeature
from PIL import Image

from leafapp.data import DEFAULT_FRACTION, DEFAULT_SEED
from scripts import save_corruption_examples

GREEN = (0, 128, 0)


def test_main_plots_the_first_test_photo_of_the_example_class(monkeypatch, tmp_path, capsys):
    class_names = ["Apple___Apple_scab", save_corruption_examples.EXAMPLE_CLASS]
    photos = [Image.new("RGB", (16, 16), color) for color in ("red", GREEN, "blue")]
    features = Features({"image": ImageFeature(), "label": ClassLabel(names=class_names)})
    test_split = Dataset.from_dict({"image": photos, "label": [0, 1, 1]}, features=features)
    plot = MagicMock()
    output_path = tmp_path / "corruption_examples.png"
    monkeypatch.setattr(save_corruption_examples, "load_subset", MagicMock(return_value="rows"))
    monkeypatch.setattr(save_corruption_examples, "split", MagicMock(return_value=(None, None, test_split)))
    monkeypatch.setattr(save_corruption_examples, "plot_and_save_corruption_examples", plot)
    monkeypatch.setattr(save_corruption_examples, "OUTPUT_PATH", output_path)

    save_corruption_examples.main()

    save_corruption_examples.load_subset.assert_called_once_with(fraction=DEFAULT_FRACTION, seed=DEFAULT_SEED)
    save_corruption_examples.split.assert_called_once_with("rows", seed=DEFAULT_SEED)
    image, path = plot.call_args.args
    assert image.getpixel((0, 0)) == GREEN, "The green photo is the first one of the example class"
    assert path == output_path
    assert f"Saved corruption examples to {output_path}" in capsys.readouterr().out
