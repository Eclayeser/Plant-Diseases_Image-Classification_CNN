"""Test the Gradio interface, upload handling and displayed predictions."""

import runpy
import struct
import sys

import gradio as gr
from gradio.components.image import ImageData
import pytest
from PIL import Image

import leafapp.config
from app.app import GALLERY_DIR, build_batch_ui, build_ui, format_class_name, predict_batch, MAX_BATCH_FILES, display_name, ABOUT_MODELS, APP_TITLE
from app.app import LOW_CONFIDENCE_MESSAGE, LOW_CONFIDENCE_THRESHOLD
from app.app import COLORS, prediction_chart_html
from leafapp.predict import LeafClassifier

import json

class FakeClassifier:
    """Stands in for LeafClassifier and returns fixed predictions."""

    def __init__(self, predictions):
        self.predictions = predictions
        self.calls = []

    def top_k(self, image, k=5):
        self.calls.append((image, k))
        return self.predictions[:k]


PREDICTIONS = [
    ("Tomato___Leaf_Mold", 0.6),
    ("Tomato___healthy", 0.2),
    ("Apple___Apple_scab", 0.1),
    ("Corn_(maize)___Common_rust_", 0.06),
    ("Potato___Late_blight", 0.03),
    ("Grape___Black_rot", 0.01),
]


def test_format_class_name():
    """Dataset labels are shown as "Plant - Disease"."""
    assert format_class_name("Tomato___Leaf_Mold") == "Tomato - Leaf Mold"
    assert format_class_name("Apple___healthy") == "Apple - healthy"


def test_build_ui_returns_interface():
    """build_ui returns a Gradio Interface with an image input."""
    demo = build_ui(FakeClassifier(PREDICTIONS))

    assert isinstance(demo, gr.Interface)
    assert isinstance(demo.input_components[0], gr.Image)


def test_predict_returns_top_5_html():
    """Check that the top 5 predictions are shown in the HTML chart."""
    classifier = FakeClassifier(PREDICTIONS)
    demo = build_ui(classifier)
    image = Image.new("RGB", (300, 200), color="green")

    html, _, _ = demo.fn(image)

    assert classifier.calls == [(image, 5)]

    for name, probability in PREDICTIONS[:5]:
        assert format_class_name(name) in html
        assert f"{round(probability * 100, 1)}%" in html

    assert format_class_name(PREDICTIONS[5][0]) not in html


def test_prediction_chart_draws_every_prediction_it_is_given():
    """With more predictions than colours, each gets a bar, the heading counts them and the colours start again."""
    names = [f"Class {rank}" for rank in range(1, len(COLORS) + 2)]
    percents = list(range(60, 60 - len(names), -1))

    html = prediction_chart_html(names, percents)

    assert f"Top {len(names)} Predictions" in html
    for name, percent in zip(names, percents):
        assert name in html
        assert f"{percent}%" in html
    assert html.count(f"background:{COLORS[0]}") == 2


def test_predict_without_image():
    """With no image uploaded, predict returns no chart, hides the examples and doesn't call the model."""
    classifier = FakeClassifier(PREDICTIONS)
    demo = build_ui(classifier)

    html, examples, prediction_text = demo.fn(None)

    assert html is None
    assert examples["visible"] is False
    assert classifier.calls == []


def run_app_main(monkeypatch, args=()):
    """Run app/app.py the way `python -m app.app` does.

    app.app is imported above, so it's removed from sys.modules first, or
    runpy warns about running a module that is already imported.
    """
    monkeypatch.delitem(sys.modules, "app.app", raising=False)
    monkeypatch.setattr(sys, "argv", ["app.app", *args])
    runpy.run_module("app.app", run_name="__main__")


def setup_single_model_deployment(tmp_path, monkeypatch):
    """Configure an isolated single-model registry for startup tests."""
    deployment = tmp_path / "deployment"
    deployment.mkdir()
    (deployment / "model.lock.json").write_text(
        json.dumps({"models": [{"name": "Default", "model_id": "fake-model"}]
        })
    )
    monkeypatch.setattr(leafapp.config, "ROOT", tmp_path)
    monkeypatch.setattr(leafapp.config, "MODEL_DIR", deployment / "model")


def run_app_with_fake_model(tmp_path, monkeypatch):
    """Run the app with FakeClassifier and return what it was launched with instead of serving it.

    The launched app itself is stored under "demo".
    """
    setup_single_model_deployment(tmp_path, monkeypatch)
    launched = {}
    monkeypatch.setattr(LeafClassifier, "from_dir", classmethod(lambda cls, model_dir: FakeClassifier(PREDICTIONS)))
    monkeypatch.setattr(gr.Blocks, "launch", lambda self, **kwargs: launched.update(kwargs, demo=self))
    run_app_main(monkeypatch)
    return launched


def save_leaf_image(folder, name):
    """Save a small green image and return its path."""
    path = folder / name
    Image.new("RGB", (64, 64), "green").save(path)
    return path


def write_broken_image(folder, name):
    """Write a file with an image name that isn't an image and return its path."""
    path = folder / name
    path.write_bytes(b"not an image")
    return path


def test_main_fails_without_model(tmp_path, monkeypatch):
    """Without a fetched model, the app stops at startup instead of serving errors."""
    setup_single_model_deployment(tmp_path, monkeypatch)

    with pytest.raises(FileNotFoundError, match="fetch_models_from_clearml"):
        run_app_main(monkeypatch)


def test_main_launches_on_port_env(tmp_path, monkeypatch):
    """The app listens on $PORT (set by Render) and limits upload size."""
    monkeypatch.setenv("PORT", "10000")

    launched = run_app_with_fake_model(tmp_path, monkeypatch)

    assert launched["server_port"] == 10000
    assert launched["max_file_size"] == "10mb"


def test_main_default_port(tmp_path, monkeypatch):
    """Without $PORT, the app listens on 8080 as in the local deployment docs."""
    monkeypatch.delenv("PORT", raising=False)

    launched = run_app_with_fake_model(tmp_path, monkeypatch)

    assert launched["server_port"] == 8080

def setup_multi_model_deployment(tmp_path, monkeypatch):
    import app.app as app_module

    deployment = tmp_path / "deployment"
    model_root = deployment / "model"

    models = [
        {"name": f"Model {i + 1}", "model_id": f"model-{i}"}
        for i in range(3)
    ]

    for i in range(3):
        folder = model_root / f"model-{i}"
        folder.mkdir(parents=True)

        for name in ("model.onnx", "labels.json", "model_config.json"):
            (folder / name).touch()

    (deployment / "model.lock.json").write_text(
        json.dumps({"models": models})
    )

    monkeypatch.setattr(leafapp.config, "MODEL_DIR", model_root)
    monkeypatch.setattr(app_module, "MODEL_DIR", model_root)

    return model_root


def test_multi_model_interfaces(tmp_path, monkeypatch):
    from app.app import build_deployed_interfaces

    model_root = setup_multi_model_deployment(tmp_path, monkeypatch)
    loaded = []
    classifiers = {}

    def fake_from_dir(cls, path):
        loaded.append(path)
        classifiers[path.name] = FakeClassifier([(f"Tomato___{path.name}", 1.0)])
        return classifiers[path.name]

    monkeypatch.setattr(
        LeafClassifier, "from_dir", classmethod(fake_from_dir)
    )

    single, batch = build_deployed_interfaces()

    for demo in (single, batch):
        selector = demo.input_components[1]

        assert isinstance(selector, gr.Dropdown)
        assert [choice[1] for choice in selector.choices] == [
            "Model 1", "Model 2", "Model 3"
        ]
        assert selector.value == "Model 1"
        assert selector.postprocess(None) == "Model 1"
        assert selector.postprocess("Model 3") == "Model 3"
        assert selector.get_block_name() == "dropdown", "The browser should draw it as a normal dropdown"

    html, examples, prediction_text = single.fn(None, "Model 1")
    assert html is None
    assert examples["visible"] is False
    assert examples["samples"] == []
    assert prediction_text is None
    assert batch.fn([], "Model 1") == ([], None)
    assert loaded == []

    image = Image.new("RGB", (32, 32), "green")

    chart, _, report = single.fn(image, "Model 2")
    assert "Tomato - model-1" in chart
    assert "Tomato - model-1" in report
    assert report.startswith("Model: Model 2 | ")
    assert "Tomato - model-0" in single.fn(image, "Model 1")[0]

    path = save_leaf_image(tmp_path, "leaf.jpg")

    rows, model = batch.fn([str(path)], "Model 3")
    assert rows == [
        ["leaf.jpg", "Tomato - model-2", "100.0%"]
    ]
    assert model == "Model 3"
    batch_image, k = classifiers["model-2"].calls[0]
    assert batch_image.size == (64, 64), "The chosen model should get the uploaded photo"
    assert k == 1, "The batch table shows only the top prediction"

    assert loaded == [
        model_root / "model-1",
        model_root / "model-0",
        model_root / "model-2",
    ]


def test_missing_registered_model(tmp_path, monkeypatch):
    from app.app import build_deployed_interfaces

    model_root = setup_multi_model_deployment(tmp_path, monkeypatch)
    (model_root / "model-2" / "model.onnx").unlink()

    with pytest.raises(FileNotFoundError, match="fetch_models_from_clearml"):
        build_deployed_interfaces()

def test_example_images_can_be_opened():
    """The gallery folder has leaf images that can be opened."""
    images = list(GALLERY_DIR.glob("*.jpg"))

    assert len(images) > 0, "There should be gallery images in app/gallery"

    for path in images:
        image = Image.open(path)
        assert image.width > 0, f"{path.name} should be a valid image"
        image.close()


def test_build_ui_shows_example_images():
    """build_ui adds every gallery image to the interface."""
    demo = build_ui(FakeClassifier(PREDICTIONS))

    images = sorted(GALLERY_DIR.glob("*.jpg"))
    expected = []

    for path in images:
        expected.append([str(path)])

    assert demo.examples == expected, "All example images should be shown in the app"


def test_predict_works_on_example_images():
    """Each gallery image can be sent to predict and gives a chart."""
    classifier = FakeClassifier(PREDICTIONS)
    demo = build_ui(classifier)

    images = list(GALLERY_DIR.glob("*.jpg"))

    for path in images:
        image = Image.open(path)
        result, _, _ = demo.fn(image)
        image.close()

        assert "Top 5 Predictions" in result, f"{path.name} should give a prediction chart"

    assert len(classifier.calls) == len(images), "The model should be called once per example"


def test_build_ui_deletes_old_uploads():
    """Uploaded photos are deleted from the server after about 10 minutes."""
    demo = build_ui(FakeClassifier(PREDICTIONS))

    assert demo.delete_cache == (600, 600)


def test_usage_analytics_are_switched_off(tmp_path, monkeypatch):
    """Neither tab nor the whole app sends usage statistics to Gradio, wherever the app runs."""
    assert build_ui(FakeClassifier(PREDICTIONS)).analytics_enabled is False
    assert build_batch_ui(FakeClassifier(PREDICTIONS)).analytics_enabled is False
    assert run_app_with_fake_model(tmp_path, monkeypatch)["demo"].analytics_enabled is False


def test_description_says_not_a_diagnosis():
    """Both tabs tell users that the prediction is not a diagnosis."""
    single = build_ui(FakeClassifier(PREDICTIONS))
    batch = build_batch_ui(FakeClassifier(PREDICTIONS))

    assert "not a diagnosis" in single.description
    assert "not a diagnosis" in batch.description


def test_predict_warns_when_no_leaf_found():
    """A photo whose top class is the background class gets a "No leaf found" message."""
    predictions = [("Background_without_leaves", 0.9)] + PREDICTIONS[:4]
    demo = build_ui(FakeClassifier(predictions))
    image = Image.new("RGB", (300, 200), color="green")

    html, _, _ = demo.fn(image)

    assert "No leaf found" in html


def test_predict_has_no_warning_for_a_leaf():
    """A normal leaf prediction shows the chart without the warning."""
    demo = build_ui(FakeClassifier(PREDICTIONS))
    image = Image.new("RGB", (300, 200), color="green")

    html, _, _ = demo.fn(image)

    assert "No leaf found" not in html


def low_confidence_predictions(top_class="Tomato___Leaf_Mold", probability=LOW_CONFIDENCE_THRESHOLD - 0.1):
    """Predictions whose top class has the given probability."""
    return [(top_class, probability)] + PREDICTIONS[1:5]


def test_predict_warns_when_confidence_is_low():
    """A leaf prediction below the threshold gets a "Not sure" message above the chart."""
    demo = build_ui(FakeClassifier(low_confidence_predictions()))

    html, _, _ = demo.fn(Image.new("RGB", (300, 200), color="green"))

    assert html.startswith(LOW_CONFIDENCE_MESSAGE)
    assert "Top 5 Predictions" in html


@pytest.mark.parametrize("probability", [LOW_CONFIDENCE_THRESHOLD, 0.9])
def test_predict_has_no_low_confidence_warning_at_or_above_threshold(probability):
    """A prediction at or above the threshold shows the chart without the message."""
    demo = build_ui(FakeClassifier(low_confidence_predictions(probability=probability)))

    html, _, _ = demo.fn(Image.new("RGB", (300, 200), color="green"))

    assert LOW_CONFIDENCE_MESSAGE not in html


def test_predict_no_leaf_message_takes_priority_over_low_confidence():
    """A low-confidence background prediction shows only the "No leaf found" message."""
    demo = build_ui(FakeClassifier(low_confidence_predictions(top_class="Background_without_leaves")))

    html, _, _ = demo.fn(Image.new("RGB", (300, 200), color="green"))

    assert "No leaf found" in html
    assert LOW_CONFIDENCE_MESSAGE not in html


def test_predict_shows_examples_of_top_class(tmp_path, monkeypatch):
    """A leaf prediction shows the example images of the top class with its name."""
    class_folder = tmp_path / "Tomato___Leaf_Mold"
    class_folder.mkdir()
    paths = [save_leaf_image(class_folder, f"{n}.jpg") for n in (1, 2, 3)]
    monkeypatch.setattr("app.app.EXAMPLES_FOR_PREDICTED_DIR", tmp_path)
    demo = build_ui(FakeClassifier(PREDICTIONS))

    _, examples, _ = demo.fn(Image.new("RGB", (300, 200), color="green"))

    assert examples["visible"] is True
    assert examples["samples"] == [[str(path)] for path in paths]
    assert examples["label"] == "Examples of Tomato - Leaf Mold"


def test_predict_hides_examples_when_no_leaf_found():
    """When no leaf is found, the examples are emptied and hidden."""
    predictions = [("Background_without_leaves", 0.9)] + PREDICTIONS[:4]
    demo = build_ui(FakeClassifier(predictions))
    image = Image.new("RGB", (300, 200), color="green")

    _, examples, _ = demo.fn(image)

    assert examples["visible"] is False
    assert examples["samples"] == []


def test_examples_output_is_a_dataset():
    """The second output is the Dataset that shows the example thumbnails."""
    demo = build_ui(FakeClassifier(PREDICTIONS))

    assert isinstance(demo.output_components[1], gr.Dataset)


def test_unreadable_file_shows_a_clear_error(tmp_path):
    """A file that isn't a readable image gives a clear message instead of a generic error."""
    broken = write_broken_image(tmp_path, "broken.jpg")
    demo = build_ui(FakeClassifier(PREDICTIONS))

    with pytest.raises(gr.Error, match="Couldn't read this file"):
        demo.input_components[0].preprocess(ImageData(path=str(broken)))


def test_single_prediction_handles_value_error(monkeypatch):
    """Show a clear error when image preprocessing raises ValueError."""
    demo = build_ui(FakeClassifier(PREDICTIONS))

    def fake_preprocess(self, payload):
        raise ValueError("Broken image")

    monkeypatch.setattr(gr.Image, "preprocess", fake_preprocess)

    with pytest.raises(gr.Error, match="Couldn't read this file"):
        demo.input_components[0].preprocess(ImageData(path="bad.png"))


def test_about_panel_explains_the_models():
    """The About panel warns that predictions can be wrong and says what the tool is for and where it fails."""
    demo = build_ui(FakeClassifier(PREDICTIONS))

    assert "can be wrong" in demo.article
    assert "Intended use" in demo.article
    assert "14 crops" in demo.article
    assert "Known limitations" in demo.article
    assert "documents/model_card.md" in demo.article, "The panel should link to the model card"


def test_image_input_uses_the_normal_image_box():
    """The custom input is drawn with Gradio's normal image component in the browser."""
    demo = build_ui(FakeClassifier(PREDICTIONS))

    assert demo.input_components[0].get_block_name() == "image"


def test_main_adds_the_app_styles(tmp_path, monkeypatch):
    """The app is launched with the styles for the AI note and the Read more button."""
    launched = run_app_with_fake_model(tmp_path, monkeypatch)

    assert ".about-models summary" in launched["css"]


def test_predict_batch_returns_one_row_per_image(tmp_path):
    """Each uploaded image gets its file name, top prediction and confidence."""
    paths = [str(save_leaf_image(tmp_path, name)) for name in ["leaf1.jpg", "leaf2.jpg"]]

    rows = predict_batch(FakeClassifier(PREDICTIONS), paths)

    assert rows == [
        ["leaf1.jpg", "Tomato - Leaf Mold", "60.0%"],
        ["leaf2.jpg", "Tomato - Leaf Mold", "60.0%"],
    ]


def test_predict_batch_marks_low_confidence_rows(tmp_path):
    """A prediction below the threshold is shown as "Not sure" with the class in brackets."""
    path = str(save_leaf_image(tmp_path, "leaf.jpg"))

    rows = predict_batch(FakeClassifier(low_confidence_predictions()), [path])

    assert rows == [["leaf.jpg", "Not sure (Tomato - Leaf Mold)", "40.0%"]]


def test_predict_batch_does_not_mark_rows_at_the_threshold(tmp_path):
    """A prediction exactly at the threshold keeps its normal label."""
    path = str(save_leaf_image(tmp_path, "leaf.jpg"))

    rows = predict_batch(FakeClassifier(low_confidence_predictions(probability=LOW_CONFIDENCE_THRESHOLD)), [path])

    assert rows == [["leaf.jpg", "Tomato - Leaf Mold", "50.0%"]]


def test_predict_batch_keeps_no_leaf_label_when_confidence_is_low(tmp_path):
    """A low-confidence background prediction is still shown as "No leaf found"."""
    path = str(save_leaf_image(tmp_path, "leaf.jpg"))

    rows = predict_batch(FakeClassifier(low_confidence_predictions(top_class="Background_without_leaves")), [path])

    assert rows == [["leaf.jpg", "No leaf found", "40.0%"]]


def test_predict_batch_skips_unreadable_files(tmp_path):
    """A broken file gets an error row instead of stopping the whole batch."""
    broken = write_broken_image(tmp_path, "broken.jpg")
    good = save_leaf_image(tmp_path, "good.jpg")

    rows = predict_batch(
        FakeClassifier(PREDICTIONS),
        [str(broken), str(good)]
    )

    assert rows == [
        ["broken.jpg", "Couldn't read this file", ""],
        ["good.jpg", "Tomato - Leaf Mold", "60.0%"],
    ]


EXIF_ORIENTATION_TAG = 0x0112
EXIF_ROTATE_90 = 6  # the stored pixels must be turned 90 degrees to show the photo upright


def exif_with_rotation_and_damaged_width():
    """EXIF data with a rotation tag, and the image width stored as text, which Pillow can't write back."""
    width_as_text = struct.pack("<HHL4s", 0x0100, 2, 4, b"abc\x00")  # tag, type 2 (text), length, value
    rotation = struct.pack("<HHLHH", EXIF_ORIENTATION_TAG, 3, 1, EXIF_ROTATE_90, 0)  # type 3 (whole number)
    entries = struct.pack("<H", 2) + width_as_text + rotation + struct.pack("<L", 0)
    return b"Exif\x00\x00" + b"II*\x00" + struct.pack("<L", 8) + entries


@pytest.mark.filterwarnings("ignore:Failed to transpose image")  # Gradio's own warning about this photo
def test_both_tabs_use_a_photo_with_damaged_exif_data_unturned(tmp_path, caplog):
    """Pillow can't turn a photo whose EXIF data is damaged, so both tabs predict on it as it is.

    The batch must not stop: the photo after it still gets its row.
    """
    damaged = tmp_path / "damaged.jpg"
    Image.new("RGB", (300, 200), "green").save(damaged, exif=exif_with_rotation_and_damaged_width())
    good = save_leaf_image(tmp_path, "good.jpg")
    classifier = FakeClassifier(PREDICTIONS)

    single_image = build_ui(classifier).input_components[0].preprocess(ImageData(path=str(damaged)))
    rows = predict_batch(classifier, [str(damaged), str(good)])
    batch_image, _ = classifier.calls[0]

    assert single_image.size == (300, 200)
    assert batch_image.size == (300, 200)
    assert rows == [
        ["damaged.jpg", "Tomato - Leaf Mold", "60.0%"],
        ["good.jpg", "Tomato - Leaf Mold", "60.0%"],
    ]
    assert "Could not apply a photo's EXIF rotation tag" in caplog.text


def test_both_tabs_turn_a_rotated_phone_photo_upright(tmp_path):
    """A photo with an EXIF rotation tag reaches the model upright on both tabs."""
    path = tmp_path / "phone.jpg"
    exif = Image.Exif()
    exif[EXIF_ORIENTATION_TAG] = EXIF_ROTATE_90
    Image.new("RGB", (300, 200), "green").save(path, exif=exif)
    classifier = FakeClassifier(PREDICTIONS)

    single_image = build_ui(classifier).input_components[0].preprocess(ImageData(path=str(path)))
    predict_batch(classifier, [str(path)])
    batch_image, _ = classifier.calls[0]

    assert single_image.size == (200, 300)
    assert batch_image.size == (200, 300)


def test_predict_batch_gives_the_model_an_rgb_image_for_a_transparent_png(tmp_path):
    """A PNG with transparency is converted, because the model expects three colour channels."""
    path = tmp_path / "leaf.png"
    Image.new("RGBA", (64, 64), (0, 128, 0, 128)).save(path)
    classifier = FakeClassifier(PREDICTIONS)

    predict_batch(classifier, [str(path)])

    image, k = classifier.calls[0]
    assert image.mode == "RGB"
    assert k == 1, "The batch table shows only the top prediction"


def test_predict_batch_without_files():
    """No uploaded files gives an empty table."""
    assert predict_batch(FakeClassifier(PREDICTIONS), None) == []


def test_build_batch_ui_returns_interface(tmp_path):
    """The batch tab takes several files and shows the predictions in a table."""
    demo = build_batch_ui(FakeClassifier(PREDICTIONS))
    path = save_leaf_image(tmp_path, "leaf.jpg")

    assert isinstance(demo, gr.Interface)
    assert isinstance(demo.input_components[0], gr.File)
    assert isinstance(demo.output_components[0], gr.Dataframe)
    assert demo.title == APP_TITLE
    assert demo.article == ABOUT_MODELS

    rows, model = demo.fn([str(path)])
    assert model == "Single model"

    assert rows == [["leaf.jpg", "Tomato - Leaf Mold", "60.0%"]]


def test_main_shows_single_and_batch_tabs(tmp_path, monkeypatch):
    """The app has one tab for a single image and one for many images."""
    demo = run_app_with_fake_model(tmp_path, monkeypatch)["demo"]
    assert isinstance(demo, gr.TabbedInterface)

    tabs = demo.children[0].children

    assert len(tabs) == 2
    assert tabs[0].label == "Single image"
    assert tabs[1].label == "Batch prediction"
    assert demo.delete_cache == (600, 600)
    assert demo.title == APP_TITLE


def test_predict_batch_skips_files_pillow_cannot_parse(tmp_path, monkeypatch):
    """Some broken PNGs make Pillow raise ValueError instead of OSError."""
    good = save_leaf_image(tmp_path, "good.jpg")
    bad = tmp_path / "bad.png"

    real_open = Image.open

    def fake_open(path):
        if path == str(bad):
            raise ValueError("Broken image")
        return real_open(path)

    monkeypatch.setattr(Image, "open", fake_open)

    rows = predict_batch(FakeClassifier(PREDICTIONS), [str(bad), str(good)])

    assert rows == [
        ["bad.png", "Couldn't read this file", ""],
        ["good.jpg", "Tomato - Leaf Mold", "60.0%"],
    ]


def test_predict_batch_accepts_exactly_the_maximum_number_of_files(tmp_path):
    """The limit itself is allowed: every photo gets its row."""
    path = str(save_leaf_image(tmp_path, "leaf.jpg"))

    rows = predict_batch(FakeClassifier(PREDICTIONS), [path] * MAX_BATCH_FILES)

    assert len(rows) == MAX_BATCH_FILES


def test_predict_batch_rejects_too_many_files():
    """Too many files at once gives a clear error instead of overloading the server."""
    files = ["leaf.jpg"] * (MAX_BATCH_FILES + 1)

    with pytest.raises(gr.Error, match="at most"):
        predict_batch(FakeClassifier(PREDICTIONS), files)


def test_both_tabs_reject_too_large_images(tmp_path):
    """Both tabs show the 13 megapixel limit, and the batch carries on with the next file."""
    large = tmp_path / "large.png"
    Image.new("1", (3700, 3600)).save(large)  # 13.32M pixels, just over the 13M limit; 1-bit to keep it quick
    
    good = tmp_path / "good.jpg"
    Image.new("RGB", (64, 64), "green").save(good)

    demo = build_ui(FakeClassifier(PREDICTIONS))

    with pytest.raises(gr.Error, match="max 13 megapixels"):
        demo.input_components[0].preprocess(ImageData(path=str(large)))

    rows = predict_batch(FakeClassifier(PREDICTIONS), [str(large), str(good)])

    assert rows == [
        ["large.png", "Image too large (max 13 megapixels)", ""],
        ["good.jpg", "Tomato - Leaf Mold", "60.0%"],
    ]


def test_display_name():
    """Classes get readable names and the background class says "No leaf found"."""
    assert display_name("Tomato___Leaf_Mold") == "Tomato - Leaf Mold"
    assert display_name("Background_without_leaves") == "No leaf found"

def test_gallery_does_not_override_selected_model():
    demo = build_ui(
        FakeClassifier(PREDICTIONS),
        model_names=["Wider+Deeper", "ResNet18"],
        default_model="Wider+Deeper",
    )

    handler = demo.examples_handler
    assert handler.inputs_with_examples == [demo.input_components[0]]
    assert all(len(example) == 1 for example in handler.examples)

def test_model_registry_reordering_preserves_model_identity(tmp_path, monkeypatch):
    from app.app import build_deployed_interfaces
    model_root = setup_multi_model_deployment(tmp_path, monkeypatch)

    lock_file = tmp_path / "deployment" / "model.lock.json"
    registry = json.loads(lock_file.read_text())
    registry["models"].reverse()
    lock_file.write_text(json.dumps(registry))

    loaded = []
    def fake_from_dir(cls, path):
        loaded.append(path)
        return FakeClassifier(PREDICTIONS)

    monkeypatch.setattr(LeafClassifier, "from_dir", classmethod(fake_from_dir))

    single, _ = build_deployed_interfaces()
    assert single.input_components[1].value == "Model 3"
    image = Image.new("RGB", (32, 32), "green")
    single.fn(image, "Model 1")
    single.fn(image, "Model 3")

    assert loaded == [model_root / "model-0", model_root / "model-2"]

def test_model_selector_uses_first_model_by_default():
    from app.app import build_model_selector

    selector = build_model_selector(["Wider+Deeper", "ResNet18"])
    assert selector.value == "Wider+Deeper"
    assert selector.postprocess(None) == "Wider+Deeper"

@pytest.mark.parametrize("models, default, error", [
    ([], None, "At least one model"),
    (["ResNet18"], "Unknown", "Default model must be selectable")
    ])

def test_model_selector_rejects_invalid_configuration(models, default, error):
    from app.app import build_model_selector
    with pytest.raises(ValueError, match=error):
        build_model_selector(models, default)

def test_main_previews_local_model(tmp_path, monkeypatch):
    preview_dir = tmp_path / "local-preview"
    preview_dir.mkdir()
    loaded = []
    launched = {}

    def fake_from_dir(cls, path):
        loaded.append(path)
        return FakeClassifier(PREDICTIONS)

    monkeypatch.setattr(leafapp.config, "ROOT", tmp_path)
    monkeypatch.setattr(LeafClassifier, "from_dir", classmethod(fake_from_dir))
    monkeypatch.setattr(gr.Blocks, "launch", lambda self, **kwargs: launched.update(kwargs, demo=self))

    run_app_main(monkeypatch, ["--model-dir", str(preview_dir)])

    assert loaded == [preview_dir]
    assert isinstance(launched["demo"], gr.TabbedInterface)

def test_flag_prediction(tmp_path):
    """A report contains only prediction text, flag and timestamp."""
    import csv
    from datetime import datetime
    from app.components import PredictionFlagger

    flagger = PredictionFlagger(tmp_path)
    prediction = "Model: ResNet18 | Tomato - healthy: 95%"

    flagger.flag(prediction, flag_option="Incorrect prediction")

    files = list(tmp_path.glob("*.csv"))
    assert len(files) == 1

    with files[0].open() as file:
        rows = list(csv.reader(file))

    assert rows[0] == ["Prediction", "flag", "timestamp"]
    assert len(rows) == 2
    assert len(rows[1]) == 3
    assert rows[1][0] == prediction
    assert rows[1][1] == "Incorrect prediction"
    assert datetime.fromisoformat(rows[1][2])


@pytest.mark.parametrize("prediction", [
    None,
    "",
    "   ",
    ["not text"],
    Image.new("RGB", (10, 10)),
])
def test_flag_without_prediction(tmp_path, prediction):
    """Missing or non-text predictions cannot be saved."""
    from app.components import PredictionFlagger

    flagger = PredictionFlagger(tmp_path)

    with pytest.raises(gr.Error, match="Make a prediction"):
        flagger.flag(prediction)

    assert not list(tmp_path.glob("*.csv"))


def test_flag_batch_prediction(tmp_path):
    from app.app import flag_batch_row
    from app.components import PredictionFlagger

    flagger = PredictionFlagger(tmp_path)
    rows = [
        ["leaf1.jpg", "Tomato - healthy", "95%"],
        ["leaf2.jpg", "Apple - Apple scab", "82%"],
    ]

    flag_batch_row(rows, 2, flagger, "ResNet18")
    report = next(tmp_path.glob("*.csv")).read_text()
    assert "Model: ResNet18 | Apple - Apple scab: 82%" in report
    assert "Incorrect prediction" in report, "The report should say why the prediction was flagged"
    assert "Tomato - healthy" not in report
    assert "leaf2.jpg" not in report

@pytest.mark.parametrize("rows, row_number", [
    ([], 1),
    ([["leaf.jpg", "Tomato - healthy", "95%"]], 2),
    ([["leaf.jpg", "Tomato - healthy", "95%"]], None),
    ([["broken.jpg", "Couldn't read this file", ""]], 1),
])

def test_reject_invalid_batch_flag(rows, row_number):
    from app.app import flag_batch_row
    from unittest.mock import Mock
    flagger = Mock()
    with pytest.raises(gr.Error):
        flag_batch_row(rows, row_number, flagger, "ResNet18")
    flagger.flag.assert_not_called()

def test_flag_single_prediction():
    from app.app import flag_single_prediction
    from unittest.mock import Mock

    flagger = Mock()
    prediction = "Tomato - healthy: 95.0%"

    flag_single_prediction(prediction, flagger)

    flagger.flag.assert_called_once_with(
        prediction,
        flag_option="Incorrect prediction",
    )

@pytest.mark.parametrize("prediction, visible", [(None, False), ("", False), ("Tomato - healthy: 95.0%", True)])

def test_single_flag_visibility(prediction, visible):
    from app.app import single_flag_visibility
    assert single_flag_visibility(prediction)["visible"] == visible

@pytest.mark.parametrize("rows, visible", [(None, False), ([], False),
    ([["broken.jpg", "Couldn't read this file", ""]], False),
    ([["leaf.jpg", "Tomato - healthy", "95.0%"]], True),
])

def test_batch_flag_visibility(rows, visible):
    from app.app import batch_flag_visibility
    assert batch_flag_visibility(rows)["visible"] == visible

def test_single_prediction_returns_readable_feedback():
    demo = build_ui(FakeClassifier(PREDICTIONS))
    image = Image.new("RGB", (32, 32), "green")

    _, _, prediction_text = demo.fn(image)

    expected = "Model: Single model | " + "; ".join(
        f"{display_name(name)}: {probability * 100:.1f}%"
        for name, probability in PREDICTIONS[:5])

    assert prediction_text == expected

def test_reset_single_flagging():
    from app.app import reset_single_flagging

    examples, prediction, button = reset_single_flagging()

    assert examples["samples"] == []
    assert examples["visible"] is False
    assert prediction is None
    assert button["visible"] is False

def test_single_flag_records_readable_predictions(tmp_path):
    import csv
    from app.app import flag_single_prediction
    from app.components import PredictionFlagger

    demo = build_ui(FakeClassifier(PREDICTIONS))
    image = Image.new("RGB", (32, 32), "green")
    html, _, prediction_text = demo.fn(image)

    flagger = PredictionFlagger(tmp_path)
    flag_single_prediction(prediction_text, flagger)

    with next(tmp_path.glob("*.csv")).open() as file:
        rows = list(csv.reader(file))

    assert prediction_text in rows[1]
    assert html not in rows[1]
    assert "Tomato - Leaf Mold: 60.0%" in rows[1][0]
    assert len(rows[1][0].split("; ")) == 5

def test_flag_uses_browser_prediction_output():
    """Flagging reads the prediction delivered alongside the chart."""
    demo = build_ui(FakeClassifier(PREDICTIONS))
    prediction_output = demo.output_components[2]

    assert isinstance(prediction_output, gr.Textbox)
    assert prediction_output.visible is False
    assert len(demo.input_components) == 1

    flag_button = next(
        block for block in demo.blocks.values()
        if isinstance(block, gr.Button)
        and block.value == "Flag incorrect prediction"
    )

    flag_event = next(
        dependency for dependency in demo.config["dependencies"]
        if any(
            target[0] == flag_button._id and target[1] == "click"
            for target in dependency["targets"]
        )
    )

    assert flag_event["inputs"] == [prediction_output._id]


def test_batch_flag_requires_model():
    from app.app import flag_batch_row
    from unittest.mock import Mock

    flagger = Mock()
    rows = [["leaf.jpg", "Tomato - healthy", "95%"]]

    with pytest.raises(gr.Error, match="Make a prediction"):
        flag_batch_row(rows, 1, flagger, None)

    flagger.flag.assert_not_called()


def test_batch_flag_uses_prediction_model():
    """Flagging reads the model returned with the batch results."""
    demo = build_batch_ui(FakeClassifier(PREDICTIONS))
    model_output = demo.output_components[1]

    assert isinstance(model_output, gr.Textbox)
    assert model_output.visible is False

    flag_button = next(
        block for block in demo.blocks.values()
        if isinstance(block, gr.Button)
        and block.value == "Flag incorrect prediction"
    )

    row_number = next(
        block for block in demo.blocks.values()
        if isinstance(block, gr.Number)
        and block.label == "Row to flag"
    )

    event = next(
        dependency for dependency in demo.config["dependencies"]
        if any(
            target[0] == flag_button._id and target[1] == "click"
            for target in dependency["targets"]
        )
    )

    assert event["inputs"] == [
        demo.output_components[0]._id,
        row_number._id,
        model_output._id,
    ]


def test_successful_flag_disables_button():
    from app.app import flag_single_prediction, flag_batch_row
    from unittest.mock import Mock

    flagger = Mock()

    single = flag_single_prediction("Tomato - healthy: 95%", flagger)
    batch = flag_batch_row(
        [["leaf.jpg", "Tomato - healthy", "95%"]],
        1,
        flagger,
        "ResNet18",
    )

    for update in (single, batch):
        assert update["interactive"] is False
        assert update["value"] == "Flagged"


def test_flag_buttons_reenable():
    from app.app import single_flag_visibility, reset_batch_flag_button

    for update in (
        single_flag_visibility("New prediction"),
        reset_batch_flag_button(),
    ):
        assert update["interactive"] is True
        assert update["value"] == "Flag incorrect prediction"
