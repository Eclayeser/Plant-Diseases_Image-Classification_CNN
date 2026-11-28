import runpy
import sys

import gradio as gr
from gradio.components.image import ImageData
import pytest
from PIL import Image

import leafapp.config
from app.app import GALLERY_DIR, build_batch_ui, build_ui, format_class_name, predict_batch, MAX_BATCH_FILES, display_name, ABOUT_MODELS, APP_TITLE
from leafapp.predict import LeafClassifier

import json
from pathlib import Path

class FakeModelManager:
    """Simulates multiple models without loading ONNX files."""

    def __init__(self):
        self.calls = []

    def top_k(self, model_name, image, k=5):
        self.calls.append((model_name, image, k))
        return [
            (f"{model_name}___healthy", 0.8),
            ("Tomato___Leaf_Mold", 0.2),
        ]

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

    html = demo.fn(image)

    assert classifier.calls == [(image, 5)]

    for name, probability in PREDICTIONS[:5]:
        assert format_class_name(name) in html
        assert f"{round(probability * 100, 1)}%" in html

    assert format_class_name(PREDICTIONS[5][0]) not in html


def test_predict_without_image():
    """With no image uploaded, predict returns None for both outputs and doesn't call the model."""
    classifier = FakeClassifier(PREDICTIONS)
    demo = build_ui(classifier)

    assert demo.fn(None) is None
    assert classifier.calls == []


def run_app_main(monkeypatch):
    """Run app/app.py the way `python -m app.app` does.

    app.app is imported above, so it's removed from sys.modules first, or
    runpy warns about running a module that is already imported.
    """
    monkeypatch.delitem(sys.modules, "app.app", raising=False)
    runpy.run_module("app.app", run_name="__main__")


def setup_single_model_deployment(tmp_path, monkeypatch):
    """Configure an isolated single-model registry for startup tests."""
    deployment = tmp_path / "deployment"
    deployment.mkdir()
    (deployment / "model.lock.json").write_text(
        json.dumps({"model_id": "fake-model"})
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

    with pytest.raises(FileNotFoundError, match="fetch_model_from_clearml"):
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

def test_model_selector_has_three_options():
    manager = FakeModelManager()

    demo = build_ui(
        manager,
        model_names=["Model 1", "Model 2", "Model 3"],
        default_model="Model 1",
    )

    assert isinstance(demo, gr.Interface)

    assert len(demo.input_components) == 2

    image_input = demo.input_components[0]
    model_selector = demo.input_components[1]

    assert isinstance(image_input, gr.Image)
    assert isinstance(model_selector, gr.Dropdown)

    assert model_selector.value == "Model 1"

    choices = [
        choice[1] if isinstance(choice, (tuple, list)) else choice
        for choice in model_selector.choices
    ]

    assert choices == ["Model 1", "Model 2", "Model 3"]

def test_model_selector_uses_selected_model():
    manager = FakeModelManager()

    demo = build_ui(
        manager,
        model_names=["Model 1", "Model 2", "Model 3"],
        default_model="Model 1",
    )

    image = Image.new("RGB", (300, 200), color="green")

    result_2 = demo.fn(image, "Model 2")
    result_3 = demo.fn(image, "Model 3")

    assert manager.calls == [
        ("Model 2", image, 5),
        ("Model 3", image, 5),
    ]

    assert "Model 2 - healthy" in result_2
    assert "Model 3 - healthy" in result_3
    assert result_2 != result_3

def test_model_selector_without_image():
    manager = FakeModelManager()
    demo = build_ui(
        manager,
        model_names=["Model 1", "Model 2", "Model 3"],
        default_model="Model 1",
    )

    result = demo.fn(None, "Model 2")
    assert result is None
    assert manager.calls == []

def setup_multi_model_deployment(tmp_path, monkeypatch, missing=None):
    """Prepare three fake downloaded models and a registry."""

    deployment = tmp_path / "deployment"
    deployment.mkdir()

    models = [
        {"name": "Model 1", "model_id": "model-a"},
        {"name": "Model 2", "model_id": "model-b"},
        {"name": "Model 3", "model_id": "model-c"},
    ]

    (deployment / "model.lock.json").write_text(
        json.dumps({
            "model_id": "model-a",
            "models": models,
        })
    )

    model_root = deployment / "model"

    for index in range(3):
        if index == missing:
            continue

        folder = model_root / f"model_{index}"
        folder.mkdir(parents=True)

        (folder / "model.onnx").write_bytes(b"fake model")
        (folder / "labels.json").write_text('["healthy"]')
        (folder / "model_config.json").write_text(
            '{"image_size": 16}'
        )

    monkeypatch.setattr(leafapp.config, "ROOT", tmp_path)
    monkeypatch.setattr(leafapp.config, "MODEL_DIR", model_root)

    return model_root

def test_main_launches_with_three_model_selector(tmp_path, monkeypatch):
    """Startup should connect the registry, manager and Gradio dropdown."""

    model_root = setup_multi_model_deployment(tmp_path, monkeypatch)

    loaded = []
    launched = {}

    class NamedClassifier:
        def __init__(self, model_name):
            self.model_name = model_name

        def top_k(self, image, k=5):
            return [(f"Tomato___{self.model_name}", 1.0)]

    def fake_from_dir(cls, model_dir):
        model_name = Path(model_dir).name
        loaded.append(Path(model_dir))
        return NamedClassifier(model_name)

    monkeypatch.setattr(LeafClassifier, "from_dir", classmethod(fake_from_dir),)

    monkeypatch.setattr(
        gr.Blocks,
        "launch",
        lambda self, **kwargs: launched.update({
            "demo": self,
            **kwargs,
        }),
    )

    monkeypatch.delenv("PORT", raising=False)

    original_init = gr.TabbedInterface.__init__

    def capture_tabs(self, interface_list, *args, **kwargs):
        launched["interfaces"] = interface_list
        original_init(self, interface_list, *args, **kwargs)

    monkeypatch.setattr(gr.TabbedInterface, "__init__", capture_tabs)
    run_app_main(monkeypatch)

    assert isinstance(launched["demo"], gr.TabbedInterface)
    demo, batch_demo = launched["interfaces"]
    assert isinstance(demo, gr.Interface)
    assert len(demo.input_components) == 2

    selector = demo.input_components[1]
    assert isinstance(selector, gr.Dropdown)
    assert selector.value == "Model 1"

    choices = [
        item[1] if isinstance(item, (tuple, list)) else item
        for item in selector.choices
    ]

    assert choices == ["Model 1", "Model 2", "Model 3"]
    assert loaded == []

    image = Image.new("RGB", (32, 32), color="green")

    result_2 = demo.fn(image, "Model 2")
    result_1 = demo.fn(image, "Model 1")

    assert "Tomato - model 1" in result_2
    assert "Tomato - model 0" in result_1

    assert loaded == [
        model_root / "model_1",
        model_root / "model_0",
    ]

    # The batch tab uses the same registry and lazy-loading manager.
    assert isinstance(batch_demo.input_components[1], gr.Dropdown)
    assert batch_demo.input_components[1].value == "Model 1"
    path = save_leaf_image(tmp_path, "batch_leaf.jpg")
    rows = batch_demo.fn([str(path)], "Model 3")
    assert rows == [["batch_leaf.jpg", "Tomato - model 2", "100.0%"]]
    assert loaded[-1] == model_root / "model_2"


def test_main_rejects_missing_registered_model(tmp_path, monkeypatch):
    """The app should fail clearly if a registered model was not downloaded."""

    setup_multi_model_deployment(
        tmp_path,
        monkeypatch,
        missing=2,
    )

    with pytest.raises(
        FileNotFoundError,
        match="fetch_model_from_clearml",
    ):
        run_app_main(monkeypatch)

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
        result = demo.fn(image)
        image.close()

        assert "Top 5 Predictions" in result, f"{path.name} should give a prediction chart"

    assert len(classifier.calls) == len(images), "The model should be called once per example"


def test_build_ui_deletes_old_uploads():
    """Uploaded photos are deleted from the server after about 10 minutes."""
    demo = build_ui(FakeClassifier(PREDICTIONS))

    assert demo.delete_cache == (600, 600)


def test_description_says_not_a_diagnosis():
    """The app tells users its prediction is not a diagnosis."""
    demo = build_ui(FakeClassifier(PREDICTIONS))

    assert "not a diagnosis" in demo.description


def test_predict_warns_when_no_leaf_found():
    """A photo whose top class is the background class gets a "No leaf found" message."""
    predictions = [("Background_without_leaves", 0.9)] + PREDICTIONS[:4]
    demo = build_ui(FakeClassifier(predictions))
    image = Image.new("RGB", (300, 200), color="green")

    html = demo.fn(image)

    assert "No leaf found" in html


def test_predict_has_no_warning_for_a_leaf():
    """A normal leaf prediction shows the chart without the warning."""
    demo = build_ui(FakeClassifier(PREDICTIONS))
    image = Image.new("RGB", (300, 200), color="green")

    html = demo.fn(image)

    assert "No leaf found" not in html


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
    """The About panel warns that predictions can be wrong and lists the known limitations."""
    demo = build_ui(FakeClassifier(PREDICTIONS))

    assert "can be wrong" in demo.article
    assert "Known limitations" in demo.article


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

    rows = demo.fn([str(path)])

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

def test_model_selector_resets_to_default():
    from app.components import ModelDropdown

    selector = ModelDropdown(
        choices=["ResNet18", "Wider+Deeper", "Wider"],
        value="ResNet18",
    )

    selector.reset_value = "ResNet18"

    assert selector.postprocess(None) == "ResNet18"
    assert selector.postprocess("Wider") == "Wider"