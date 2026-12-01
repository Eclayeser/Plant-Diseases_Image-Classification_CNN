"""Build and launch the Gradio interface for single and batch leaf predictions."""

import argparse
from itertools import cycle
import logging
import os
from pathlib import Path
import gradio as gr
from PIL import Image, ImageOps
from app.components import (
    FLAG_REASON,
    IMAGE_READ_ERRORS,
    MAX_MEGAPIXELS,
    LeafImage,
    ModelDropdown,
    PredictionFlagger,
)
from leafapp.config import MODEL_DIR, MODEL_FILE, LABELS_FILE, MODEL_CONFIG_FILE
from leafapp.config import load_model_registry
from leafapp.labels import format_class_name
from leafapp.predict import LeafClassifier, ModelManager

LOGGER = logging.getLogger(__name__)
TOP_K = 5  # predictions shown for one photo
COLORS = ["#2e7d32", "#1565c0", "#ef8f00", "#d84315", "#6a1b9a"]  # one colour per rank, starting again after the last
APP_DIR = Path(__file__).parent
GALLERY_DIR = APP_DIR / "gallery"
EXAMPLES_FOR_PREDICTED_DIR = APP_DIR / "class_examples"
ABOUT_MODELS = (APP_DIR / "about_models.md").read_text(encoding="utf-8")
APP_CSS = (APP_DIR / "style.css").read_text(encoding="utf-8")
NO_LEAF_CLASS = "Background_without_leaves"
NO_LEAF_MESSAGE = "<p><strong>No leaf found.</strong> Please, try a photo of a single leaf.</p>"
LOW_CONFIDENCE_THRESHOLD = 0.5  # below this the model gives its own top answer less than an even chance
LOW_CONFIDENCE_MESSAGE = "<p><strong>The model is not confident in this prediction.</strong> Please, try a clearer photo of a single leaf.</p>"
MAX_BATCH_FILES = 20  # keeps memory and request time low on Render's free tier
MAX_FILE_SIZE = "10mb"  # Gradio rejects larger uploads
DEFAULT_PORT = 8080  # used when $PORT is not set
APP_TITLE = "Plant Disease Classification"
DISCLAIMER = "It gives a first opinion for the crops and diseases the model was trained on and is not a diagnosis."
FLAGGING_NOTICE = (
    "Flagging saves the model name, prediction labels, confidence scores and a timestamp. "
    "Uploaded images and filenames are not saved in flag reports."
)
FLAG_DIR = Path(".gradio/flagged")  # each tab keeps its reports in its own subfolder
FLAG_BUTTON_LABEL = "Flag incorrect prediction"
FLAGGED_LABEL = "Flagged"  # shown on the button after a report
SINGLE_MODEL_NAME = "Single model"  # named in flag reports when one model is served without a name
UPLOAD_CLEANUP = (600, 600)  # every 10 minutes, delete uploads older than 10 minutes
SHARED_SETTINGS = {  # settings used by both tabs
    "title": APP_TITLE,
    "flagging_mode": "never",
    "delete_cache": UPLOAD_CLEANUP,
    "article": ABOUT_MODELS,
    "analytics_enabled": False,  # send no usage statistics or version checks to Gradio
}

def prediction_chart_html(names, percents):
    """Show the top predictions as horizontal bars, one bar per name."""
    rows = [f"<h3>Top {len(names)} Predictions</h3>"]

    for i, (name, percent, color) in enumerate(zip(names, percents, cycle(COLORS))):
        weight = "bold" if i == 0 else "normal"

        name_html = f'<p style="font-weight:{weight}; margin:10px 0 4px;">{name}</p>'

        # Grey background with a coloured bar showing the percentage
        bar_html = (
            f'<div style="flex:1; background:#eeeeee;">'
            f'<div style="width:{percent}%; background:{color}; height:22px;"></div>'
            f'</div>'
        )

        percent_html = f'<span style="width:55px; text-align:right;">{percent}%</span>'

        bar_row = f'<div style="display:flex; align-items:center; gap:8px;">{bar_html}{percent_html}</div>'

        row = f'<div>{name_html}{bar_row}</div>'

        rows.append(row)

    return "".join(rows)


def display_name(class_name):
    """Readable class name; the background class is shown as "No leaf found"."""
    if class_name == NO_LEAF_CLASS:
        return "No leaf found"
    return format_class_name(class_name)


def is_low_confidence(class_name, probability):
    """True when the top prediction is a leaf class with a probability below the threshold."""
    return class_name != NO_LEAF_CLASS and probability < LOW_CONFIDENCE_THRESHOLD


def turn_upright(image):
    """Turn a photo the way its EXIF rotation tag says, as Gradio does on the single-image tab.

    Pillow raises several kinds of error when the EXIF data is damaged. The photo is then
    used as it is, also as on the single-image tab, so the rest of the batch keeps its rows.
    """
    try:
        return ImageOps.exif_transpose(image)
    except Exception as err:
        LOGGER.warning("Could not apply a photo's EXIF rotation tag, so the photo is used unturned: %r", err)
        return image


def predict_batch(classifier, files, model_name=None):
    """Return one table row (file name, top prediction, confidence) for each uploaded image."""
    rows = []

    if not files:
        return rows

    if len(files) > MAX_BATCH_FILES:
        raise gr.Error(f"Please upload at most {MAX_BATCH_FILES} images at a time.")

    for path in files:
        file_name = Path(path).name

        try:
            with Image.open(path) as img:
                img.load()  # a file that can't be read fails here, before the rotation is tried
                image = turn_upright(img).convert("RGB")
        except Image.DecompressionBombError:
            rows.append([file_name, f"Image too large (max {MAX_MEGAPIXELS} megapixels)", ""])
            continue
        except IMAGE_READ_ERRORS:
            rows.append([file_name, "Couldn't read this file", ""])
            continue

        if model_name is None:
            predictions = classifier.top_k(image, k=1)
        else:
            predictions = classifier.top_k(model_name, image, k=1)
        top_name, probability = predictions[0]
        prediction = display_name(top_name)
        if is_low_confidence(top_name, probability):
            prediction = f"Not sure ({prediction})"

        confidence = f"{probability * 100:.1f}%"

        rows.append([file_name, prediction, confidence])

    return rows


def build_model_selector(model_names, default_model=None):
    """Create a validated dropdown shared by both prediction interfaces."""
    if not model_names:
        raise ValueError("At least one model must be available")
    if default_model is None:
        default_model = model_names[0]
    if default_model not in model_names:
        raise ValueError("Default model must be selectable")
    selector = ModelDropdown(
        choices=model_names, value=default_model,
        label="Classification Model", interactive=True,
    )

    selector.reset_value = default_model

    return selector

def single_flag_visibility(prediction):
    """Show the flag button only when a prediction exists."""
    return gr.update(
        visible=bool(prediction),
        interactive=True,
        value=FLAG_BUTTON_LABEL,
    )

def flag_single_prediction(prediction, flagger):
    """Report the current single-image prediction."""
    flagger.flag(
        prediction,
        flag_option=FLAG_REASON,
    )
    return gr.update(interactive=False, value=FLAGGED_LABEL)

def reset_single_flagging():
    """Clear stored predictions and hide flagging controls."""
    return gr.update(samples=[], visible=False), None, gr.update(visible=False)


def format_predictions(predictions, model_name):
    """Render predictions and example images of the top class."""
    names = [display_name(name) for name, _ in predictions]
    percents = [round(probability * 100, 1) for _, probability in predictions]
    chart = prediction_chart_html(names, percents)
    prediction_text = f"Model: {model_name} | " + "; ".join(
        f"{name}: {percent:.1f}%"
        for name, percent in zip(names, percents)
    )

    top_class, top_probability = predictions[0]
    if top_class == NO_LEAF_CLASS:
        return NO_LEAF_MESSAGE + chart, gr.update(samples=[], visible=False), prediction_text
    if is_low_confidence(top_class, top_probability):
        chart = LOW_CONFIDENCE_MESSAGE + chart

    folder = EXAMPLES_FOR_PREDICTED_DIR / top_class
    pictures = [[str(path)] for path in sorted(folder.glob("*.jpg"))]

    return chart, gr.update(
        samples=pictures,
        visible=bool(pictures),
        label=f"Examples of {format_class_name(top_class)}",
    ), prediction_text

def wire_single_flagging(demo, examples_dataset, prediction_output):
    """Configure single-image flagging and reset callbacks."""
    # The built-in Clear only resets the Dataset's selected index, so also hide the examples
    clear_button = next(
        b for b in demo.blocks.values()
        if isinstance(b, gr.ClearButton)
    )

    flagger = PredictionFlagger(FLAG_DIR / "single")

    with demo:
        gr.Markdown(FLAGGING_NOTICE)
        flag_button = gr.Button(FLAG_BUTTON_LABEL, visible=False)
        clear_button.click(
            fn=reset_single_flagging,
            outputs=[examples_dataset, prediction_output, flag_button],
            queue=False,
            api_visibility="private",
        )
        prediction_output.change(
            fn=single_flag_visibility,
            inputs=prediction_output,
            outputs=flag_button,
            queue=False,
            api_visibility="private",
        )

        flag_button.click(
            fn=lambda prediction: flag_single_prediction(prediction, flagger),
            inputs=prediction_output,
            outputs=flag_button,
            trigger_mode="once",
            api_visibility="private",
        )


def build_ui(classifier, model_names=None, default_model=None):
    """Build the single-image tab, optionally with model selection."""

    def predict_single(image):
        if image is None:
            return None, gr.update(samples=[], visible=False), None
        return format_predictions(classifier.top_k(image, k=TOP_K), default_model or SINGLE_MODEL_NAME)

    def predict_selected(image, model_name):
        if image is None:
            return None, gr.update(samples=[], visible=False), None
        return format_predictions(classifier.top_k(model_name, image, k=TOP_K), model_name)

    image_input = LeafImage(type="pil", label="Upload a leaf image")
    gallery = sorted(GALLERY_DIR.glob("*.jpg"))
    examples = [[str(path)] for path in gallery]

    if model_names is None:
        inputs = image_input
        predict_fn = predict_single
    else:
        selector = build_model_selector(model_names, default_model)
        inputs = [image_input, selector]
        predict_fn = predict_selected

    examples_dataset = gr.Dataset(
        components=["image"],
        samples=[],
        label="Examples of the top prediction",
        visible=False,
        elem_id="class-examples",
        render=False,
    )

    prediction_output = gr.Textbox(label="Prediction report", visible=False, interactive=False)

    demo = gr.Interface(
        fn=predict_fn,
        inputs=inputs,
        outputs=[gr.HTML(label=f"Top {TOP_K} Predictions"), examples_dataset, prediction_output],
        description=f"Upload a plant leaf image to identify its disease, or pick one from the gallery below. {DISCLAIMER}",
        examples=examples,
        cache_examples=False,
        api_name="predict",
        **SHARED_SETTINGS,
    )

    wire_single_flagging(demo, examples_dataset, prediction_output)
    return demo


def batch_flag_visibility(rows):
    """Show flagging controls when at least one valid prediction exists."""
    has_prediction = any(confidence for _, _, confidence in (rows or []))
    return gr.update(visible=has_prediction)

def flag_batch_row(rows, row_number, flagger, model_name):
    """Report an individual prediction from the batch table."""

    if not rows or row_number is None or not 1 <= row_number <= len(rows):
        raise gr.Error("Select a valid prediction row.")

    _, prediction, confidence = rows[int(row_number) - 1]

    if not confidence:
        raise gr.Error("This row does not contain a valid prediction.")

    if not model_name:
        raise gr.Error("Make a prediction before flagging it.")

    flagger.flag(
        f"Model: {model_name} | {prediction}: {confidence}",
        flag_option=FLAG_REASON,
    )
    return gr.update(interactive=False, value=FLAGGED_LABEL)


def reset_batch_flag_button():
    """Allow another report when the batch results or selected row change."""
    return gr.update(
        interactive=True,
        value=FLAG_BUTTON_LABEL,
    )


def wire_batch_flagging(demo, model_output):
    """Configure batch prediction flagging callbacks."""
    flagger = PredictionFlagger(FLAG_DIR / "batch")
    with demo:
        gr.Markdown(FLAGGING_NOTICE)
        with gr.Row(visible=False) as flag_controls:
            row_number = gr.Number(label="Row to flag", precision=0, minimum=1)
            flag_button = gr.Button(FLAG_BUTTON_LABEL)

        demo.output_components[0].change(
            fn=batch_flag_visibility,
            inputs=demo.output_components[0],
            outputs=flag_controls,
            queue=False,
            api_visibility="private",
        )

        for component in (demo.output_components[0], row_number, model_output):
            component.change(
                fn=reset_batch_flag_button,
                outputs=flag_button,
                queue=False,
                api_visibility="private",
            )

        flag_button.click(
            fn=lambda rows, row, model: flag_batch_row(rows, row, flagger, model),
            inputs=[demo.output_components[0], row_number, model_output],
            outputs=flag_button,
            trigger_mode="once",
            api_visibility="private",
        )


def build_batch_ui(classifier, model_names=None, default_model=None):
    """Build the batch tab, optionally with model selection."""
    def predict(files):
        rows = predict_batch(classifier, files)
        return rows, (default_model or SINGLE_MODEL_NAME) if rows else None

    def predict_selected(files, model_name):
        rows = predict_batch(classifier, files, model_name=model_name)
        return rows, model_name if rows else None

    file_input = gr.File(file_count="multiple", file_types=["image"],
                         type="filepath", label="Upload leaf images")
    if model_names is None:
        inputs = file_input
        predict_fn = predict
    else:
        inputs = [file_input, build_model_selector(model_names, default_model)]
        predict_fn = predict_selected

    model_output = gr.Textbox(
        label="Prediction model",
        visible=False,
        interactive=False,
    )

    demo = gr.Interface(
        fn=predict_fn,
        inputs=inputs,
        outputs=[gr.Dataframe(
            headers=["File", "Prediction", "Confidence"],
            type="array",
            show_row_numbers=True,
            label="Predictions",
            column_widths=["30%", "38%", "32%"],
            wrap=True,
        ), model_output],
        description=f"Upload up to {MAX_BATCH_FILES} leaf photos at once to get the top prediction for each one. {DISCLAIMER}",
        api_name="predict_batch",
        **SHARED_SETTINGS,
    )


    wire_batch_flagging(demo, model_output)
    return demo


def build_deployed_interfaces(model_dir=None):
    """Construct both tabs using the same classifier or model manager."""
    if model_dir is not None:
        classifier = LeafClassifier.from_dir(model_dir)
        name = f"Local preview ({Path(model_dir).name})"
        return (
            build_ui(classifier, default_model=name),
            build_batch_ui(classifier, default_model=name),
        )
    registry = load_model_registry()
    models = registry["models"]
    if len(models) == 1:
        classifier = LeafClassifier.from_dir(MODEL_DIR)
        name = models[0]["name"]
        return (
            build_ui(classifier, default_model=name),
            build_batch_ui(classifier, default_model=name),
        )

    model_dirs = {
        model["name"]: MODEL_DIR / model["model_id"]
        for model in models
    }
    for model_dir in model_dirs.values():
        for file_name in (MODEL_FILE, LABELS_FILE, MODEL_CONFIG_FILE):
            file_path = model_dir / file_name
            if not file_path.is_file():
                raise FileNotFoundError(
                    f"Missing model file: {file_path}. "
                    "Run: python -m scripts.fetch_models_from_clearml"
                )

    manager = ModelManager(model_dirs=model_dirs)
    default_model = models[0]["name"]
    model_names = list(model_dirs)
    return (
        build_ui(manager, model_names, default_model),
        build_batch_ui(manager, model_names, default_model),
    )


def build_deployed_ui(model_dir=None):
    """Build the complete application with both prediction tabs."""
    demo = gr.TabbedInterface(
        list(build_deployed_interfaces(model_dir)),
        tab_names=["Single image", "Batch prediction"],
        analytics_enabled=False,  # TabbedInterface does not take this setting from its tabs
    )
    demo.title = APP_TITLE  # browser tab title, otherwise it says "Gradio"
    demo.delete_cache = UPLOAD_CLEANUP  # TabbedInterface does not take this setting from its tabs
    return demo

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Launch the plant disease classification app.")
    parser.add_argument("--model-dir", type=Path, default=None, help="Preview a local exported model instead of the deployed registry.")
    args = parser.parse_args()

    demo = build_deployed_ui(args.model_dir)
    demo.launch(
        server_port=int(os.getenv("PORT", DEFAULT_PORT)),
        max_file_size=MAX_FILE_SIZE,
        css=APP_CSS,
    )
