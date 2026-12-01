"""Handle unreadable uploads in the Gradio image input."""

import gradio as gr
from PIL import Image

IMAGE_READ_ERRORS = (OSError, ValueError, SyntaxError)
MAX_IMAGE_PIXELS = 6_500_000  # Pillow raises an error at twice this many pixels
MAX_MEGAPIXELS = 2 * MAX_IMAGE_PIXELS // 1_000_000  # the limit named in the error messages
FLAG_REASON = "Incorrect prediction"

# Pillow keeps one limit for the whole process, so setting it here on import also covers the photos
# that the batch tab opens with Image.open in app/app.py.
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS

class LeafImage(gr.Image):
    """An image input that shows a clear message when a file can't be read.
    """
    def get_block_name(self):
        return "image"  # draw it with Gradio's normal image box in the browser

    def preprocess(self, payload):
        try:
            return super().preprocess(payload)
        except Image.DecompressionBombError as err:
            raise gr.Error(f"This image is too large (max {MAX_MEGAPIXELS} megapixels).") from err
        except IMAGE_READ_ERRORS as err:
            raise gr.Error("Couldn't read this file. Upload a JPG or PNG photo of a leaf.") from err

class ModelDropdown(gr.Dropdown):
    """Reset to the configured default model instead of an empty value."""

    reset_value = None

    def get_block_name(self):
        return "dropdown"

    def postprocess(self, value):
        if value is None:
            value = self.reset_value

        return super().postprocess(value)

class PredictionFlagger:
    """Record prediction text without retaining uploaded images."""

    def __init__(self, flagging_dir):
        self._logger = gr.CSVLogger()
        self._logger.setup(
            [gr.Textbox(label="Prediction", render=False)],
            str(flagging_dir),
        )

    def flag(self, prediction: str, flag_option=FLAG_REASON):
        if not isinstance(prediction, str) or not prediction.strip():
            raise gr.Error("Make a prediction before flagging it.")

        count = self._logger.flag(
            [prediction],
            flag_option=flag_option,
        )
        gr.Info("Prediction flagged. Thank you for your feedback.")
        return count
