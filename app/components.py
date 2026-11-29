"""Handle unreadable uploads in the Gradio image input."""

import gradio as gr
from PIL import Image

IMAGE_READ_ERRORS = (OSError, ValueError, SyntaxError)

class LeafImage(gr.Image):
    """An image input that shows a clear message when a file can't be read.
    """
    def get_block_name(self):
        return "image"  # draw it with Gradio's normal image box in the browser

    def preprocess(self, payload):
        try:
            return super().preprocess(payload)
        except Image.DecompressionBombError as err:
            raise gr.Error(f"This image is too large (max {2 * Image.MAX_IMAGE_PIXELS // 1_000_000} megapixels).") from err
        except IMAGE_READ_ERRORS as err:
            raise gr.Error("Couldn't read this file. Upload a JPG or PNG photo of a leaf.") from err

class PredictionFlagger(gr.CSVLogger):
    """Record flagged predictions without retaining uploaded images."""

    def setup(self, components, flagging_dir):
        super().setup(components[-1:], flagging_dir)

    def flag(self, flag_data, flag_option=None, username=None):
        if not flag_data or not flag_data[-1]:
            raise gr.Error("Make a prediction before flagging it.")
        count = super().flag(flag_data[-1:], flag_option=flag_option)
        gr.Info("Prediction flagged. Thank you for your feedback.")
        return count

class PredictionInterface(gr.Interface):
    """Provide flagging notifications and reset button behaviour."""

    def attach_flagging_events(self, flag_btns, _clear_btn, _submit_event):
        from gradio.flagging import FlagMethod

        for button, (label, value) in zip(flag_btns or [], self.flagging_options):
            flag_method = FlagMethod(self.flagging_callback, label, value)

            button.click(
                fn=flag_method,
                inputs=self.input_components + self.output_components,
                outputs=button,
                preprocess=False,
                queue=True,
                api_visibility="private",
            )

            for event in (_clear_btn.click, _submit_event.success):
                event(
                    fn=flag_method.reset,
                    inputs=None,
                    outputs=button,
                    queue=False,
                    api_visibility="private",
                )