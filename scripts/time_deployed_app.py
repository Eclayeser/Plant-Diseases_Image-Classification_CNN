"""Time the deployed app on random test photos and send it the largest inputs it accepts (criterion N4)."""

import argparse
import random
import statistics
import tempfile
from pathlib import Path
from time import perf_counter, sleep

from gradio_client import Client, handle_file

from app.app import MAX_BATCH_FILES, display_name
from app.components import MAX_IMAGE_PIXELS
from leafapp.data import DEFAULT_FRACTION, DEFAULT_SEED, load_subset, split

APP_URL = "https://plant-disease-classifier-4r08.onrender.com"
TIMED_PREDICTIONS = 10  # criterion N4 asks for 10 timed predictions
PHONE_PHOTO_PIXELS = 12_000_000  # dataset photos are 256 x 256, a phone photo has about 12 megapixels
MAX_PIXELS = 2 * MAX_IMAGE_PIXELS  # Pillow raises its error above this many pixels
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # how Gradio reads the app's upload limit of "10mb"
JPEG_QUALITIES = (100, 95, 90, 80, 70)  # tried in this order until the file is small enough to upload
RESTART_CHECKS = 36  # how many times the app is asked for its ID after the session
RESTART_PAUSE = 5  # seconds between two of these checks, because a restarting app is silent for a while


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Time the deployed app on random test photos (criterion N4).")
    parser.add_argument("--url", default=APP_URL, help="Address of the app to time.")
    parser.add_argument("--seed", type=int, default=0, help="Seed that picks the test photos.")
    return parser.parse_args(argv)


def find_model_names(client):
    """Return the model names that the app's model selector offers."""
    api = client.view_api(print_info=False, return_format="dict")
    parameters = api["named_endpoints"]["/predict"]["parameters"]
    return next(parameter["type"]["enum"] for parameter in parameters if parameter["parameter_name"] == "model_name")


def ask(client, step, *args, **kwargs):
    """Send one request to the app and return its answer and the seconds it took.

    If the app gives no answer, name the step and stop the script. An app that restarts drops
    the request it was working on, so a restart shows here first.
    """
    start = perf_counter()
    try:
        answer = client.predict(*args, **kwargs)
    except Exception as error:
        print(f"{step}: no answer ({error!r})")
        raise SystemExit(1) from error
    return answer, perf_counter() - start


def save_enlarged(photo, pixels, path):
    """Scale the photo, in its own shape, to just under the given number of pixels and save it as a JPEG.

    The JPEG quality is the best one that keeps the file under the app's upload limit.
    Return the size of the saved image as text.
    """
    scale = (pixels / (photo.width * photo.height)) ** 0.5
    image = photo.convert("RGB").resize((int(photo.width * scale), int(photo.height * scale)))

    for quality in JPEG_QUALITIES:
        image.save(path, quality=quality)
        file_size = path.stat().st_size
        if file_size <= MAX_UPLOAD_BYTES:
            return f"{image.width * image.height / 1_000_000:.1f} megapixels, {file_size / 1_000_000:.1f} MB"
    raise ValueError(f"The image is above the upload limit even at JPEG quality {JPEG_QUALITIES[-1]}")


def top_answer(report):
    """Return the first class name in the app's prediction report."""
    return report.split(" | ", 1)[1].split(":", 1)[0]


def restart_report(url, app_id):
    """Say whether the app restarted since app_id was read. Gradio gives the app a new ID every time it starts.

    An app that is restarting does not answer, so it is asked again every RESTART_PAUSE seconds.
    """
    for _ in range(RESTART_CHECKS):
        try:
            new_app_id = Client(url, verbose=False).config["app_id"]
        except Exception:
            sleep(RESTART_PAUSE)
            continue
        if new_app_id != app_id:
            return "The app restarted during the session"
        return "The app did not restart during the session"
    return f"The app gave no answer for {RESTART_CHECKS * RESTART_PAUSE} seconds after the session"


def run_session(client, seed):
    """Send the timed predictions, the largest accepted image and a full batch, and return the times in seconds."""
    model_names = find_model_names(client)
    _, _, test = split(load_subset(fraction=DEFAULT_FRACTION, seed=DEFAULT_SEED), seed=DEFAULT_SEED)
    class_names = test.features["label"].names
    rows = [test[index] for index in random.Random(seed).sample(range(len(test)), MAX_BATCH_FILES)]

    with tempfile.TemporaryDirectory() as folder:
        photos = [Path(folder) / f"photo_{number}.jpg" for number in range(1, MAX_BATCH_FILES + 1)]
        for row, path in zip(rows, photos):
            size = save_enlarged(row["image"], PHONE_PHOTO_PIXELS, path)
        print(f"Photos: {MAX_BATCH_FILES} random test photos enlarged to phone size (the last one: {size})")

        times = []
        right = 0
        for run in range(TIMED_PREDICTIONS):
            model_name = model_names[run * len(model_names) // TIMED_PREDICTIONS]
            step = f"Prediction {run + 1} ({model_name})"
            (_, _, report), seconds = ask(client, step, handle_file(photos[run]), model_name, api_name="/predict")
            times.append(seconds)
            answer, truth = top_answer(report), display_name(class_names[rows[run]["label"]])
            if answer == truth:
                right += 1
                verdict = f"right answer: {answer}"
            else:
                verdict = f"wrong answer: {answer} instead of {truth}"
            print(f"{step}: {seconds:.2f} s, {verdict}")
        print(f"Median {statistics.median(times):.2f} s, maximum {max(times):.2f} s, "
              f"{right} of {TIMED_PREDICTIONS} answers right")

        large = Path(folder) / "largest_accepted_image.jpg"
        size = save_enlarged(rows[0]["image"], MAX_PIXELS, large)
        for model_name in model_names:
            step = f"Largest accepted image ({size}) with {model_name}"
            _, seconds = ask(client, step, handle_file(large), model_name, api_name="/predict")
            print(f"{step}: {seconds:.2f} s")

        step = f"Batch of {MAX_BATCH_FILES} photos with {model_names[0]}"
        batch = [handle_file(path) for path in photos]
        (table, _), seconds = ask(client, step, batch, model_names[0], api_name="/predict_batch")
        predicted = sum(1 for _, _, confidence in table["data"] if confidence)
        print(f"{step}: {predicted} predictions in {seconds:.2f} s")

    return times


def main(url=APP_URL, seed=0):
    """Time predictions on random test photos, then send the largest accepted image and a full batch.

    Dataset photos are small, so each one is enlarged to the size of a phone photo before it is sent.
    The app keeps one model in memory, so the first prediction after a change of model also loads
    that model. Each model therefore gets its share of the timed predictions in a row.

    The deployed models may have seen these photos in training, so the number of right answers
    shows that the deployment works and is not an accuracy estimate. The app must be awake and
    must offer several models. Return the times of the timed predictions in seconds.
    """
    client = Client(url, verbose=False)
    app_id = client.config["app_id"]
    try:
        return run_session(client, seed)
    finally:
        print(restart_report(url, app_id))


if __name__ == "__main__":
    args = parse_args()
    main(args.url, args.seed)
