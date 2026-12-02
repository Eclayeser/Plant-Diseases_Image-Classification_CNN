"""Check what the timing script sends to the deployed app and what it reports."""

from concurrent.futures import CancelledError
from unittest.mock import MagicMock

import numpy as np
import pytest
from datasets import ClassLabel, Dataset, Features
from datasets import Image as ImageFeature
from PIL import Image

import app.app
import app.components
from leafapp.config import ROOT
from leafapp.data import DEFAULT_FRACTION, DEFAULT_SEED
from scripts import time_deployed_app

MODEL_NAMES = ["Wider+Deeper", "ResNet18", "Wider"]
CLASS_NAMES = ["Tomato___Leaf_Mold", "Background_without_leaves"]
TEST_PHOTOS = 24
PHOTO_SIZE = (40, 30)
PHONE_PIXELS = 30_000  # stands in for the size of a phone photo, so the tests stay quick
LARGEST_PIXELS = 40_000  # stands in for the app's pixel limit
# Seconds that the 10 timed predictions, the largest image with each model and the batch take.
SECONDS = [2.0, 0.5, 0.5, 0.5, 3.0, 0.6, 0.6, 2.5, 0.7, 0.7, 4.0, 4.5, 5.0, 9.0]


class FakeClient:
    """Stands in for gradio_client.Client: answers "No leaf found" and records what it was sent.

    With an error, the request after failing_request earlier ones gets that error instead of an answer.
    """

    def __init__(self, app_id, failing_request=None, error=None):
        self.config = {"app_id": app_id}
        self.calls = []
        self.failing_request = failing_request
        self.error = error

    def view_api(self, print_info, return_format):
        selector = {"parameter_name": "model_name", "type": {"type": "string", "enum": MODEL_NAMES}}
        return {"named_endpoints": {"/predict": {"parameters": [{"parameter_name": "image"}, selector]}}}

    def predict(self, files, model_name, api_name):
        if len(self.calls) == self.failing_request:
            raise self.error

        if api_name == "/predict_batch":
            self.calls.append((api_name, len(files), model_name))
            rows = [["photo.jpg", "No leaf found", "99.0%"] for _ in files[:-1]]
            rows.append(["photo.jpg", "Couldn't read this file", ""])
            return {"headers": ["File", "Prediction", "Confidence"], "data": rows, "metadata": None}, model_name

        with Image.open(files["path"]) as image:
            photo_number = round(image.getpixel((0, 0))[0] / 10)  # each test photo has its own shade of red
            self.calls.append((api_name, image.width * image.height, model_name, photo_number))
        return "<h3>Top 5 Predictions</h3>", {}, f"Model: {model_name} | No leaf found: 99.0%; Tomato - Leaf Mold: 1.0%"


def run_main(monkeypatch, class_name="Background_without_leaves", seed=0, app_ids=(7, 7), **failure):
    """Run the script on a small test split, with fake clients and a fake clock.

    Every photo of the split shows class_name. The first client fails as the failure settings say.
    Return the script's times and the first client.
    """
    photos = [Image.new("RGB", PHOTO_SIZE, (10 * number, 0, 0)) for number in range(TEST_PHOTOS)]
    labels = [CLASS_NAMES.index(class_name)] * TEST_PHOTOS
    features = Features({"image": ImageFeature(), "label": ClassLabel(names=CLASS_NAMES)})
    test = Dataset.from_dict({"image": photos, "label": labels}, features=features)
    clients = [FakeClient(app_ids[0], **failure), FakeClient(app_ids[1])]
    first_client = clients[0]
    ticks = iter([tick for seconds in SECONDS for tick in (0, seconds)])
    monkeypatch.setattr(time_deployed_app, "load_subset", MagicMock(return_value="rows"))
    monkeypatch.setattr(time_deployed_app, "split", MagicMock(return_value=(None, None, test)))
    monkeypatch.setattr(time_deployed_app, "Client", lambda url, verbose: clients.pop(0))
    monkeypatch.setattr(time_deployed_app, "perf_counter", lambda: next(ticks))
    monkeypatch.setattr(time_deployed_app, "PHONE_PHOTO_PIXELS", PHONE_PIXELS)
    monkeypatch.setattr(time_deployed_app, "MAX_PIXELS", LARGEST_PIXELS)

    return time_deployed_app.main("https://app.example", seed), first_client


def test_main_times_ten_predictions_with_each_model_in_a_row(monkeypatch, capsys):
    times, client = run_main(monkeypatch)

    assert times == SECONDS[:10]
    assert [model_name for _, _, model_name, _ in client.calls[:10]] == (
        ["Wider+Deeper"] * 4 + ["ResNet18"] * 3 + ["Wider"] * 3
    )
    output = capsys.readouterr().out
    assert "Prediction 5 (ResNet18): 3.00 s" in output
    assert "Median 0.65 s, maximum 3.00 s" in output


def test_main_sends_different_photos_of_the_default_test_split_at_phone_size(monkeypatch):
    _, client = run_main(monkeypatch)

    time_deployed_app.load_subset.assert_called_once_with(fraction=DEFAULT_FRACTION, seed=DEFAULT_SEED)
    time_deployed_app.split.assert_called_once_with("rows", seed=DEFAULT_SEED)
    timed_calls = client.calls[:10]
    assert len({photo_number for _, _, _, photo_number in timed_calls}) == 10
    for _, pixels, _, _ in timed_calls:
        assert 0.95 * PHONE_PIXELS < pixels <= PHONE_PIXELS


def test_main_picks_the_photos_with_the_seed(monkeypatch):
    def photo_numbers(seed):
        _, client = run_main(monkeypatch, seed=seed)
        return [photo_number for _, _, _, photo_number in client.calls[:10]]

    assert photo_numbers(0) == photo_numbers(0)
    assert photo_numbers(0) != photo_numbers(1)


@pytest.mark.parametrize("class_name, line, right", [
    ("Background_without_leaves", "right answer: No leaf found", 10),
    ("Tomato___Leaf_Mold", "wrong answer: No leaf found instead of Tomato - Leaf Mold", 0),
])
def test_main_compares_each_answer_with_the_class_of_the_photo(monkeypatch, capsys, class_name, line, right):
    run_main(monkeypatch, class_name)

    output = capsys.readouterr().out
    assert output.count(line) == 10
    assert f"{right} of 10 answers right" in output


def test_main_sends_the_largest_accepted_image_to_every_model(monkeypatch, capsys):
    _, client = run_main(monkeypatch)

    large_calls = client.calls[10:13]
    assert [model_name for _, _, model_name, _ in large_calls] == MODEL_NAMES
    for _, pixels, _, _ in large_calls:
        assert 0.95 * LARGEST_PIXELS < pixels <= LARGEST_PIXELS
    assert "with Wider: 5.00 s" in capsys.readouterr().out


def test_main_sends_a_full_batch_and_counts_the_predictions(monkeypatch, capsys):
    _, client = run_main(monkeypatch)

    assert client.calls[13:] == [("/predict_batch", app.app.MAX_BATCH_FILES, "Wider+Deeper")]
    assert "Batch of 20 photos with Wider+Deeper: 19 predictions in 9.00 s" in capsys.readouterr().out


@pytest.mark.parametrize("app_ids, message", [
    ((7, 7), "The app did not restart during the session"),
    ((7, 8), "The app restarted during the session"),
])
def test_main_reports_whether_the_app_restarted(monkeypatch, capsys, app_ids, message):
    """Gradio gives the app a new ID when it starts, so a changed ID means a restart."""
    run_main(monkeypatch, app_ids=app_ids)

    assert capsys.readouterr().out.endswith(message + "\n")


@pytest.mark.parametrize("error", [CancelledError(), RuntimeError("the app reported an error")])
def test_main_stops_at_a_request_without_an_answer_and_still_reports_the_restart(monkeypatch, capsys, error):
    """An app that restarts drops the request it was working on, so the script must not just crash there."""
    with pytest.raises(SystemExit):
        run_main(monkeypatch, app_ids=(7, 8), failing_request=4, error=error)

    lines = capsys.readouterr().out.splitlines()
    assert lines[-2:] == [f"Prediction 5 (ResNet18): no answer ({error!r})", "The app restarted during the session"]


def test_restart_report_waits_for_an_app_that_is_starting(monkeypatch):
    answers = [ConnectionError("down"), ConnectionError("down"), FakeClient(app_id=8)]
    pauses = []

    def connect(url, verbose):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(time_deployed_app, "Client", connect)
    monkeypatch.setattr(time_deployed_app, "sleep", pauses.append)

    assert time_deployed_app.restart_report("https://app.example", 7) == "The app restarted during the session"
    assert pauses == [time_deployed_app.RESTART_PAUSE] * 2


def test_restart_report_gives_up_on_an_app_that_stays_silent(monkeypatch):
    pauses = []
    monkeypatch.setattr(time_deployed_app, "Client", MagicMock(side_effect=ConnectionError("down")))
    monkeypatch.setattr(time_deployed_app, "sleep", pauses.append)

    report = time_deployed_app.restart_report("https://app.example", 7)

    assert report == "The app gave no answer for 180 seconds after the session"
    assert len(pauses) == time_deployed_app.RESTART_CHECKS


@pytest.fixture
def noisy_photo():
    """A small photo of random pixels, whose JPEG file shrinks a lot at a lower quality."""
    pixels = np.random.default_rng(0).integers(0, 256, (PHOTO_SIZE[1], PHOTO_SIZE[0], 3), dtype=np.uint8)
    return Image.fromarray(pixels)


def test_save_enlarged_keeps_the_shape_and_stays_under_both_limits(noisy_photo, tmp_path):
    path = tmp_path / "large.jpg"

    size = time_deployed_app.save_enlarged(noisy_photo, LARGEST_PIXELS, path)

    with Image.open(path) as image:
        assert image.format == "JPEG"
        assert 0.95 * LARGEST_PIXELS < image.width * image.height <= LARGEST_PIXELS
        assert image.width / image.height == pytest.approx(PHOTO_SIZE[0] / PHOTO_SIZE[1], rel=0.01)
    megabytes = path.stat().st_size / 1_000_000
    assert path.stat().st_size <= time_deployed_app.MAX_UPLOAD_BYTES
    assert size == f"0.0 megapixels, {megabytes:.1f} MB"


def test_save_enlarged_lowers_the_quality_when_the_file_is_too_big(monkeypatch, noisy_photo, tmp_path):
    path = tmp_path / "large.jpg"
    time_deployed_app.save_enlarged(noisy_photo, LARGEST_PIXELS, path)
    best_quality_size = path.stat().st_size
    monkeypatch.setattr(time_deployed_app, "MAX_UPLOAD_BYTES", best_quality_size - 1)

    time_deployed_app.save_enlarged(noisy_photo, LARGEST_PIXELS, path)

    assert path.stat().st_size < best_quality_size


def test_save_enlarged_fails_when_no_quality_fits(monkeypatch, noisy_photo, tmp_path):
    monkeypatch.setattr(time_deployed_app, "MAX_UPLOAD_BYTES", 10)

    with pytest.raises(ValueError, match="above the upload limit"):
        time_deployed_app.save_enlarged(noisy_photo, LARGEST_PIXELS, tmp_path / "large.jpg")


def test_top_answer_is_the_first_class_of_the_report():
    report = "Model: Wider+Deeper | Tomato - Leaf Mold: 60.0%; Tomato - healthy: 20.0%"

    assert time_deployed_app.top_answer(report) == "Tomato - Leaf Mold"


def test_limits_and_address_are_the_ones_of_the_app():
    """The script names the app's upload limit and address itself, so they must not drift apart."""
    assert time_deployed_app.MAX_PIXELS == app.components.MAX_MEGAPIXELS * 1_000_000
    assert app.app.MAX_FILE_SIZE == "10mb"
    assert time_deployed_app.MAX_UPLOAD_BYTES == 10 * 1024 * 1024
    assert time_deployed_app.APP_URL in (ROOT / "README.md").read_text(encoding="utf-8")


def test_parse_args_defaults_to_the_live_app_and_seed_zero():
    args = time_deployed_app.parse_args([])

    assert (args.url, args.seed) == (time_deployed_app.APP_URL, 0)
    assert time_deployed_app.parse_args(["--seed", "3"]).seed == 3
