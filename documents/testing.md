# Test Strategy

We use different levels of testing to check that individual parts of our project work correctly and that they work together as expected. Automated tests are written using pytest and stored in the `tests/` directory.

## Unit Testing

Unit tests check individual functions and components.

| What is tested | Why |
|---|---|
| Data splitting, augmentation and normalisation | To make sure images are prepared correctly and data splits are stratified, do not overlap and are the same for the same seed. |
| Model architectures and output shapes | To check that the models produce the expected outputs. |
| Model and optimiser configuration | To make sure the correct settings are used. |
| Early stopping | To check that training stops when there is no improvement. |
| Evaluation metrics and error analysis | To make sure metrics, confusion matrices and misclassified images are reported correctly. |
| Invalid settings and label formatting | To reject invalid model and optimiser settings and display readable class names. |
| Normalisation statistics | To make sure the mean and standard deviation are calculated correctly and only from the training images, without augmentation or normalisation. |
| Command-line arguments | To make sure training and evaluation accept valid arguments and reject invalid ones. |
| Softmax and top-k predictions | To make sure prediction probabilities are calculated and sorted correctly. |
| Robustness corruptions | To make sure each corruption keeps the image shape and pixel range and gets stronger with severity. |

## Integration Testing

Integration tests check how different parts of the project work together.

| What is tested | Why |
|---|---|
| Training loop and weight updates | To make sure model weights are updated correctly during training, the training loss is averaged over all images and the loop stops early when the validation loss stops improving. |
| Saving and loading checkpoints | To make sure trained models can be restored correctly. |
| Image preprocessing and prediction | To check that images are processed correctly before prediction. |
| Gradio interface and example gallery | To make sure images can be passed to the prediction function and results are displayed. |
| Examples of the top prediction | To make sure the app shows images of the top class (none when no leaf is found), and that fetching them keeps the old images if ClearML fails. |
| ClearML tracking | To check metric logging, checkpoint handling and task management. |
| ONNX export | To make sure the exported model uses the correct normalisation, gives the same output as PyTorch and is uploaded to ClearML as one model. |
| App warnings and errors | To make sure users see a clear message when no leaf is found, confidence is low or a file cannot be read. |
| Batch prediction | To make sure each image gets one row and an unreadable file gets an error row without stopping the batch. |
| Model selection | To make sure every model in `model.lock.json` is loaded and the selected one makes the prediction. |
| Flag reports | To make sure a flag saves only the prediction text, flag and timestamp. |
| Training failure handling | To make sure available checkpoints are preserved and the ClearML task is marked as failed when training fails. |
| Robustness evaluation | To make sure every corruption setting is evaluated with its own corruption and the model's normalisation, the results are saved and the ClearML task is marked as failed when an evaluation fails. |
| Example image scripts | To make sure the gallery and class-example scripts save the first photos of the right classes and upload them only when they exist. |
| Timing script for the deployed app | To make sure it picks the test photos with its seed, times every prediction and compares the answer with the photo's class, sends the largest image the app accepts and a full batch, stops at a request that gets no answer, and reports whether the app restarted. |

The pytest tests do not need the full dataset, a GPU, a connection to ClearML or internet access. They mainly use small test images, fake models and fake ClearML objects. We use pytest's `monkeypatch` to replace slow or external parts and `tmp_path` to create temporary files. This keeps the tests fast.

## End-to-End Testing

`tests/test_end_to_end.py` tests the whole pipeline by training a small model for one epoch, evaluating it, exporting it to ONNX and predicting one image using `LeafClassifier`.

It checks that each step works with the output of the previous step and that the top-5 probabilities are between 0 and 1. Fake data and mocked ClearML objects are used to keep the test fast and avoid external connections.

## Continuous Integration

Two GitHub Actions workflows run on every push:

| Workflow | What it does | Why |
|---|---|---|
| `tests.yml` | Runs all pytest tests with coverage on Python 3.12 (CPU only) and fails if coverage is below 100%. | To catch broken or untested code before it is merged. |
| `deploy-check.yml` | Installs only the deployment requirements, checks that torch is not installed, downloads every model in `model.lock.json` and the example images from ClearML, makes a single and a batch prediction with each model and checks that every leaf class has 3 readable example images. | To check that the app works with the real models, images and deployment dependencies. |

## System Testing

The complete application should also be tested manually by uploading leaf images, selecting example images, switching between models, uploading several images in the batch tab, flagging a prediction and checking the prediction results, the examples of the top prediction, warnings and error messages.

This helps us check the user experience, which is not fully covered by automated tests.

`scripts/time_deployed_app.py` checks the efficiency criterion (N4 in the [requirements](requirements_and_success_criteria.md)) on the live app. It takes random photos from the test set and enlarges them to the size of a phone photo. It then times 10 predictions and counts the right answers, sends the largest image the app accepts with each model and a batch of 20 photos, and reports whether the app restarted.

## Model Evaluation

Model performance is evaluated separately using accuracy, precision, recall, F1-score and confusion matrices.

The validation set is used to compare models, while the test set is used for final evaluation.

## Running the Tests

Run all pytest tests:

`python -m pytest tests/`

Run tests with code coverage:

`python -m pytest tests/ --cov --cov-report=term-missing`

As of 1 December 2026, all 381 pytest tests passed, with 100% code coverage for `leafapp/`, `app/`, `scripts/`, `train.py` and `evaluate.py`. The measurement leaves out only the `if __name__ == "__main__":` lines that start a script.

New features and bug fixes should include relevant tests to prevent existing functionality from breaking.