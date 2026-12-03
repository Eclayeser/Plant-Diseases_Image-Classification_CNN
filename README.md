# Plant Disease Classification

A web app that identifies plant diseases from a photo of a leaf. For a single photo it shows the five most likely of 39 classes (26 diseases, 12 healthy leaf types and photos without a leaf, across 14 crops); several photos can also be checked at once. It uses a CNN trained from scratch in PyTorch and a ResNet18 transfer-learning model, served with Gradio.

## Team 3: Pumpkin Jr

5CCSAGAP Small Group Project, King's College London. 7 members:

| Name | GitHub |
|---|---|
| Mark Tarnavskyi | [Eclayeser](https://github.com/Eclayeser) |
| Pranay Singh | [Amiri05](https://github.com/Amiri05) |
| Illia Putintsev | [illiaputintsev](https://github.com/illiaputintsev) |
| Javier Fimia | [JaviF96](https://github.com/JaviF96) |
| Reon Carroll-Ito | [ReoMaxx](https://github.com/ReoMaxx) |
| Gul Nil Kayalioglu | [nilkayalioglu](https://github.com/nilkayalioglu) |
| Mario Westphalen Cavicchioli | [MarioCavicchioli](https://github.com/MarioCavicchioli) |

## Main Links

The full list of project links is in `ProjectLinks.md` in the submission folder.

- **Repository:** https://github.com/Eclayeser/Plant-Diseases_Image-Classification_CNN
- **Live app:** https://plant-disease-classifier-4r08.onrender.com (free tier: the first visit after 15 idle minutes takes about a minute)

### Final models 
| Model | ClearML model | Training task | Write-up |
|---|---|---|---|
| Wider+Deeper CNN (seed 45) | [`e10c56f879504f13837d47965be973f3`](https://app.clear.ml/projects/93fd565121f041b38b7914098b4df984/models/e10c56f879504f13837d47965be973f3/general) | [`f7139668aca54192892ad23dbe6c5b87`](https://app.clear.ml/projects/93fd565121f041b38b7914098b4df984/tasks/f7139668aca54192892ad23dbe6c5b87/output/log) | [Report](documents/experiments/SGP-81/sgp81_final_production_runs.md) |
| Wider CNN (seed 44) | [`3fd958c7abcf45af8a420609d8862d94`](https://app.clear.ml/projects/93fd565121f041b38b7914098b4df984/models/3fd958c7abcf45af8a420609d8862d94/general) | [`6c0a69e2d95f4a839db41b10a401ac7b`](https://app.clear.ml/projects/93fd565121f041b38b7914098b4df984/tasks/6c0a69e2d95f4a839db41b10a401ac7b/output/log) | [Report](documents/experiments/SGP-81/sgp81_final_production_runs.md) |
| ResNet18, transfer learning (seed 44) | [`b42092f277924c0a83afebe689dfdb5f`](https://app.clear.ml/projects/93fd565121f041b38b7914098b4df984/models/b42092f277924c0a83afebe689dfdb5f/general) | [`23edd3eb3f8e436aacbeeef0bbc1775c`](https://app.clear.ml/projects/93fd565121f041b38b7914098b4df984/tasks/23edd3eb3f8e436aacbeeef0bbc1775c/output/log) | [Report](documents/experiments/SGP-69/sgp69_resnet18_full_data.md) |

The ClearML links need access to Pumpkin Jr's workspace. The live app runs the models pinned in [`deployment/model.lock.json`](deployment/model.lock.json).

## Documentation

| Document | What it contains |
|---|---|
| [`documents/architecture.md`](documents/architecture.md) | Architecture diagram, repository layout and how the components connect |
| [`documents/requirements_and_success_criteria.md`](documents/requirements_and_success_criteria.md) | Requirements and the success criteria fixed before the test-set evaluation, with the results |
| [`documents/model_card.md`](documents/model_card.md) | Model card for the three final models: intended use, results, fairness, robustness, safety, privacy and environmental impact |
| [`documents/data_card.md`](documents/data_card.md) | Data card: dataset source, licence, class distribution, split sizes, preprocessing and known limitations |
| [`notebooks/eda.ipynb`](notebooks/eda.ipynb) | Exploratory data analysis: class counts and split shares |
| [`documents/testing.md`](documents/testing.md) | Test strategy: what is tested at which level and why |
| [`documents/experiments/`](documents/experiments/) | One write-up per experiment, named by Linear issue, with results and ClearML links |
| [`documents/meetings/`](documents/meetings/) | Summaries of the team meetings |
| [`deployment/LOCAL_DEPLOYMENT.md`](deployment/LOCAL_DEPLOYMENT.md) | Detailed guide to running the app locally |
| [`app/about_models.md`](app/about_models.md) | Intended use and limitations, shown in the app's "Read more" panel |
| [`AI_USE.md`](AI_USE.md) | AI use declared change by change: each entry names the issue, the author and the files changed, and describes what the AI did |

## Codebase

| Path | Purpose |
|---|---|
| `train.py`, `evaluate.py` | Entry points for training a model from a config and evaluating a checkpoint |
| `leafapp/` | Shared library: data pipeline, models, training helpers, evaluation, ClearML tracking and ONNX inference |
| `configs/` | YAML configs for every training run (data, model and hyperparameters) |
| `app/` | Gradio web app (single image and batch prediction) |
| `scripts/` | ONNX export; uploading and downloading models and example images from ClearML; robustness evaluation; normalisation statistics; example images; timing the live app |
| `deployment/`, `render.yaml` | Models and example images pinned for deployment (`model.lock.json`, `class_examples.lock.json`), local run scripts and guide, and the Render configuration |
| `tests/`, `.github/workflows/` | Pytest suite and CI (`tests.yml`, `deploy-check.yml`) |
| `requirements.txt`, `requirements-deploy.txt`, `pyproject.toml` | Full dependencies for training and development; the smaller set the app needs (no torch); test and coverage settings |

See [`documents/architecture.md`](documents/architecture.md) for how these parts connect.

## Tools

### Technology stack

| Tool | What we use it for | Why |
|---|---|---|
| **PyTorch, torchvision** | Building and training the CNNs and ResNet18; image transforms and augmentation | Standard deep-learning library; pretrained ResNet18 weights available in torchvision |
| **Hugging Face Datasets** | Loading PlantVillage ([`DScomp380/plant_village`](https://huggingface.co/datasets/DScomp380/plant_village)) | Downloads and caches the dataset, so it never has to be stored in the repository |
| **ClearML** | Experiment tracking: training, evaluation and robustness runs with their metrics, plots and checkpoints; the published ONNX models; and the example images as a ClearML Dataset | Every run is recorded with its config and tags, so results can be compared and reproduced; shared workspace for the whole team |
| **scikit-learn, matplotlib, seaborn** | Evaluation metrics, confusion matrices and plots | Well-tested metric implementations and standard plotting |
| **ONNX, ONNX Runtime** | Exporting trained models and running them in the app | The app runs without torch, which keeps the deployment small enough for Render's free tier |
| **Gradio** | The web interface | Builds an interactive ML demo in Python with little code |
| **Render** | Hosting the live app | Free tier, deploys automatically from `main` |
| **GitHub Actions** | CI: runs the tests and the deployment check on every push | Catches broken code before it is merged |
| **pytest, pytest-cov** | Unit, integration and end-to-end tests with coverage | See [`documents/testing.md`](documents/testing.md) |
| **PyYAML** | Reading the experiment configs in `configs/` | Every run is defined by a config file, so no hyperparameters are hardcoded |

### Collaboration tools

| Tool | What we use it for | Why | How to view |
|---|---|---|---|
| **GitHub** | Code, pull requests and reviews; every PR needs two approvals (CODEOWNERS) | Keeps `main` and `dev` stable and every change reviewed | This repository |
| **Linear** | Issue tracking, development cycles and the project kanban; synced with GitHub issues | Easy to use, free tier, integrates with GitHub and Slack | Invite link only (no public read-only access); ask a team member |
| **Slack** | Asynchronous team communication in dedicated channels | Free, integrates with Linear, keeps discussions organised | N/A |
| **Discord** | Online meetings and screen sharing | Free and familiar to the whole team | N/A |
| **CodeRabbit** | AI code review on every PR | Catches bugs early and summarises PRs before human review | Comments on each PR |
| **LLMs (Claude, Gemini, ChatGPT)** | Code suggestions, reviews and brainstorming | Speeds up development; all use is declared in [`AI_USE.md`](AI_USE.md) | N/A |

## Setup

Requires Python 3.12. Clone the repository:

```bash
git clone https://github.com/Eclayeser/Plant-Diseases_Image-Classification_CNN.git
cd Plant-Diseases_Image-Classification_CNN
```

If you have the submission zip, skip the clone: open a terminal in the `github-folder/` folder instead, and run every command below from there.

The tests run without any accounts. Training, evaluation and running the app need ClearML credentials (see [Running ClearML](#running-clearml)), and training and evaluation download PlantVillage from Hugging Face on first use.

Create and activate a virtual environment, then install the dependencies:

```powershell
# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

```bash
# Mac / Linux
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Running ClearML

Every training and evaluation run is recorded as a task in ClearML: metrics for each epoch, the best and final checkpoints, plots and reports. The team shares one account; tasks are in Pumpkin Jr's workspace, in the `Plant-Disease-Image-Classification` project, which is created automatically on the first run.

### Setting up

`clearml` is installed with `requirements.txt`.

Create your own credentials in Pumpkin Jr's workspace: first switch to it (profile icon > under Switch to workspace, select Pumpkin Jr's workspace), then go to profile icon > Settings > Workspace > Create new credentials. Then run:

```bash
clearml-init
```
and paste the API credentials from the ClearML WebUI. If you have run it before, edit `access_key` and `secret_key` in `~/clearml.conf` (Windows: `C:\Users\<username>\clearml.conf`) instead.

### Tags

Every task is tagged automatically, so the ClearML task list can be filtered to find a run quickly (click the filter icon in the **Tags** column):

| Tag | Added to | Use it to find |
|---|---|---|
| `@run-type:<type>` | all tasks | e.g. `@run-type:production` for the final runs |
| `@issue:<id>` | tasks run with `--issue-id` | all runs for one Linear issue |
| `@model:<model type>` | all tasks | runs of one architecture, e.g. `@model:ResNet18` |
| `@responsible:<name>` | all tasks | runs by one team member |
| `@config-name:<config name>` | training tasks | runs of one config file |
| `@task-type:evaluate.py`, `@split:<split>` | evaluation tasks | evaluations, e.g. `@split:test` for the test-set results |

## Training the model

```bash
python train.py --config configs/prototype.yaml --responsible "<your name>"
```

- All settings (data, model, hyperparameters, `seed`) come from the config file. `configs/prototype.yaml` is a short 5-epoch run, and it is also the default if `--config` is left out.
- `--responsible` must be one of the team members or a marker (the accepted names are listed in `NAMES` in `leafapp/tracking.py`). `--issue-id` (optional) links the run to a Linear issue.
- `--run-type` (default `debugging`) describes the purpose of the run and is saved as the `@run-type:<type>` tag in ClearML, so runs can be filtered by it:

| Run type | When to use it |
|---|---|
| `debugging` | Making the code or pipeline work. The metrics don't matter, only that nothing crashes. |
| `exploring` | Trying something new (a model, loss or augmentation) and looking at the metrics for a rough idea of whether it works. |
| `comparison` | Measuring performance in a controlled way: tuning hyperparameters, or comparing models with the same seed, data fraction and epochs. |
| `production` | The final run with the chosen model and settings. |

- `--save-interval` (default 5) sets how often a checkpoint is saved. The best (lowest validation loss) and final checkpoints are always saved to `outputs/models/` and uploaded to ClearML.
- Useful config options: `normalize` (`false`, `imagenet` or `plant_village`), `augment` (on by default), `patience` and `min_delta` for early stopping, `optimizer` (`AdamW` by default).
- To reproduce the PlantVillage normalisation statistics, run `python -m scripts.compute_norm_stats` from the repository root.
- Same-seed runs gave identical results in our GPU tests (`cudnn.deterministic` is on), but results may differ across hardware and PyTorch/CUDA versions.

## Evaluate a trained model

### From a local checkpoint
```bash
python evaluate.py --checkpoint outputs/models/basiccnn_20261105-184800_a3f9c1.pt --responsible "<your name>"
python evaluate.py --checkpoint outputs/models/basiccnn_20261105-184800_a3f9c1.pt --responsible "<your name>" --split test --run-type comparison --issue-id <issue id>
```
Replace the filename with your own checkpoint from `outputs/models/`. `--responsible`, `--run-type` and `--issue-id` work the same as for training (see [Training the model](#training-the-model)).

### From a ClearML training task
```bash
python evaluate.py --task-id <training task ID> --responsible "<your name>"
python evaluate.py --task-id <training task ID> --artifact final_checkpoint --responsible "<your name>"
```
- The checkpoint is downloaded from the training task's artifacts. Copy the task ID from the task's info panel in the ClearML WebUI.
- `--artifact` chooses which checkpoint to download: `best_checkpoint` (default, lowest validation loss) or `final_checkpoint`. It only works together with `--task-id`.
- Give either `--checkpoint` or `--task-id`, not both.
- Needs ClearML online, so it won't work in offline mode.

### What it produces
- Each evaluation is its own ClearML task, tagged `@task-type:evaluate.py` and `@split:<split>`. It logs the final metrics (Scalars → Summary), the confusion matrix, the misclassified-images grid and the training curve (Debug Samples), and the report (Artifacts).
- The report and diagrams are also saved locally to `outputs/eval_reports/` and `outputs/diagrams/`.
- `--split` is `validation` by default, so the test set isn't used by accident while you're still choosing between models.

### Robustness to corrupted photos

```bash
python -m scripts.evaluate_robustness --task-id <training task ID> --responsible "<your name>"
```
Evaluates the model on copies of the validation split (or `--split test`) under darkening, rotation, blur, noise and JPEG compression, each at three levels of severity. Each run is its own ClearML task, with the results attached as a CSV. `--limit <N>` uses only the first N images, for a quick check.

## Running the tests

```bash
python -m pytest tests/
python -m pytest tests/ --cov --cov-report=term-missing   # also shows line coverage of leafapp/, app/, scripts/, train.py and evaluate.py
```

See [`documents/testing.md`](documents/testing.md) for what is tested at each level and why.

## Deployment

There are two ways to run the app. Both serve `app/app.py` with the same ONNX
models, pinned in `deployment/model.lock.json`, and the same example images,
pinned in `deployment/class_examples.lock.json`. Both are downloaded from
ClearML. Both need ClearML credentials (see [Running ClearML](#running-clearml)).

### Option 1: Local

Runs the app on your machine at http://localhost:8080.

```powershell
# Windows (PowerShell)
.\deployment\setup_and_run.ps1   # first run: creates .venv and installs requirements-deploy.txt
.\deployment\run_local.ps1       # later runs
```

```bash
# Mac / Linux
bash deployment/setup_and_run.sh
bash deployment/run_local.sh
```

Each run downloads the pinned models and example images, then starts the app. For more detail, see
the [Local Deployment Guide](deployment/LOCAL_DEPLOYMENT.md).

### Option 2: Cloud on Render 

Live at: https://plant-disease-classifier-4r08.onrender.com

- A merge to `main` redeploys the app once the `tests` and `deploy-check`
  workflows pass, but only if it changes files outside the build filter in
  `render.yaml`. Merges that only change Markdown files, `documents/`,
  `configs/` or `tests/` don't redeploy.
- Render installs `requirements-deploy.txt` (no torch), downloads the pinned
  models and example images and runs `python -m app.app`. The configuration is in `render.yaml`.
- If a build fails, the previous version stays live.
- On the free tier, the app sleeps after 15 minutes without visitors, and the
  first visit after that takes about a minute.
- Only the selected model is kept in memory, because of the free tier's memory limit. Switching models reloads it, so the first prediction after a switch is slower.
- To time the live app and send it the largest inputs it accepts, open it in a browser so that it is awake and run `python -m scripts.time_deployed_app`. The script uses random photos from the test set.

### Changing the deployed model

1. Export a training task's `best_checkpoint` to a preview folder and try it locally:
   ```bash
   python -m scripts.export_onnx --task-id <training task ID> --out deployment/model/local-preview
   python -m app.app --model-dir deployment/model/local-preview
   ```
2. Upload it to the ClearML Models tab:
   ```bash
   python -m scripts.export_onnx --task-id <training task ID> --out deployment/model/local-preview --upload --responsible "<your name>"
   ```
3. Put the printed model ID in the matching entry of `deployment/model.lock.json`. The first entry in the list is the default model.
4. Download all pinned models and check the app:
   ```bash
   python -m scripts.fetch_models_from_clearml
   python -m app.app
   ```
5. Open a PR and merge it to `main`.

Each model is downloaded to `deployment/model/<model_id>/`, so changing the order in the lock file only changes the default, not which files are loaded.

To roll back, restore the previous `model.lock.json` from the git history and merge it to `main`.

### Deployed models

The app lets users choose between the three final models, which are pinned in [`deployment/model.lock.json`](deployment/model.lock.json):

| Model | ClearML model ID | Default in the app |
|---|---|---|
| Wider+Deeper CNN (seed 45) | `e10c56f879504f13837d47965be973f3` | Yes |
| ResNet18, transfer learning (seed 44) | `b42092f277924c0a83afebe689dfdb5f` | |
| Wider CNN (seed 44) | `3fd958c7abcf45af8a420609d8862d94` | |
