# AI use statement

We used Claude, Claude Code, ChatGPT, Codex and CodeRabbit while developing our plant disease classifier. The type of assistance varied by task. We used AI to help us understand PyTorch and Gradio, review code, debug training and deployment, write tests, and draft documentation from our experiment results. We recorded how we used each tool and estimated how much of the resulting code or text it generated in `AI_USE.md`.

## Where we used AI most

We compared our estimates for test code, experiment write-ups and the user interface. Of those three areas, we attributed the largest share to AI when we wrote tests. In some cases, we chose what to test, used AI to write the test code, then ran the tests and checked the results ourselves.

| Area | Number of estimates | Average share we attributed to AI |
|---|---:|---:|
| Test code in entries covering tests only | 24 | 63% |
| Experiment write-ups | 15 | 48% |
| Entries covering only code in `app/app.py` | 4 | 24% |

We gave each estimate equal weight and counted the repeated SGP-12 test entry once. We excluded SGP-88 from the UI average because its estimate combined code and text for the About panel. The averages describe individual tasks. For the file estimates below, we used Git history to weight each task by the number of lines that remained.

## How much code we attributed to AI in each file

We matched the entries in our AI use log, `AI_USE.md`, to the files on `dev`. We counted each surviving nonblank line once, including comments and docstrings. For the notebook, we counted only nonblank lines in code cells. We used Git history to trace lines through renames and moves where we could identify their origin. This gives us an estimate of the code present at that point.

For each contribution, we multiplied its surviving line count by its logged AI percentage. We added those products and divided by the total lines in the file. When an entry gave one percentage for several files, we used it as an estimate for each file’s share of that change. This assumption matters most for small files, including package files containing a single docstring.

Whenever we used AI on the project, we recorded it in `AI_USE.md`. We therefore counted lines with no corresponding log entry as 0% AI-generated. If an entry described AI assistance but gave no percentage for a particular change, we also assigned those lines 0% for the calculation. The coverage column shows how many lines we could match to an estimate. A range means a contributor gave a bound such as “less than 25%”. We rounded the file estimates to one decimal place. In the last column, `31 (15 × 100%)` means we matched 15 lines to SGP-31 at its reported 100%.

The tables cover code and configuration files and the README. AI help with other documentation, such as the model card and the experiment write-ups, is declared change by change in `AI_USE.md`.

<details>
<summary>Training, evaluation, models and notebook</summary>

SGP-7 identified `load_subset()` as generated and described the other data-loading functions as largely adapted from our notebook. For SGP-22, we recorded that Claude supplied the `min_delta` comparison in `EarlyStopping.step()`. For SGP-70, we used Claude to debug the class-share comparison cell in the EDA notebook. We used the percentages recorded for those contributions. For SGP-14, the 50% estimate covered our initial CNN implementation and tests. We also logged Codex’s help with the later `make_block()` refactor and its regression test. That entry gave no separate percentage for those changes, so they contributed 0% to the calculation.

| File | Lines covered / total | Estimated AI share of file | SGP ticket (lines × logged share) |
|---|---:|---:|---|
| `evaluate.py` | 212/236 | 41% | 10 (2 × 30%), 12 (2 × 0%), 12 (41 × 5%), 13 (1 × 50%), 20 (5 × 35%), 33 (29 × 35%), 35 (1 × 40%), 48 (18 × 60%), 65 (24 × 60%), 66 (4 × 40%), 96 (2 × 30%), 97 (83 × 65%) |
| `leafapp/__init__.py` | 1/1 | 40% | 66 (1 × 40%) |
| `leafapp/checkpoints.py` | 24/33 | 31.4% | 10 (21 × 45%), 26 (1 × 10%), 66 (2 × 40%) |
| `leafapp/config.py` | 37/44 | 41.9% | 10 (7 × 75%), 54 (27 × 40%), 102 (1 × 100%), 107 (2 × 70%) |
| `leafapp/corruptions.py` | 64/64 | 65% | 74 (64 × 65%) |
| `leafapp/data.py` | 122/140 | 53.7% | 7 (74 × 50%), 13 (4 × 50%), 31 (11 × 100%), 35 (6 × 70%), 53 (8 × 100%), 56 (13 × 70%), 66 (1 × 40%), 107 (5 × 70%) |
| `leafapp/early_stopping.py` | 32/32 | 1.2%–25.5% | 22 (31 × <25%), 66 (1 × 40%) |
| `leafapp/eval_functions.py` | 172/205 | 20.6% | 10 (5 × 30%), 12 (112 × 10%), 48 (40 × 50%), 66 (9 × 40%), 102 (6 × 100%) |
| `leafapp/eval_plots.py` | 114/128 | 30.1% | 12 (53 × 10%), 48 (23 × 50%), 65 (7 × 60%), 66 (13 × 40%), 74 (15 × 65%), 94 (1 × 90%), 102 (1 × 100%), 107 (1 × 70%) |
| `leafapp/labels.py` | 4/4 | 45%–51.2% | 48 (1 × <25%), 49 (2 × 70%), 66 (1 × 40%) |
| `leafapp/model_constructor.py` | 24/34 | 36.8% | 13 (1 × 50%), 23 (2 × 0%), 26 (1 × 10%), 56 (13 × 70%), 66 (7 × 40%) |
| `leafapp/models/__init__.py` | 1/1 | 40% | 66 (1 × 40%) |
| `leafapp/models/cnn.py` | 39/68 | 18.1%–23.6% | 6 (15 × <25%), 51 (11 × 10%), 56 (3 × 70%), 66 (1 × 40%), 102 (8 × 100%), 107 (1 × 70%) |
| `leafapp/models/regularised_cnn.py` | 14/34 | 23.8%–24.6% | 6 (1 × <25%), 14 (5 × 50%), 51 (1 × 10%), 56 (2 × 70%), 66 (1 × 40%), 102 (3 × 100%), 107 (1 × 70%) |
| `leafapp/models/resnet.py` | 20/20 | 26.5% | 13 (10 × 25%), 26 (7 × 10%), 66 (1 × 40%), 102 (1 × 100%), 107 (1 × 70%) |
| `leafapp/optimizer_constructor.py` | 19/21 | 44.8% | 27 (18 × 50%), 66 (1 × 40%) |
| `leafapp/predict.py` | 84/84 | 56.7% | 17 (2 × 5%), 49 (49 × 70%), 54 (32 × 40%), 66 (1 × 40%) |
| `leafapp/tracking.py` | 301/337 | 33.7% | 3 (40 × 40%), 29 (32 × 40%), 33 (30 × 40%), 35 (6 × 40%), 35 (8 × 70%), 49 (47 × 10%), 59 (115 × 45%), 66 (14 × 40%), 96 (9 × 30%) |
| `notebooks/eda.ipynb` | 78/78 | 15% | 70 (78 × 15%) |
| `train.py` | 389/408 | 48.3% | 3 (12 × 30%), 10 (29 × 30%), 12 (29 × 0%), 16 (2 × 0%), 19 (9 × 30%), 22 (2 × 75%), 29 (48 × 30%), 35 (4 × 40%), 35 (29 × 70%), 56 (19 × 70%), 65 (13 × 60%), 66 (7 × 40%), 96 (2 × 30%), 97 (184 × 65%) |

</details>

<details>
<summary>Application, deployment and scripts</summary>

For `scripts/compute_norm_stats.py`, 15 of its 27 lines came from the original generated script. We matched nine lines to SGP-56 at 70%, one to SGP-66 at 40% and two to SGP-107 at 70%. Together these give `(15 × 1.00 + 9 × 0.70 + 1 × 0.40 + 2 × 0.70) / 27`, or approximately **85.6%**. For the UI, we traced `LeafImage` to SGP-88 and the extracted About-panel styles to the same ticket’s UI entry.

We estimated 0% generated content for `.gitignore` and `requirements.txt`. SGP-25 recorded 10% across five files and described using ChatGPT to understand coverage settings and GitHub Actions. We attributed none of that shared percentage to the ignore patterns or dependency list.

| File | Lines covered / total | Estimated AI share of file | SGP ticket (lines × logged share) |
|---|---:|---:|---|
| `.github/workflows/deploy-check.yml` | 63/82 | 39.3% | 49 (35 × 60%), 54 (22 × 40%), 87 (6 × 40%) |
| `.github/workflows/tests.yml` | 17/19 | 64.2% | 9 (16 × 70%), 104 (1 × 100%) |
| `.gitignore` | 3/15 | 0% | 25 (3 lines, see note above) |
| `app/app.py` | 376/390 | 45.7% | 4 (4 × 25%), 48 (1 × <25%), 49 (1 × 10%), 49 (3 × 70%), 54 (100 × 40%), 55 (15 × 40%), 64 (1 × 0%), 66 (1 × 40%), 71 (51 × 30%), 87 (128 × 40%), 88 (7 × 50%), 99 (10 × 60%), 102 (32 × 100%), 103 (15 × 100%), 104 (2 × 100%), 107 (5 × 70%) |
| `app/components.py` | 45/48 | 60% | 54 (9 × 40%), 66 (1 × 40%), 87 (16 × 40%), 88 (11 × 100%), 102 (6 × 100%), 107 (2 × 70%) |
| `app/style.css` | 7/8 | 43.8% | 88 (7 × 50%) |
| `deployment/class_examples.lock.json` | 0/3 | 0% | — |
| `deployment/model.lock.json` | 16/16 | 42.5% | 49 (2 × 60%), 54 (14 × 40%) |
| `deployment/run_local.ps1` | 17/24 | 41.7% | 5 (13 × 60%), 49 (3 × 60%), 54 (1 × 40%) |
| `deployment/run_local.sh` | 18/24 | 44.2% | 5 (15 × 60%), 49 (2 × 60%), 54 (1 × 40%) |
| `deployment/setup_and_run.ps1` | 26/27 | 58.1% | 5 (23 × 60%), 49 (2 × 60%), 56 (1 × 70%) |
| `deployment/setup_and_run.sh` | 30/31 | 59.4% | 5 (22 × 60%), 49 (4 × 60%), 56 (4 × 70%) |
| `pyproject.toml` | 10/11 | 61.8% | 25 (3 × 10%), 94 (5 × 90%), 104 (2 × 100%) |
| `README.md` | 185/219 | 31.2% | 8 (2 × 0%), 12 (2 × 0%), 20 (3 × 70%), 25 (2 × 10%), 33 (12 × 85%), 49 (22 × 20%), 62 (120 × 40%), 79 (18 × 0%), 83 (2 × 70%), 104 (1 × 100%), 105 (1 × 100%) |
| `render.yaml` | 32/32 | 59.4% | 49 (31 × 60%), 54 (1 × 40%) |
| `requirements-deploy.txt` | 6/6 | 60% | 49 (6 × 60%) |
| `requirements.txt` | 1/12 | 0% | 25 (1 line, see note above) |
| `scripts/compute_norm_stats.py` | 27/27 | 85.6% | 31 (15 × 100%), 56 (9 × 70%), 66 (1 × 40%), 107 (2 × 70%) |
| `scripts/evaluate_robustness.py` | 112/112 | 64.4% | 74 (110 × 65%), 96 (2 × 30%) |
| `scripts/export_onnx.py` | 127/150 | 10.7% | 35 (1 × 40%), 49 (114 × 10%), 66 (6 × 40%), 96 (6 × 30%) |
| `scripts/fetch_class_examples_from_clearml.py` | 17/17 | 30% | 72 (17 × 30%) |
| `scripts/fetch_models_from_clearml.py` | 37/37 | 38.4% | 49 (7 × 10%), 49 (5 × 70%), 54 (25 × 40%) |
| `scripts/save_corruption_examples.py` | 15/15 | 69.7% | 74 (13 × 65%), 102 (2 × 100%) |
| `scripts/save_example_images.py` | 54/54 | 29.4% | 64 (23 × 10%), 66 (1 × 40%), 72 (24 × 30%), 102 (6 × 100%) |
| `scripts/time_deployed_app.py` | 128/128 | 100% | 105 (128 × 100%) |
| `scripts/upload_class_examples.py` | 23/23 | 30% | 72 (23 × 30%) |

</details>

<details>
<summary>Automated tests</summary>

We followed the tests when they moved under `tests/test_leafapp/` and `tests/test_scripts/`. We counted the duplicate SGP-12 log entry once. For example, all 66 lines of `test_save_example_images.py` came from SGP-104, which recorded 100% AI generation. In `tests/test_app.py`, SGP-104 accounted for only 25 of 719 lines. The other tickets supplied their own estimates.

| File | Lines covered / total | Estimated AI share of file | SGP ticket (lines × logged share) |
|---|---:|---:|---|
| `tests/conftest.py` | 3/3 | 53.3% | 65 (2 × 60%), 66 (1 × 40%) |
| `tests/shared_helpers.py` | 53/53 | 83.8% | 26 (4 × 30%), 29 (1 × 70%), 30 (1 × 70%), 66 (1 × 40%), 94 (46 × 90%) |
| `tests/test_app.py` | 710/719 | 56.7% | 49 (81 × 100%), 54 (132 × 40%), 55 (6 × 10%), 64 (23 × 20%), 66 (1 × 40%), 71 (74 × 40%), 72 (23 × 40%), 87 (202 × 40%), 88 (30 × 100%), 94 (23 × 90%), 99 (34 × 60%), 103 (36 × 100%), 104 (25 × 100%), 105 (9 × 100%), 107 (11 × 70%) |
| `tests/test_end_to_end.py` | 59/59 | 68.3% | 66 (1 × 40%), 90 (41 × 60%), 94 (17 × 90%) |
| `tests/test_evaluate.py` | 93/106 | 72.4% | 33 (8 × 60%), 65 (28 × 60%), 66 (1 × 40%), 94 (13 × 90%), 104 (43 × 100%) |
| `tests/test_leafapp/test_checkpoints.py` | 28/35 | 54.3% | 10 (9 × 60%), 26 (5 × 30%), 66 (1 × 40%), 94 (13 × 90%) |
| `tests/test_leafapp/test_config.py` | 54/54 | 46.5% | 54 (46 × 40%), 66 (1 × 40%), 94 (7 × 90%) |
| `tests/test_leafapp/test_corruptions.py` | 101/101 | 68.2% | 66 (1 × 40%), 74 (90 × 65%), 104 (10 × 100%) |
| `tests/test_leafapp/test_data.py` | 185/185 | 91.3% | 7 (32 × 100%), 13 (11 × 50%), 31 (11 × 100%), 35 (2 × 70%), 56 (9 × 70%), 66 (1 × 40%), 94 (67 × 90%), 104 (52 × 100%) |
| `tests/test_leafapp/test_early_stopping.py` | 20/20 | 49.5% | 22 (19 × 50%), 66 (1 × 40%) |
| `tests/test_leafapp/test_eval_functions.py` | 161/162 | 92.8% | 12 (60 × 100%), 48 (49 × 80%), 66 (1 × 40%), 94 (3 × 90%), 104 (48 × 100%) |
| `tests/test_leafapp/test_eval_plots.py` | 56/57 | 80.3% | 48 (18 × 80%), 65 (2 × 60%), 66 (1 × 40%), 74 (7 × 65%), 94 (28 × 90%) |
| `tests/test_leafapp/test_labels.py` | 9/9 | 93.3% | 48 (8 × 100%), 66 (1 × 40%) |
| `tests/test_leafapp/test_model_constructor.py` | 24/39 | 43.6% | 51 (3 × 20%), 56 (10 × 70%), 66 (1 × 40%), 94 (10 × 90%) |
| `tests/test_leafapp/test_models.py` | 132/153 | 39.2% | 6 (7 × 25%), 13 (5 × 50%), 14 (89 × 50%), 26 (6 × 30%), 51 (18 × 20%), 66 (1 × 40%), 94 (6 × 90%) |
| `tests/test_leafapp/test_optimizer_constructor.py` | 29/29 | 59.3% | 27 (28 × 60%), 66 (1 × 40%) |
| `tests/test_leafapp/test_predict.py` | 135/135 | 84.7% | 17 (3 × 30%), 49 (101 × 100%), 54 (30 × 40%), 66 (1 × 40%) |
| `tests/test_leafapp/test_tracking.py` | 444/464 | 62.4% | 3 (32 × 70%), 28 (17 × 70%), 29 (63 × 70%), 33 (80 × 70%), 35 (16 × 70%), 59 (123 × 45%), 66 (1 × 40%), 94 (91 × 90%), 96 (21 × 30%) |
| `tests/test_scripts/test_compute_norm_stats.py` | 36/36 | 89.2% | 56 (11 × 70%), 66 (1 × 40%), 104 (24 × 100%) |
| `tests/test_scripts/test_evaluate_robustness.py` | 122/122 | 86.3% | 66 (1 × 40%), 74 (46 × 65%), 104 (75 × 100%) |
| `tests/test_scripts/test_export_onnx.py` | 133/133 | 100% | 49 (15 × 100%), 104 (118 × 100%) |
| `tests/test_scripts/test_fetch_class_examples_from_clearml.py` | 39/39 | 98.5% | 66 (1 × 40%), 72 (38 × 100%) |
| `tests/test_scripts/test_fetch_models_from_clearml.py` | 38/38 | 40% | 54 (38 × 40%) |
| `tests/test_scripts/test_save_corruption_examples.py` | 26/26 | 100% | 104 (26 × 100%) |
| `tests/test_scripts/test_save_example_images.py` | 66/66 | 100% | 104 (66 × 100%) |
| `tests/test_scripts/test_time_deployed_app.py` | 180/180 | 100% | 105 (180 × 100%) |
| `tests/test_scripts/test_upload_class_examples.py` | 25/25 | 100% | 104 (25 × 100%) |
| `tests/test_train.py` | 365/403 | 72.6% | 10 (6 × 70%), 19 (7 × 70%), 29 (102 × 70%), 30 (34 × 70%), 35 (19 × 60%), 35 (8 × 70%), 56 (9 × 70%), 65 (10 × 60%), 66 (1 × 40%), 94 (92 × 90%), 96 (2 × 30%), 104 (75 × 100%) |

</details>

<details>
<summary>Experiment configurations</summary>

We grouped seed variants only when each file had the same line count, ticket and estimate. The figures apply to each named file. We used 0% where the log recorded 0% for the configurations or explicitly said the author wrote them and used AI for the write-up. When the log gave a percentage only for the experiment write-up, we counted the configuration as 0% under the same assumption. For copied configurations, we used the author’s disclosure for creating that configuration.

| File | Lines covered / total | Estimated AI share of file | SGP ticket (lines × logged share) |
|---|---:|---:|---|
| `configs/cnn_batchnorm.yaml` | 0/14 | 0% | — |
| `configs/cnn_deeper.yaml` | 0/13 | 0% | — |
| `configs/cnn_dropout.yaml` | 0/15 | 0% | — |
| `configs/cnn_even_wider.yaml` | 0/13 | 0% | — |
| `configs/cnn_wider.yaml` | 0/13 | 0% | — |
| `configs/cnn_wider_10_epochs.yaml` | 0/13 | 0% | — |
| `configs/cnn_wider_adam.yaml` | 14/14 | 0% | 27 (14 × 0%) |
| `configs/cnn_wider_augment_early_stopping.yaml` | 0/19 | 0% | — |
| `configs/cnn_wider_avg_pooling_early_stopping.yaml` | 16/16 | 20% | 51 (16 × 20%) |
| `configs/cnn_wider_batchnorm.yaml` | 0/15 | 0% | — |
| `configs/cnn_wider_batchnorm_early_stopping.yaml` | 0/16 | 0% | — |
| `configs/cnn_wider_deeper.yaml` | 0/13 | 0% | — |
| `configs/cnn_wider_deeper_dropout_early_stopping_full_seed{42,43,44}_patience8_num_workers6.yaml` | 19/19 | 0% | 73 (19 × 0%) |
| `configs/cnn_wider_deeper_early_stopping_full_seed{42,43,44}_patience8_num_workers6.yaml` | 17/17 | 0% | 91 (17 × 0%) |
| `configs/cnn_wider_deeper_early_stopping_full_seed{45,46}_patience8_num_workers6.yaml` | 17/17 | 0% | 81 (17 × 0%) |
| `configs/cnn_wider_dropout.yaml` | 0/16 | 0% | — |
| `configs/cnn_wider_dropout_early_stopping.yaml` | 0/17 | 0% | — |
| `configs/cnn_wider_dropout_early_stopping_full_seed{42,43,44}.yaml` | 18/18 | 0% | 52 (18 × 0%) |
| `configs/cnn_wider_dropout_early_stopping_full_seed{42,43,44}_patience8.yaml` | 18/18 | 0% | 63 (18 × 0%) |
| `configs/cnn_wider_dropout_early_stopping_full_seed{42,43,44}_patience8_num_workers6.yaml` | 19/19 | 0% | 73 (19 × 0%) |
| `configs/cnn_wider_dropout_plant_village_full_dataset_early_stopping_seed{42,43,44}_augmentation_off_num_workers6.yaml` | 0/19 | 0% | — |
| `configs/cnn_wider_dropout_plant_village_full_dataset_early_stopping_seed{42,43,44}_augmentation_on_num_workers6.yaml` | 0/19 | 0% | — |
| `configs/cnn_wider_early_stopping_full_seed{42,43,44,45,46}_patience8_num_workers6.yaml` | 17/17 | 0% | 81 (17 × 0%) |
| `configs/cnn_wider_lr0003.yaml` | 14/14 | 0% | 27 (14 × 0%) |
| `configs/cnn_wider_lr003.yaml` | 14/14 | 0% | 27 (14 × 0%) |
| `configs/cnn_wider_no_augment_early_stopping.yaml` | 0/19 | 0% | — |
| `configs/cnn_wider_normalize.yaml` | 0/14 | 0% | — |
| `configs/cnn_wider_normalize_plant_village.yaml` | 0/14 | 0% | — |
| `configs/cnn_wider_normalize_plant_village_10_epochs.yaml` | 0/14 | 0% | — |
| `configs/cnn_wider_normalize_plant_village_early_stopping.yaml` | 0/15 | 0% | — |
| `configs/cnn_wider_plant_village_early_stopping_full_seed{42,43,44}.yaml` | 16/16 | 0% | 52 (16 × 0%) |
| `configs/cnn_wider_plant_village_early_stopping_full_seed{42,43,44}_patience8.yaml` | 16/16 | 0% | 63 (16 × 0%) |
| `configs/prototype.yaml` | 10/13 | 26.9% | 6 (4 × 35%), 10 (6 × 35%) |
| `configs/prototype_small_data_frac.yaml` | 0/13 | 0% | — |
| `configs/resnet18.yaml` | 13/14 | 9.3% | 13 (13 × 10%) |
| `configs/resnet18_full_patience8_num_workers6_seed{42,43,44}.yaml` | 0/16 | 0% | — |

</details>

## AI use in the final report

We used AI to help plan, draft and revise parts of the final report. In Data Preparation (about 50%), we used it to draft the first version, improve the wording and check figures against the project documentation and code. In Model and Training (about 55%), it helped us decide what to include and correct grammar. In the Conclusion (about 50%), we used it for the initial draft and grammar corrections.

We estimated about 50% AI use in Experimental Evaluation and about 50% in UI and Deployment. We wrote Project Management without AI. These percentages are the authors’ estimates of AI involvement in their own sections.

## How we checked AI-assisted work

When we built our first CNN, we used Claude to understand how to connect the convolutional blocks. We chose the layer sizes and wrote the loop that connected them. For our first Gradio interface, we followed the Week 6 notebook and the Gradio documentation, then used Claude to review our code. We tested the interface locally with our trained models.

We also checked the tests that AI wrote. For example, Claude wrote tests for our evaluation of how the classifier handled changes to an image. When the blur test failed, we checked the test image and corrected its size.

For the final production runs, we used Claude to help plan how we would select the models. We agreed on the selection rule before the runs, wrote the configurations, ran training and evaluation, and chose which models to publish. Claude used the saved results to help draft the write-up, which we reviewed and edited. For our regularisation comparison, we ran the experiments and exported the results from ClearML, then used Codex to help us interpret the results and structure the report.
