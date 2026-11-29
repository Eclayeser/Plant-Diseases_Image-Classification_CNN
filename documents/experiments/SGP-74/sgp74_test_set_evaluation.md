# SGP-74: Test-Set Evaluation and Robustness

## Why
All earlier experiments and the final model choices (SGP-81, SGP-69) were made on the validation set. This ticket measures how the three published models perform on photos that played no part in training or selection, checks them against the success criteria fixed in advance in `documents/requirements_and_success_criteria.md` (SGP-89), and measures how robust they are to degraded photos.

## Setup
| Model | Training task | Seed (sets the split) | Source |
|---|---|---:|---|
| Wider+Deeper CNN | `f7139668aca54192892ad23dbe6c5b87` | 45 | SGP-81 |
| Wider CNN | `6c0a69e2d95f4a839db41b10a401ac7b` | 44 | SGP-81 |
| ResNet18 (transfer learning) | `23edd3eb3f8e436aacbeeef0bbc1775c` | 44 | SGP-69 |

Each model was evaluated on the held-out test split of its own seed (15% of PlantVillage, 8,318 photos, same class proportions as the full data set), from its `best_checkpoint`:
- **Standard evaluation:** `evaluate.py --split test`: top-k accuracy, per-class precision and recall, confusion matrix, most confused pairs and misclassified images (SGP-48).
- **Robustness:** `scripts/evaluate_robustness.py --split test`: the same test photos under 5 corruptions at 3 severities each.

All runs are tagged `production` / `@split:test` / `SGP-74`.

## Results against the success criteria
| Criterion | Threshold | Wider+Deeper | Wider | ResNet18 |
|---|---|---:|---:|---:|
| F1: top-1 accuracy | ≥ 95% | 97.31% ✓ | 96.73% ✓ | 98.82% ✓ |
| F2: test minus validation top-1 | ≥ −1.5 pts | +0.09 pts ✓ | −0.01 pts ✓ | −0.27 pts ✓ |
| F3: top-5 accuracy | ≥ 99% | 99.88% ✓ | 99.88% ✓ | 99.98% ✓ |
| F4: recall of `Background_without_leaves` | ≥ 90% | 94% ✓ | 97% ✓ | 99% ✓ |
| N1: macro recall | ≥ 90% | 96.36% ✓ | 95.07% ✓ | 98.48% ✓ |
| N2: mean precision of the 12 healthy classes | ≥ 90% | 98.9% ✓ | 97.5% ✓ | 98.3% ✓ |

All three models meet every model criterion. F4 and N2 are computed from the per-class table of the evaluation report, which is rounded to 2 decimal places; the margins are large enough that the rounding does not affect the outcome.

### Full test metrics
| Model | Top-1 | Top-3 | Top-5 | Macro precision | Macro recall | Macro F1 | ClearML |
|---|---:|---:|---:|---:|---:|---:|---|
| Wider+Deeper (s45) | 0.9731 | 0.9980 | 0.9988 | 0.969 | 0.964 | 0.966 | [task](https://app.clear.ml/projects/93fd565121f041b38b7914098b4df984/tasks/fd3b5af3708c494eac3fb6bdb0b6ebf6/output/log) |
| Wider (s44) | 0.9673 | 0.9964 | 0.9988 | 0.963 | 0.951 | 0.955 | [task](https://app.clear.ml/projects/93fd565121f041b38b7914098b4df984/tasks/72b0cd0cb1a14063b55c334a7d5dab6d/output/log) |
| ResNet18 (s44) | 0.9882 | 0.9992 | 0.9998 | 0.982 | 0.985 | 0.983 | [task](https://app.clear.ml/projects/93fd565121f041b38b7914098b4df984/tasks/1fd72f49597243e9aa2413a4baea5b0e/output/log) |

### Classes with test recall below 90% (N1)
| Model | Classes (recall, test photos) |
|---|---|
| Wider+Deeper | Corn Cercospora/Gray leaf spot (81%, 77), Tomato Septoria leaf spot (88%, 266), Tomato Early blight (89%, 150) |
| Wider | Potato healthy (65%, 23), Corn Cercospora/Gray leaf spot (78%, 77), Apple scab (85%, 94), Tomato Early blight (85%, 150), Tomato Leaf Mold (88%, 143) |
| ResNet18 | none (lowest: Tomato Late blight, 93%) |

These classes are to be named in the model card, as N1 requires. Potato healthy has only 23 test photos, so one error changes its recall by 4.3 points.

### Most confused pairs (true → predicted, count)
| Wider+Deeper | Wider | ResNet18 |
|---|---|---|
| Corn Cercospora → Corn Northern Leaf Blight: 15 | Corn Cercospora → Corn Northern Leaf Blight: 16 | Tomato Target Spot → Tomato Spider mites: 8 |
| Tomato Septoria → Tomato Leaf Mold: 13 | Tomato Early blight → Tomato Late blight: 9 | Tomato Late blight → Potato Late blight: 8 |
| Tomato Early blight → Tomato Late blight: 11 | Tomato Late blight → Tomato Early blight: 8 | Apple healthy → Apple scab: 5 |

## Robustness under image corruptions
PlantVillage photos are taken in controlled conditions, so the test set alone only measures performance on clean photos. To estimate how the models cope with poorer photos, each corruption was applied to the test images after resizing and before normalisation, at three severities:

| Corruption | Severity 1 / 2 / 3 | Within training augmentation? |
|---|---|---|
| Brightness (darker) | × 0.7 / 0.5 / 0.3 | partly (training: about ±20%) |
| Rotation | 15° / 30° / 45° | 15° only |
| Gaussian blur | σ = 1 / 2 / 3 | no |
| Gaussian noise | std 0.05 / 0.1 / 0.2 | no |
| JPEG compression | quality 30 / 15 / 5 | no |

![One test image under every corruption and severity](corruption_examples.png)

### Accuracy drop from clean (percentage points)
| Corruption | Severity | Wider+Deeper | Wider | ResNet18 |
|---|---|---:|---:|---:|
| Clean accuracy | | 97.3% | 96.7% | 98.8% |
| Brightness | 1 / 2 / 3 | 3.9 / 35.9 / 75.0 | 2.4 / 24.3 / 80.9 | 1.3 / 7.9 / 50.7 |
| Rotation | 1 / 2 / 3 | 0.9 / 9.1 / 25.9 | 1.5 / 14.5 / 34.5 | 0.7 / 9.9 / 29.7 |
| Blur | 1 / 2 / 3 | 6.5 / 22.5 / 34.1 | 9.8 / 30.6 / 41.9 | 6.7 / 23.4 / 37.9 |
| Noise | 1 / 2 / 3 | 6.4 / 54.9 / 90.1 | 10.3 / 71.7 / 92.7 | 19.6 / 88.3 / 96.7 |
| JPEG | 1 / 2 / 3 | 4.6 / 13.1 / 57.9 | 4.8 / 12.5 / 54.6 | 2.7 / 13.2 / 75.8 |

Full results (accuracy, top-5 and macro F1 for every setting) are in the robustness tasks: [Wider+Deeper](https://app.clear.ml/projects/93fd565121f041b38b7914098b4df984/tasks/a050832b25c8468e861e1bcba6938a51/scalars), [Wider](https://app.clear.ml/projects/93fd565121f041b38b7914098b4df984/tasks/b78f407ad4dc45999e199277ea7d7b3e/scalars), [ResNet18](https://app.clear.ml/projects/93fd565121f041b38b7914098b4df984/tasks/8cd0fed9c3054be7bb66ab71e52a3c8a/scalars). Each task's Scalars tab plots accuracy against severity, one line per corruption, and the full CSV is attached as the `robustness_results` artifact.

## Observations
- **Test results match validation.** Test top-1 accuracy is within 0.3 points of validation accuracy for all three models, inside the run-to-run noise estimated in the requirements document (about 0.5 points), so the model choices made on the validation set hold on unseen photos.
- **The right answer is almost always in the top 5** (99.88% to 99.98%), which is what the app shows.
- **ResNet18 is the most accurate model** (98.82%, every class above 90% recall). Among the CNNs trained from scratch, Wider+Deeper is better than Wider (97.31% vs 96.73%) and has fewer weak classes (3 vs 5).
- **The weak classes and confusions are shared.** Corn Cercospora/Gray leaf spot is confused with Northern Leaf Blight by all models, and Tomato Early and Late blight are confused with each other. These are visually similar diseases on the same crop. Tomato Late blight is also predicted as Potato Late blight, which is caused by the same pathogen (*Phytophthora infestans*).
- **Corruptions within the training augmentation cost little.** A 15° rotation costs at most 1.5 points for every model, as the requirements document predicted.
- **Corruptions absent from training cost the most.** Noise is the most damaging: at severity 2 the CNNs fall to 42% and 25%, and ResNet18 to 11%. Blur removes the fine lesion detail the models rely on (see the figure).
- **The most accurate model is not the most robust.** ResNet18 loses 19.6 points at the mildest noise level, against 6.4 for Wider+Deeper, but it is much more robust to darkening (7.9 points lost at severity 2, against 35.9). A possible explanation is that ImageNet pretraining exposed it to a wide range of lighting but not to pixel noise; this was not tested.
- **Depth also helps robustness.** Wider+Deeper loses less than Wider under blur, noise and rotation at every severity.
- **Top-5 holds up better than top-1** for mild corruptions: at severity 1 it stays at 98% or above for every model and corruption except ResNet18 with noise (94.7%).
- **Severity 3 of noise, JPEG and brightness removes most of the image** (see the figure), so the near-random accuracy there reflects the input, not only the models.

## Limitations
- Each model was tested on the test split of its own seed, so the three test sets are not identical; differences below about 0.5 points may be due to chance.
- The corruptions are synthetic. They approximate poor photos but not the main gap between PlantVillage and field photos (busy backgrounds, several leaves, different lighting conditions), which this evaluation does not measure.
- The noise corruption uses the same random pattern for every image (fixed seed), which keeps results reproducible but is less varied than real sensor noise.
- Rotation fills the corners with black, so it also changes the background slightly.
- Per-class values (used for F4 and N2) are rounded to 2 decimal places in the evaluation report.

## Reproducing
```bash
python evaluate.py --task-id <training task id> --split test --responsible "<your name>" --run-type production --issue-id SGP-74
python -m scripts.evaluate_robustness --task-id <training task id> --split test --responsible "<your name>" --run-type production --issue-id SGP-74
python -m scripts.save_corruption_examples
```