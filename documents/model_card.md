# Model card

This card describes the three image classifiers behind the Plant Disease Classification app: their intended use, how they were trained and evaluated, and where they are known to fail. It follows the format of Mitchell et al. (2019), and its later sections cover fairness, robustness, safety, security, privacy, transparency, accountability and sustainability. Results are on the validation set until the test-set evaluation is complete.

<!-- TEST: when the test results are in, change the last sentence above. -->

## Model details

| | Wider+Deeper CNN | Wider CNN | ResNet18 |
|---|---|---|---|
| Architecture | 4 blocks of 3x3 convolution, ReLU and 2x2 max pooling (32, 64, 128 and 256 channels), then one linear layer | 3 blocks of 3x3 convolution, ReLU and 2x2 max pooling (32, 64 and 128 channels), then one linear layer | torchvision ResNet18 with the last layer replaced by a 39-class layer |
| Parameters | 1,027,431 | 1,371,239 | about 11.2 million |
| Starting weights | random (trained from scratch) | random (trained from scratch) | ImageNet, then all layers fine-tuned |
| Normalisation | PlantVillage mean and standard deviation | PlantVillage mean and standard deviation | ImageNet mean and standard deviation |
| Seed | 45 | 44 | 44 |
| Best epoch (stopped at) | 11 (19) | 19 (27) | 23 (31) |
| ClearML model ID | `e10c56f879504f13837d47965be973f3` | `3fd958c7abcf45af8a420609d8862d94` | `b42092f277924c0a83afebe689dfdb5f` |
| ClearML training task | `f7139668aca54192892ad23dbe6c5b87` | `6c0a69e2d95f4a839db41b10a401ac7b` | `23edd3eb3f8e436aacbeeef0bbc1775c` |
| Write-up | [SGP-81](experiments/SGP-81/sgp81_final_production_runs.md) | [SGP-81](experiments/SGP-81/sgp81_final_production_runs.md) | [SGP-69](experiments/SGP-69/sgp69_resnet18_full_data.md) |

Training set-up shared by the three models:

| Setting | Value |
|---|---|
| Input | 128x128 RGB image |
| Optimiser | AdamW, learning rate 0.001, weight decay 0.01 |
| Batch size | 32 |
| Loss | Cross-entropy, no class weights |
| Epochs | Up to 50, early stopping with a patience of 8; the checkpoint with the lowest validation loss is kept |
| Augmentation | Training photos only: horizontal flip, rotation up to 15 degrees, brightness and saturation up to 20% |
| Model selection | Best seed of each configuration on the validation set (see the write-ups) |
| Serving | ONNX; the export checks that the outputs match PyTorch within 1e-4 |

The models were built by Group 03 (Pumpkin Jr) for the 5CCSAGAP small group project. The team members and the instructions for training and running the models are in the [README](../README.md).

## Intended use

| Aspect | Description |
|---|---|
| Purpose | A first opinion on the likely disease from a photo of a single leaf |
| Users | Growers and gardeners |
| Crops | Apple, blueberry, cherry, corn, grape, orange, peach, bell pepper, potato, raspberry, soybean, squash, strawberry, tomato |
| Best input | One leaf against a plain background in even light |
| Out of scope | A diagnosis, or a treatment decision without an agronomist or plant-health expert; other plants; diseases outside the 26 in the training data; photos unlike the training photos, such as outdoor photos or several leaves (see Robustness) |

## Data

The models were trained on PlantVillage, using the copy published on Hugging Face as `DScomp380/plant_village`: 55,447 lab photos, each of one leaf on a plain background. There are 39 classes (26 diseases, 12 types of healthy leaf and one class for photos without a leaf) across 14 crops, and class sizes range from 152 photos (Potato healthy) to about 5,500 (Orange Huanglongbing). For each seed the data is split 70/15/15 into 38,812 training, 8,317 validation and 8,318 test photos, stratified so that every split keeps the class proportions.

Share of photos by crop, taken from the validation split:

| Crop | Classes | What the classes cover | Share of photos |
|---|---|---|---|
| Apple | 4 | 3 diseases and healthy | 5.7% |
| Blueberry | 1 | healthy only | 2.7% |
| Cherry | 2 | 1 disease and healthy | 3.4% |
| Corn | 4 | 3 diseases and healthy | 7.0% |
| Grape | 4 | 3 diseases and healthy | 7.3% |
| Orange | 1 | one disease, no healthy class | 9.9% |
| Peach | 2 | 1 disease and healthy | 4.8% |
| Bell pepper | 2 | 1 disease and healthy | 4.5% |
| Potato | 3 | 2 diseases and healthy | 3.9% |
| Raspberry | 1 | healthy only | 0.7% |
| Soybean | 1 | healthy only | 9.2% |
| Squash | 1 | one disease, no healthy class | 3.3% |
| Strawberry | 2 | 1 disease and healthy | 2.8% |
| Tomato | 10 | 9 diseases and healthy | 32.7% |
| No leaf (background) | 1 | | 2.1% |

<!-- UPDATE: once the data card is merged, link it here and cut this section down to the paragraph above. -->

## Results

Validation split of each model's own seed (8,317 photos):

| Model | Top-1 accuracy | Top-5 accuracy | Macro precision | Macro recall | Macro F1 |
|---|---|---|---|---|---|
| Wider+Deeper CNN (seed 45) | 97.22% | 99.90% | 97.0% | 95.8% | 96.3% |
| Wider CNN (seed 44) | 96.74% | 99.92% | 96.4% | 95.1% | 95.7% |
| ResNet18, transfer learning (seed 44) | 99.09% | 99.99% | 98.9% | 98.7% | 98.8% |

Test split of each model's own seed (8,318 photos), to be added after the test-set evaluation:

| Model | Top-1 accuracy | Top-5 accuracy | Macro precision | Macro recall | Macro F1 |
|---|---|---|---|---|---|
| Wider+Deeper CNN (seed 45) | | | | | |
| Wider CNN (seed 44) | | | | | |
| ResNet18, transfer learning (seed 44) | | | | | |

<!-- TEST: fill the table above and add one sentence saying which criteria were met. -->

Top-1 accuracy is the share of photos whose first label is correct, and top-5 accuracy is the share for which the correct class is among the five shown. Macro figures average over the classes, so every class counts the same whatever its size. The thresholds for these metrics are set in the [requirements and success criteria](requirements_and_success_criteria.md), which were fixed before the test-set evaluation. ResNet18 scores highest, but it started from ImageNet weights and has about 11.2 million parameters, against 1.0 and 1.4 million for the two CNNs trained from scratch.

Recall per class on the validation split:

| Class | Photos | Wider+Deeper CNN | Wider CNN | ResNet18 |
|---|---|---|---|---|
| Apple - Apple scab | 95 | 92% | 88% | 99% |
| Apple - Black rot | 93 | 99% | 99% | 98% |
| Apple - Cedar apple rust | 41 | 90% | 98% | 100% |
| Apple - healthy | 246 | 97% | 94% | 98% |
| Blueberry - healthy | 225 | 99% | 100% | 100% |
| Cherry - Powdery mildew | 158 | 99% | 99% | 100% |
| Cherry - healthy | 128 | 100% | 98% | 100% |
| Corn - Cercospora leaf spot Gray leaf spot | 77 | 84% | 82% | 92% |
| Corn - Common rust | 179 | 95% | 99% | 99% |
| Corn - Northern Leaf Blight | 148 | 95% | 97% | 99% |
| Corn - healthy | 175 | 99% | 99% | 100% |
| Grape - Black rot | 177 | 97% | 99% | 98% |
| Grape - Esca (Black Measles) | 208 | 95% | 96% | 100% |
| Grape - Leaf blight (Isariopsis Leaf Spot) | 162 | 99% | 100% | 99% |
| Grape - healthy | 64 | 98% | 92% | 100% |
| Orange - Haunglongbing (Citrus greening) | 826 | 99% | 100% | 100% |
| Peach - Bacterial spot | 344 | 98% | 97% | 100% |
| Peach - healthy | 54 | 94% | 96% | 98% |
| Pepper, bell - Bacterial spot | 150 | 96% | 95% | 100% |
| Pepper, bell - healthy | 221 | 99% | 98% | 100% |
| Potato - Early blight | 150 | 99% | 99% | 100% |
| Potato - Late blight | 150 | 89% | 96% | 99% |
| Potato - healthy | 23 | 74% | 83% | 100% |
| Raspberry - healthy | 56 | 98% | 93% | 98% |
| Soybean - healthy | 763 | 99% | 100% | 100% |
| Squash - Powdery mildew | 275 | 100% | 99% | 100% |
| Strawberry - Leaf scorch | 167 | 98% | 98% | 98% |
| Strawberry - healthy | 69 | 99% | 91% | 97% |
| Tomato - Bacterial spot | 319 | 99% | 98% | 100% |
| Tomato - Early blight | 150 | 90% | 73% | 93% |
| Tomato - Late blight | 286 | 95% | 93% | 97% |
| Tomato - Leaf Mold | 143 | 96% | 90% | 99% |
| Tomato - Septoria leaf spot | 265 | 93% | 92% | 99% |
| Tomato - Spider mites Two-spotted spider mite | 251 | 97% | 98% | 98% |
| Tomato - Target Spot | 210 | 90% | 89% | 96% |
| Tomato - Tomato Yellow Leaf Curl Virus | 803 | 99% | 99% | 99% |
| Tomato - Tomato mosaic virus | 56 | 100% | 98% | 98% |
| Tomato - healthy | 238 | 99% | 98% | 100% |
| No leaf found (background) | 172 | 99% | 98% | 99% |

<!-- TEST: replace this table with the test results. -->

## Fairness

The dataset contains no people, so fairness here concerns whether growers of some crops or diseases are served worse than others. It is measured by the recall of each class, which is its true positive rate, so equal recall across classes corresponds to equality of opportunity.

| Validation split | Wider+Deeper CNN | Wider CNN | ResNet18 |
|---|---|---|---|
| Lowest and highest class recall | 74% to 100% | 73% to 100% | 92% to 100% |
| Mean recall of the 10 classes with fewer than 100 validation photos | 92.8% | 92.0% | 98.0% |
| Mean recall of the other 29 classes | 96.9% | 96.2% | 99.0% |
| Classes below 90% recall | Potato healthy 74%, Corn Cercospora leaf spot 84%, Potato Late blight 89% | Tomato Early blight 73%, Corn Cercospora leaf spot 82%, Potato healthy 83%, Apple scab 88%, Tomato Target Spot 89% | None (lowest: Corn Cercospora leaf spot 92%) |

<!-- TEST: redo this table on the test split. The requirements document promises that every class under 90% test recall is named here. -->

- Coverage is uneven: tomato accounts for 10 of the 38 leaf classes and 33% of the photos.
- Class size is one cause among others: Tomato Early blight has 150 validation photos and is mostly confused with Tomato Late blight (20 of 150 photos for the Wider CNN).
- Five crops have a single class: blueberry, raspberry and soybean have only healthy leaves, and orange and squash have only one disease. For these crops the models can recognise the crop but cannot tell a healthy leaf from a diseased one.
- No bias mitigation was applied: the data was not rebalanced, the loss has no class weights and no decision thresholds were adjusted. The brief does not require the imbalance to be corrected, and the effect of class weights was not tested.
- Recall is reported for every class, and the "Read more" panel in the app warns users about the single-class crops and about uneven reliability across crops.

## Robustness

Robustness concerns whether accuracy holds when the input differs from the training photos. Domain shift is the largest limitation of the system, because every result in this card is on lab photos.

| Kind of input | Status |
|---|---|
| Domain shift: field photos in place of lab photos | Not measured, as we have no field photos. Published results suggest a large effect: Mohanty et al. (2016) report 99.35% accuracy on held-out PlantVillage photos and about 31% on photos from other sources, and Noyan (2022) reaches 49.0% from 8 background pixels alone, against 2.6% by chance |
| Corrupted input | Measured in the test-set evaluation: darkening, rotation, blur, noise and JPEG compression, each at three levels of severity (table below). The mildest darkening and rotation are close to the training augmentation; blur, noise and JPEG compression were never seen in training |
| Out-of-distribution input | Detected only by the "no leaf" class, with a recall of 99%, 98% and 99% on validation. Any other unknown plant or disease receives one of the 39 labels, and the app gives no warning when the highest probability is low |
| Adversarial input | Not evaluated |

Data augmentation of the training photos is the only robustness technique used.

Top-1 accuracy on the test split under each corruption, to be added after the test-set evaluation:

| Corruption | Wider+Deeper CNN | Wider CNN | ResNet18 |
|---|---|---|---|
| None (clean) | | | |
| Darkening | | | |
| Rotation | | | |
| Blur | | | |
| Noise | | | |
| JPEG compression | | | |

<!-- TEST: fill the table, change its rows to match what the evaluation reports, and add one sentence on which corruption hurts most. -->

## Safety and human oversight

The harm to avoid is a wrong label that a grower acts on: a diseased leaf labelled healthy goes untreated, and a healthy leaf labelled diseased is treated unnecessarily. On validation, the mean precision of the 12 healthy classes is 98.7%, 98.5% and 99.3% for the three models.

<!-- TEST: add the healthy-class precision on the test split. -->

The app is designed so that the user makes the decision:

- It shows the five most likely classes with their probabilities, so the user can compare each with the leaf in front of them.
- It reports "No leaf found" when the photo contains no leaf.
- Both tabs state that the result is not a diagnosis, and the "Read more" panel asks users to confirm it with an agronomist or plant-health expert before any treatment.
- A file that cannot be read or is too large produces an error message in place of a prediction.
- A flag button lets the user report a prediction they think is wrong.
- The deployed models are pinned in `deployment/model.lock.json`. Changing them requires a reviewed pull request to `main` and a passing `deploy-check` workflow.

One safeguard was not built: the app gives no warning when the highest probability is low.

## Security

The app is public, requires no login and, like every Gradio app, also accepts API calls.

| Threat | Status |
|---|---|
| Oversized or malformed uploads | Limited to 10 MB per file, 13 megapixels per photo and 20 files per batch |
| Leaked credentials | The ClearML keys exist only as GitHub Actions secrets and Render environment variables, and none are in the repository |
| Malicious model files | The app runs ONNX files with ONNX Runtime and contains no PyTorch, so it loads no checkpoint files that can execute code |
| Recovering training data from the models | Nothing private to recover: the training data is public and contains no personal data |
| Tampered training data | Not audited; the public copy of the dataset was used as published |
| Adversarial inputs | Not evaluated |
| Very many requests | No rate limit, so heavy use could slow or stop the free instance |

## Privacy

| Question | Answer |
|---|---|
| What does the app receive? | The uploaded photo and nothing else. There is no account, login, name or email |
| Where does the photo go? | To the app's server on Render, only to make the prediction. The running app does not send it to ClearML or anywhere else. As the host, Render handles the photo in transit |
| How long is it kept? | A clean-up runs every 10 minutes and deletes uploads older than 10 minutes, so a photo is removed within 20 minutes. The free instance has no persistent disk, so nothing survives a restart |
| Is anything else stored? | Only flags. When a user flags a prediction, the app stores the prediction and the time, never the photo, in a file on the server. The free instance has no persistent disk, so that file is lost at every restart. Gradio's usage analytics are switched off |
| What about location data in phone photos? | The app reads only the pixels, and the file is deleted with the rest |
| Was personal data used for training? | None: PlantVillage is a public dataset of leaf photos with no people in it, and no user data is used for training |

## Transparency and explainability

| Where | What is disclosed |
|---|---|
| In the app | A note that predictions come from AI models and can be wrong; "not a diagnosis" on both tabs; a "Read more" panel with the intended use, the training data, the 14 crops and the known limitations, linking to this card |
| In the repository | This card, the success criteria fixed before the test-set evaluation, a write-up of every experiment with its ClearML tasks, and all of the code |
| Use of AI tools | Declared per file in `AI_USE.md` |
| Kept in place by | `test_description_says_not_a_diagnosis` and `test_about_panel_explains_the_models` |

Explainability is limited, because the models have between 1.0 and 11.2 million weights and cannot be interpreted by inspection. No explanation method such as LIME or SHAP is implemented, so the app does not show which part of the leaf led to a label. The user sees the five most likely classes with their probabilities. Developers have a confusion matrix and per-class error rates for every evaluation, stored in ClearML and summarised in the write-ups. The probabilities come directly from the model, and their calibration was not checked, that is, whether predictions shown at 90% are correct nine times out of ten.

<!-- UPDATE: if the training examples of the predicted class are merged, add them as a form of explanation. If the test-set evaluation checks calibration, change the last sentence. -->

## Accountability

| Level | How responsibility is recorded |
|---|---|
| Developers and deployers | The seven members of Group 03, named in the README |
| Each training and evaluation run | Tagged in ClearML with the person responsible and, where given, its ticket |
| Each deployed model | Pinned by its ClearML model ID, which leads back to the training task, its configuration and its seed. A model cannot be published for the app unless a responsible person is named |
| Each change to the code | A reviewed pull request, with the tests and a deployment check run on every push |
| Decisions | Meeting summaries, experiment write-ups and `AI_USE.md` |
| Users | The result is a first opinion, and the decision to treat remains with the grower and their expert. Users can report a wrong prediction with the flag button, although the flags are lost when the free instance restarts |

<!-- UPDATE: the README names the members once the README pull request is merged. -->

## Risk mitigation

The table lists the main risks to someone using the app and what is done about each. The evidence is in the sections named in the last column.

| Risk | What we do about it | Detail |
|---|---|---|
| Photos unlike the training photos: outdoors, busy background, several leaves | The panel asks for one leaf on a plain surface and says outdoor photos are less reliable. Field use is out of scope | Robustness |
| A plant or disease the models were not trained on | The panel lists the 14 crops and says an unknown plant or disease receives a wrong label | Robustness |
| A diseased leaf labelled healthy, so the plant goes untreated | The panel asks users to confirm the result with an expert before any treatment | Safety and human oversight |
| Crops with a single class | The panel asks users to cross-check results for these crops | Fairness |
| Users trusting the result too much | "Can be wrong" note, "not a diagnosis" on both tabs, five options with probabilities | Transparency and explainability |
| Someone overloading or abusing the public app | Limits on file size, image size and batch size | Security |

The six gallery examples in the app come from an earlier test split, so the final models may have seen them during training. They show how the app works and should not be read as evidence of accuracy.

## Sustainability and environmental impact

| Quantity | Value | Basis |
|---|---|---|
| Hardware | Team members' own machines | A laptop GPU (RTX 4070) and a desktop GPU; no cloud GPUs |
| Training time | 25 h (assumed) | 11 h 48 min recorded across five full-data experiments, and about 4 h 50 min estimated for one 83-epoch experiment. A second 83-epoch experiment, the prototype experiments on 20% of the data and the evaluation runs were not timed |
| Power | 250 W (assumed) | Not measured; the whole machine while training |
| Energy | 6.25 kWh | 25 h x 0.25 kW |
| Carbon | 0.79 kg of CO2 | 126 g of CO2 per kWh, the 2025 average for UK electricity (Evans and Nam, 2026), using the method of Lacoste et al. (2019) |
| Cost | None | Own machines for training; Render's free tier for the app |

Doubling either the hours or the power keeps the estimate under 2 kg. Energy use was kept down by prototyping on 20% of the data first, by early stopping, by reusing three finished runs in the final comparison, by faster data loading (about 2.4 times faster per epoch) and by keeping the models small. The app runs the models on a CPU with ONNX Runtime, and the free instance sleeps after 15 idle minutes.

## Trade-offs

| Trade-off | In this system |
|---|---|
| Privacy against monitoring | A deployed model loses accuracy as the photos it receives drift away from its training data. Detecting this, or retraining on new data, needs the photos that users send, which the app deletes. Collecting photos with the user's consent would be one way to obtain them |
| Accuracy against size | ResNet18 is about 1.9 points more accurate on validation (99.09% against 97.22%) with about 11 times the parameters of the Wider+Deeper CNN |
| Overall accuracy against fairness | Training optimised overall accuracy without class weights, and the smallest classes have the lowest recall (see Fairness) |

## References

- Evans, S. and Nam, H. W. (2026). Analysis: UK renewables enjoy record year in 2025 - but gas power still rises. Carbon Brief, 2 January. https://www.carbonbrief.org/analysis-uk-renewables-enjoy-record-year-in-2025-but-gas-power-still-rises/
- Lacoste, A., Luccioni, A., Schmidt, V. and Dandres, T. (2019). Quantifying the carbon emissions of machine learning. arXiv:1910.09700
- Mitchell, M., Wu, S., Zaldivar, A., Barnes, P., Vasserman, L., Hutchinson, B., Spitzer, E., Raji, I. D. and Gebru, T. (2019). Model cards for model reporting. Proceedings of the Conference on Fairness, Accountability, and Transparency (FAT* '19). doi:10.1145/3287560.3287596
- Mohanty, S. P., Hughes, D. P. and Salathé, M. (2016). Using deep learning for image-based plant disease detection. Frontiers in Plant Science, 7, 1419. doi:10.3389/fpls.2016.01419
- Noyan, M. A. (2022). Uncovering bias in the PlantVillage dataset. arXiv:2206.04374
