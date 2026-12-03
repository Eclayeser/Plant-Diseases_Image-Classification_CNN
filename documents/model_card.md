# Model card

This card describes the three image classifiers trained for the Plant Disease Classification app: their intended use, how they were trained and evaluated, and where they are known to fail. It follows the format of Mitchell et al. (2019), and its later sections cover fairness, robustness, safety, security, privacy, transparency, accountability and sustainability. Headline results are given on the validation split, on which the design decisions were made, and on the held-out test split. The per-class, fairness and robustness results are on the test split.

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

The app serves all three models. A selector on both tabs lets the user choose between them, and the default is the Wider+Deeper CNN, the more accurate of the two models trained from scratch. ResNet18 is the most accurate of the three and can be selected instead.

## Intended use

| Aspect | Description |
|---|---|
| Purpose | A first opinion on the likely disease from a photo of a single leaf |
| Users | Growers and gardeners |
| Crops | Apple, blueberry, cherry, corn, grape, orange, peach, bell pepper, potato, raspberry, soybean, squash, strawberry, tomato |
| Best input | One leaf against a plain background in even light |
| Out of scope | A diagnosis, or a treatment decision without an agronomist or plant-health expert; other plants; diseases outside the 26 in the training data; photos unlike the training photos, such as outdoor photos or several leaves (see Robustness) |

## Data

The models were trained on PlantVillage, using the copy published on Hugging Face as `DScomp380/plant_village`: 55,447 lab photos, each of one leaf on a plain background. There are 39 classes (26 diseases, 12 types of healthy leaf and one class for photos without a leaf) across 14 crops, and class sizes range from 152 photos (Potato healthy) to about 5,500 (Orange Huanglongbing). For each seed the data is split 70/15/15 into 38,812 training, 8,317 validation and 8,318 test photos, stratified so that every split keeps the class proportions. The [data card](data_card.md) describes the dataset in more detail.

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

## Results

Validation split of each model's own seed (8,317 photos):

| Model | Top-1 accuracy | Top-5 accuracy | Macro precision | Macro recall | Macro F1 |
|---|---|---|---|---|---|
| Wider+Deeper CNN (seed 45) | 97.22% | 99.90% | 97.0% | 95.8% | 96.3% |
| Wider CNN (seed 44) | 96.74% | 99.92% | 96.4% | 95.1% | 95.7% |
| ResNet18, transfer learning (seed 44) | 99.09% | 99.99% | 98.9% | 98.7% | 98.8% |

Test split of each model's own seed (8,318 photos), from the test-set evaluation ([SGP-74](experiments/SGP-74/sgp74_test_set_evaluation.md)):

| Model | Top-1 accuracy | Top-5 accuracy | Macro precision | Macro recall | Macro F1 |
|---|---|---|---|---|---|
| Wider+Deeper CNN (seed 45) | 97.31% | 99.88% | 96.9% | 96.4% | 96.6% |
| Wider CNN (seed 44) | 96.73% | 99.88% | 96.3% | 95.1% | 95.5% |
| ResNet18, transfer learning (seed 44) | 98.82% | 99.98% | 98.2% | 98.5% | 98.3% |

Top-1 accuracy is the share of photos whose first label is correct, and top-5 accuracy is the share for which the correct class is among the five shown. Macro figures average over the classes, so every class counts the same whatever its size. The thresholds for these metrics are set in the [requirements and success criteria](requirements_and_success_criteria.md), which were fixed before the test-set evaluation. On the test split all three models meet every threshold set for the models, and the test accuracy of each model is within 0.3 points of its validation accuracy. ResNet18 scores highest, but it started from ImageNet weights and has about 11.2 million parameters, against 1.0 and 1.4 million for the two CNNs trained from scratch.

Recall per class on the test split. The evaluation reports give these values as whole percentages:

| Class | Photos | Wider+Deeper CNN | Wider CNN | ResNet18 |
|---|---|---|---|---|
| Apple - Apple scab | 94 | 90% | 85% | 97% |
| Apple - Black rot | 93 | 99% | 100% | 100% |
| Apple - Cedar apple rust | 41 | 95% | 98% | 100% |
| Apple - healthy | 247 | 98% | 92% | 97% |
| Blueberry - healthy | 226 | 98% | 100% | 100% |
| Cherry - Powdery mildew | 158 | 98% | 99% | 99% |
| Cherry - healthy | 128 | 100% | 98% | 99% |
| Corn - Cercospora leaf spot Gray leaf spot | 77 | 81% | 78% | 95% |
| Corn - Common rust | 179 | 96% | 100% | 99% |
| Corn - Northern Leaf Blight | 147 | 97% | 98% | 99% |
| Corn - healthy | 174 | 99% | 98% | 100% |
| Grape - Black rot | 177 | 99% | 98% | 98% |
| Grape - Esca (Black Measles) | 207 | 99% | 97% | 100% |
| Grape - Leaf blight (Isariopsis Leaf Spot) | 161 | 99% | 100% | 98% |
| Grape - healthy | 63 | 100% | 98% | 100% |
| Orange - Haunglongbing (Citrus greening) | 826 | 100% | 100% | 100% |
| Peach - Bacterial spot | 345 | 99% | 98% | 100% |
| Peach - healthy | 54 | 93% | 98% | 96% |
| Pepper, bell - Bacterial spot | 149 | 95% | 95% | 100% |
| Pepper, bell - healthy | 222 | 98% | 97% | 100% |
| Potato - Early blight | 150 | 99% | 97% | 99% |
| Potato - Late blight | 150 | 94% | 91% | 99% |
| Potato - healthy | 23 | 96% | 65% | 96% |
| Raspberry - healthy | 55 | 98% | 96% | 98% |
| Soybean - healthy | 764 | 99% | 99% | 100% |
| Squash - Powdery mildew | 276 | 99% | 99% | 100% |
| Strawberry - Leaf scorch | 166 | 97% | 98% | 98% |
| Strawberry - healthy | 68 | 99% | 97% | 100% |
| Tomato - Bacterial spot | 319 | 98% | 98% | 99% |
| Tomato - Early blight | 150 | 89% | 85% | 94% |
| Tomato - Late blight | 287 | 95% | 94% | 93% |
| Tomato - Leaf Mold | 143 | 97% | 88% | 99% |
| Tomato - Septoria leaf spot | 266 | 88% | 93% | 98% |
| Tomato - Spider mites Two-spotted spider mite | 252 | 98% | 95% | 100% |
| Tomato - Target Spot | 211 | 90% | 92% | 94% |
| Tomato - Tomato Yellow Leaf Curl Virus | 804 | 100% | 99% | 100% |
| Tomato - Tomato mosaic virus | 56 | 98% | 100% | 98% |
| Tomato - healthy | 239 | 98% | 97% | 100% |
| No leaf found (background) | 171 | 94% | 97% | 99% |

## Fairness

The dataset contains no people, so fairness here concerns whether growers of some crops or diseases are served worse than others. It is measured by the recall of each class, which is its true positive rate, so equal recall across classes corresponds to equality of opportunity.

| Test split | Wider+Deeper CNN | Wider CNN | ResNet18 |
|---|---|---|---|
| Lowest and highest class recall | 81% to 100% | 65% to 100% | 93% to 100% |
| Mean recall of the 10 classes with fewer than 100 test photos | 94.9% | 91.5% | 98.0% |
| Mean recall of the other 29 classes | 96.9% | 96.3% | 98.7% |
| Classes below 90% recall | Corn Cercospora leaf spot 81%, Tomato Septoria leaf spot 88%, Tomato Early blight 89% | Potato healthy 65%, Corn Cercospora leaf spot 78%, Apple scab 85%, Tomato Early blight 85%, Tomato Leaf Mold 88% | None (lowest: Tomato Late blight 93%) |

Two further classes of the Wider+Deeper CNN, Apple scab and Tomato Target Spot, are at 90% after rounding.

- Coverage is uneven: tomato accounts for 10 of the 38 leaf classes and 33% of the photos.
- Class size is one cause among others. Tomato Early blight has 150 test photos and a recall of 89% and 85% for the two CNNs, and its most frequent wrong label is Tomato Late blight (11 and 9 photos). Corn Cercospora leaf spot is most often labelled Corn Northern Leaf Blight (15 and 16 of its 77 photos). Both pairs are similar-looking diseases of the same crop.
- The smallest class is the least stable. Potato healthy has 23 test photos, so a single photo changes its recall by 4.3 points, and its recall is 96%, 65% and 96% for the three models.
- Five crops have a single class: blueberry, raspberry and soybean have only healthy leaves, and orange and squash have only one disease. For these crops the models can recognise the crop but cannot tell a healthy leaf from a diseased one.
- No bias mitigation was applied: the data was not rebalanced, the loss has no class weights and no decision thresholds were adjusted. The brief does not require the imbalance to be corrected, and the effect of class weights was not tested.
- Recall is reported for every class, and the "Read more" panel in the app warns users about the single-class crops and about uneven reliability across crops.

## Robustness

Robustness concerns whether accuracy holds when the input differs from the training photos. Domain shift is the largest limitation of the system, because every result in this card is on lab photos.

| Kind of input | Status |
|---|---|
| Domain shift: field photos in place of lab photos | Not measured, as we have no field photos. Published results suggest a large effect: Mohanty et al. (2016) report 99.35% accuracy on held-out PlantVillage photos and about 31% on photos from other sources, and Noyan (2022) reaches 49.0% from 8 background pixels alone, against 2.6% by chance |
| Corrupted input | Measured in the test-set evaluation: darkening, rotation, blur, noise and JPEG compression, each at three levels of severity (table below). The mildest darkening and rotation are close to the training augmentation; blur, noise and JPEG compression were never seen in training |
| Out-of-distribution input | Detected only by the "no leaf" class, with a recall of 94%, 97% and 99% on the test split. Any other unknown plant or disease receives one of the 39 labels. The app warns when the highest probability is below 50%, which covers only the cases where the model itself is unsure |
| Adversarial input | Not evaluated |

Data augmentation of the training photos is the only robustness technique used.

Top-1 accuracy (%) on the test split under each corruption, at the three levels of severity in order:

| Corruption and its three levels | Wider+Deeper CNN | Wider CNN | ResNet18 |
|---|---|---|---|
| None (clean) | 97.3 | 96.7 | 98.8 |
| Darkening (brightness x 0.7 / 0.5 / 0.3) | 93.4 / 61.4 / 22.3 | 94.3 / 72.4 / 15.8 | 97.5 / 90.9 / 48.1 |
| Rotation (15 / 30 / 45 degrees) | 96.4 / 88.2 / 71.4 | 95.2 / 82.2 / 62.2 | 98.1 / 88.9 / 69.2 |
| Blur (sigma 1 / 2 / 3) | 90.8 / 74.8 / 63.2 | 86.9 / 66.2 / 54.8 | 92.2 / 75.4 / 61.0 |
| Noise (standard deviation 0.05 / 0.1 / 0.2) | 90.9 / 42.4 / 7.2 | 86.5 / 25.0 / 4.0 | 79.2 / 10.5 / 2.1 |
| JPEG compression (quality 30 / 15 / 5) | 92.7 / 84.2 / 39.4 | 92.0 / 84.2 / 42.1 | 96.2 / 85.7 / 23.1 |

Noise is the most damaging corruption: at its middle level the three models fall to 42.4%, 25.0% and 10.5%. A rotation of 15 degrees, which is within the training augmentation, costs between 0.7 and 1.5 points. ResNet18 is the most accurate model on clean photos and the least robust to noise, while it copes best with darkening. The corruptions are synthetic and the noise uses the same pattern for every photo, so these figures do not measure the gap between lab and field photos.

## Safety and human oversight

The harm to avoid is a wrong label that a grower acts on: a diseased leaf labelled healthy goes untreated, and a healthy leaf labelled diseased is treated unnecessarily. The mean precision of the 12 healthy classes on the test split is 98.9%, 97.5% and 98.3% for the three models (98.7%, 98.5% and 99.3% on validation). The lowest single value is 85%, for Potato healthy with ResNet18, a class of 23 test photos.

The app is designed so that the user makes the decision:

- It shows the five most likely classes with their probabilities, so the user can compare each with the leaf in front of them.
- It reports "No leaf found" when the photo contains no leaf.
- It warns that the model is not confident, and asks for a clearer photo, when the highest probability is below 50%.
- Both tabs state that the result is not a diagnosis, and the "Read more" panel asks users to confirm it with an agronomist or plant-health expert before any treatment.
- A file that cannot be read or is too large produces an error message in place of a prediction.
- After a prediction it shows three example photos of the predicted class, so the user can compare them with their own leaf.
- A flag button on both tabs lets the user report a prediction they think is wrong.
- The three models the app serves are pinned in `deployment/model.lock.json`. Changing them requires a reviewed pull request to `main` and a passing `deploy-check` workflow.

One safeguard is limited: flag reports are saved in a file on the server, and the free Render instance has no persistent disk, so they are lost at every restart. The 50% threshold of the warning is a reasoned choice, because below it the model gives its own top answer less than an even chance, and it was not tuned on validation data.

## Security

The app is public, requires no login and, like every Gradio app, also accepts API calls.

| Threat | Status |
|---|---|
| Oversized or malformed uploads | Limited to 10 MB per file, 13 megapixels per photo and 20 files per batch |
| Leaked credentials | No ClearML key is in the repository. The deployment reads its keys from GitHub Actions secrets and Render environment variables, and team members keep theirs in a local ClearML configuration file |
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
| Is anything else stored? | Only flag reports. When a user flags a prediction, the app saves the model name, the predicted labels with their probabilities and the time in a CSV file on the server. The photo and its file name are not included. Like the photos, the reports do not survive a restart. Gradio's usage analytics are switched off |
| What about location data in phone photos? | The app does not use it. It uses the pixels and the rotation tag, and the file is deleted with the rest |
| Was personal data used for training? | None: PlantVillage is a public dataset of leaf photos with no people in it, and no user data is used for training |

## Transparency and explainability

| Where | What is disclosed |
|---|---|
| In the app | A note that predictions come from AI models and can be wrong; "not a diagnosis" on both tabs; a "Read more" panel with the intended use, the training data, the 14 crops and the known limitations, linking to this card; after a prediction, three example photos of the predicted class; a notice on both tabs saying what a flag report saves |
| In the repository | This card, the success criteria fixed before the test-set evaluation, a write-up of every experiment with its ClearML tasks, and all of the code |
| Use of AI tools | Declared for each change in `AI_USE.md`, and summarised in our AI use statement (`AIuse.pdf` in the submission folder) |
| Kept in place by | `test_description_says_not_a_diagnosis` and `test_about_panel_explains_the_models` |

Explainability is limited, because the models have between 1.0 and 11.2 million weights and cannot be interpreted by inspection. No explanation method such as LIME or SHAP is implemented, so the app does not show which part of the leaf led to a label. The user sees the five most likely classes with their probabilities and three example photos of the predicted class. The photos show what that class looks like and do not explain which part of the user's photo led to the label. Developers have a confusion matrix and per-class error rates for every evaluation, stored in ClearML and summarised in the write-ups. The probabilities come directly from the model, and their calibration was not checked, that is, whether predictions shown at 90% are correct nine times out of ten.

## Accountability

| Level | How responsibility is recorded |
|---|---|
| Developers and deployers | The seven members of Group 03, named in the README |
| Each training and evaluation run | Tagged in ClearML with the person responsible and, where given, its ticket |
| Each deployed model | Pinned by its ClearML model ID, which leads back to the training task, its configuration and its seed. A model cannot be published for the app unless a responsible person is named |
| Each change to the code | A reviewed pull request, with the tests and a deployment check run on every push |
| Decisions | Meeting summaries, experiment write-ups and `AI_USE.md` |
| Users | The result is a first opinion, and the decision to treat remains with the grower and their expert. Users can report a wrong prediction with the flag button |

## Risk mitigation

The table lists the main risks to someone using the app and what is done about each. The evidence is in the sections named in the last column.

| Risk | What we do about it | Detail |
|---|---|---|
| Photos unlike the training photos: outdoors, busy background, several leaves | The panel asks for one leaf on a plain surface and says outdoor photos are less reliable. Field use is out of scope | Robustness |
| A plant or disease the models were not trained on | The panel lists the 14 crops and says an unknown plant or disease receives a wrong label. The app warns when the highest probability is below 50% | Robustness |
| A diseased leaf labelled healthy, so the plant goes untreated | The panel asks users to confirm the result with an expert before any treatment | Safety and human oversight |
| Crops with a single class | The panel asks users to cross-check results for these crops | Fairness |
| Users trusting the result too much | "Can be wrong" note, "not a diagnosis" on both tabs, five options with probabilities, example photos of the predicted class, a warning when the model is not confident | Transparency and explainability |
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
| Accuracy against size | ResNet18 is about 1.5 points more accurate on the test split (98.82% against 97.31%) with about 11 times the parameters of the Wider+Deeper CNN |
| Overall accuracy against fairness | Training used no class weights, and on average the classes with fewer than 100 test photos have a lower recall than the rest, although they are not always the weakest (see Fairness). The effect of class weights was not tested |

## References

- Evans, S. and Nam, H. W. (2026). Analysis: UK renewables enjoy record year in 2025 - but gas power still rises. Carbon Brief, 2 January. https://www.carbonbrief.org/analysis-uk-renewables-enjoy-record-year-in-2025-but-gas-power-still-rises/
- Lacoste, A., Luccioni, A., Schmidt, V. and Dandres, T. (2019). Quantifying the carbon emissions of machine learning. arXiv:1910.09700
- Mitchell, M., Wu, S., Zaldivar, A., Barnes, P., Vasserman, L., Hutchinson, B., Spitzer, E., Raji, I. D. and Gebru, T. (2019). Model cards for model reporting. Proceedings of the Conference on Fairness, Accountability, and Transparency (FAT* '19). doi:10.1145/3287560.3287596
- Mohanty, S. P., Hughes, D. P. and Salathé, M. (2016). Using deep learning for image-based plant disease detection. Frontiers in Plant Science, 7, 1419. doi:10.3389/fpls.2016.01419
- Noyan, M. A. (2022). Uncovering bias in the PlantVillage dataset. arXiv:2206.04374
