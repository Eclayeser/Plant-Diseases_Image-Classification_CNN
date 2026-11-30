# PlantVillage data card

## Summary

This project uses the `DScomp380/plant_village` image dataset from the
[Hugging Face Hub](https://huggingface.co/datasets/DScomp380/plant_village).
It contains 55,447 RGB leaf and background images with 39 labels: 26 disease classes, 12 healthy-plant classes and one background class.

Counts below were observed on 2026-11-29 by loading the full dataset and splitting it with seed 42.
The analysis can be rerun in [`notebooks/eda.ipynb`](../notebooks/eda.ipynb).

## Source and licence

- **Dataset used:** [DScomp380/plant_village](https://huggingface.co/datasets/DScomp380/plant_village)
- **Licence declared by the Hugging Face dataset card:** [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)

The CC0 declaration is the licence metadata on the Hub copy. The original repository describes PlantVillage as open access, but this project has not independently verified that the Hub licence declaration resolves all rights for every original image. Check the source terms before reuse beyond this project.

## Dataset split sizes and class counts

`leafapp.data.split` makes a reproducible stratified 70/15/15 train,
validation and test partition. The observed sizes are 38,812 / 8,317 / 8,318.
The table gives the per-class image counts in each partition.

| Class label | Full | Train | Validation | Test |
|---|---:|---:|---:|---:|
| `Apple___Apple_scab` | 630 | 441 | 95 | 94 |
| `Apple___Black_rot` | 621 | 435 | 93 | 93 |
| `Apple___Cedar_apple_rust` | 275 | 193 | 41 | 41 |
| `Apple___healthy` | 1,645 | 1,152 | 246 | 247 |
| `Background_without_leaves` | 1,143 | 800 | 172 | 171 |
| `Blueberry___healthy` | 1,502 | 1,051 | 225 | 226 |
| `Cherry___Powdery_mildew` | 1,052 | 736 | 158 | 158 |
| `Cherry___healthy` | 854 | 598 | 128 | 128 |
| `Corn___Cercospora_leaf_spot Gray_leaf_spot` | 513 | 359 | 77 | 77 |
| `Corn___Common_rust` | 1,192 | 834 | 179 | 179 |
| `Corn___Northern_Leaf_Blight` | 985 | 690 | 148 | 147 |
| `Corn___healthy` | 1,162 | 813 | 175 | 174 |
| `Grape___Black_rot` | 1,180 | 826 | 177 | 177 |
| `Grape___Esca_(Black_Measles)` | 1,383 | 968 | 208 | 207 |
| `Grape___Leaf_blight_(Isariopsis_Leaf_Spot)` | 1,076 | 753 | 162 | 161 |
| `Grape___healthy` | 423 | 296 | 64 | 63 |
| `Orange___Haunglongbing_(Citrus_greening)` | 5,507 | 3,855 | 826 | 826 |
| `Peach___Bacterial_spot` | 2,297 | 1,608 | 344 | 345 |
| `Peach___healthy` | 360 | 252 | 54 | 54 |
| `Pepper,_bell___Bacterial_spot` | 997 | 698 | 150 | 149 |
| `Pepper,_bell___healthy` | 1,477 | 1,034 | 221 | 222 |
| `Potato___Early_blight` | 1,000 | 700 | 150 | 150 |
| `Potato___Late_blight` | 1,000 | 700 | 150 | 150 |
| `Potato___healthy` | 152 | 106 | 23 | 23 |
| `Raspberry___healthy` | 371 | 260 | 56 | 55 |
| `Soybean___healthy` | 5,090 | 3,563 | 763 | 764 |
| `Squash___Powdery_mildew` | 1,835 | 1,284 | 275 | 276 |
| `Strawberry___Leaf_scorch` | 1,109 | 776 | 167 | 166 |
| `Strawberry___healthy` | 456 | 319 | 69 | 68 |
| `Tomato___Bacterial_spot` | 2,127 | 1,489 | 319 | 319 |
| `Tomato___Early_blight` | 1,000 | 700 | 150 | 150 |
| `Tomato___Late_blight` | 1,909 | 1,336 | 286 | 287 |
| `Tomato___Leaf_Mold` | 952 | 666 | 143 | 143 |
| `Tomato___Septoria_leaf_spot` | 1,771 | 1,240 | 265 | 266 |
| `Tomato___Spider_mites Two-spotted_spider_mite` | 1,676 | 1,173 | 251 | 252 |
| `Tomato___Target_Spot` | 1,404 | 983 | 210 | 211 |
| `Tomato___Tomato_Yellow_Leaf_Curl_Virus` | 5,357 | 3,750 | 803 | 804 |
| `Tomato___Tomato_mosaic_virus` | 373 | 261 | 56 | 56 |
| `Tomato___healthy` | 1,591 | 1,114 | 238 | 239 |
| **Total** | **55,447** | **38,812** | **8,317** | **8,318** |


The stratified partition keeps each class's share close to the full-data share; small count differences are expected because images cannot be split fractionally. 

The notebook plots the four shares per class and checks that the largest train/validation/test deviation from the full-data share is under 0.2 percentage points.

## Preprocessing/preparation and augmentation

- `load_subset(1.0, 42)` loads and shuffles all source rows; no subset is
  sampled for a full-data run.
- The project uses the integer `ClassLabel` values and their source class
  names. `split(..., seed=42)` uses stratification by label to create the
  non-overlapping 70/15/15 partitions.
- Before model input, each image is converted to RGB, resized to the configured
  square `image_size` (128 pixels in the full-data configuration), then
  converted to a tensor. Normalization is configurable: it may be disabled,
  use ImageNet statistics, or use the project's PlantVillage mean and standard
  deviation.
- Training augmentation is enabled by default: random horizontal flip
  (probability 0.5), random rotation up to 15 degrees, and brightness and
  saturation jitter of up to 20%. Validation and test images are resized and
  tensor-converted without augmentation. Normalization, when configured, is
  applied consistently to all partitions.

## Known limitations

- PlantVillage images are collected under controlled conditions, often with a single leaf against a plain background. This differs from field photos with varied lighting, clutter, multiple leaves and different cameras; held-out performance on this dataset does not establish field performance.
- The 39 labels and their quality are inherited from the source; this project does not independently verify each disease diagnosis.
- Class imbalance means overall accuracy can conceal weaker performance on less represented classes. Per-class metrics should be considered alongside aggregate metrics.
- The split is stratified by image label, not grouped by plant or acquisition session. The project has not audited the source for duplicate or near-duplicate images across partitions.
- The source and its label distribution may change upstream; the counts in this card describe the most recent observed snapshot (29/11/2026).