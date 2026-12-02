"""Build stratified PlantVillage splits, image transforms and data loaders."""

from datasets import load_dataset
from torchvision import transforms
from torch.utils.data import DataLoader

from leafapp.config import DEFAULT_IMAGE_SIZE

DATASET_NAME = "DScomp380/plant_village"
# The example images (scripts/save_example_images.py, scripts/save_corruption_examples.py) and the
# plant_village normalisation statistics (scripts/compute_norm_stats.py) were made with this fraction
# and seed, so changing either changes them. Training runs take both from their config file.
DEFAULT_FRACTION = 0.2
DEFAULT_SEED = 42
DEFAULT_BATCH_SIZE = 32
FLIP_PROBABILITY = 0.5
ROTATION_DEGREES = 15
BRIGHTNESS = 0.2
SATURATION = 0.2
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
PLANT_VILLAGE_MEAN = [0.4671, 0.4897, 0.4125]
PLANT_VILLAGE_STD = [0.1914, 0.1669, 0.2109]
NORMALIZATION_STATS = {
    "imagenet": (IMAGENET_MEAN, IMAGENET_STD),
    "plant_village": (PLANT_VILLAGE_MEAN, PLANT_VILLAGE_STD),
}

NO_NORMALIZATION = "none"

def load_subset(fraction, seed):
    """Return a stratified random fraction of the plant_village rows.

    Every label keeps its share of the full dataset. A fraction of 1
    returns the whole dataset, shuffled with seed.
    """
    if not 0 < fraction <= 1:
        raise ValueError(f"Invalid fraction {fraction}: expected a value in (0, 1]")
    ds = load_dataset(DATASET_NAME, split="train")
    if fraction < 1:
        subset = ds.train_test_split(
            train_size=fraction,
            seed=seed,
            stratify_by_column="label",
        )
        return subset["train"]
    return ds.shuffle(seed=seed)


def split(ds, seed, val_frac=0.15, test_frac=0.15):
    """Split ds by label into train, validation and test sets.

    Return (train, val, test). Keep the fractions the same across all
    runs you compare.
    """
    held_out = val_frac + test_frac
    cut1 = ds.train_test_split(
        test_size=held_out,
        seed=seed,
        stratify_by_column="label",
    )
    cut2 = cut1["test"].train_test_split(
        test_size=test_frac / held_out,
        seed=seed,
        stratify_by_column="label",
    )
    train, val, test = cut1["train"], cut2["train"], cut2["test"]
    return train, val, test


def get_normalization_stats(normalize):
    """Return the (mean, std) pair that a normalize setting selects.

    normalize is "imagenet" (or True) or "plant_village". False or "none"
    returns None (no normalising); any other value raises a ValueError.
    """
    if normalize in (False, NO_NORMALIZATION):
        return None
    stats = "imagenet" if normalize is True else normalize
    if stats not in NORMALIZATION_STATS:
        raise ValueError(
            f"Invalid normalize {normalize!r}: expected True, False, "
            "'none', 'imagenet' or 'plant_village'"
        )
    return NORMALIZATION_STATS[stats]


def make_transforms(image_size, augment=True, normalize=False):
    """Build the image transforms for training and evaluation.

    Return (train_tf, eval_tf). Both resize images to image_size and
    convert them to tensors. train_tf also adds random flips, rotations
    and colour changes when augment is True. Both normalise with the
    stats that get_normalization_stats(normalize) selects.
    """
    eval_tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ]
    )
    if augment:
        train_tf = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(p=FLIP_PROBABILITY),
                transforms.RandomRotation(ROTATION_DEGREES),
                transforms.ColorJitter(brightness=BRIGHTNESS, saturation=SATURATION),
                transforms.ToTensor(),
            ]
        )
    else:
        train_tf = eval_tf

    stats = get_normalization_stats(normalize)
    if stats is not None:
        mean, std = stats
        normalization = transforms.Normalize(mean, std)
        eval_tf = transforms.Compose([eval_tf, normalization])
        train_tf = transforms.Compose([train_tf, normalization])
    return train_tf, eval_tf


class BatchTransform:
    """Convert a batch of rows with image_transform. Picklable for spawn workers."""

    def __init__(self, image_transform):
        self.image_transform = image_transform

    def __call__(self, batch):
        return {
            "pixels": [self.image_transform(img.convert("RGB")) for img in batch["image"]],
            "label": batch["label"],
        }


def make_batch_transform(image_transform):
    """Return a picklable callable that converts a batch of rows with image_transform."""
    return BatchTransform(image_transform)


def get_loaders(fraction=DEFAULT_FRACTION, image_size=DEFAULT_IMAGE_SIZE,
                batch_size=DEFAULT_BATCH_SIZE, seed=DEFAULT_SEED, augment=True,
                normalize=False, num_workers=0):
    """Build the train, validation and test loaders for plant_village.

    Return (train_loader, val_loader, test_loader, class_names). Each
    batch is a dict: "pixels" of shape [batch_size, 3, image_size,
    image_size] and "label" of shape [batch_size]. class_names[i] is the
    name of label i. num_workers sets the number of subprocesses used for
    data loading and defaults to 0.
    """
    rows = load_subset(fraction, seed)
    train, val, test = split(rows, seed)
    train_tf, eval_tf = make_transforms(image_size, augment, normalize)

    train.set_transform(make_batch_transform(train_tf))
    val.set_transform(make_batch_transform(eval_tf))
    test.set_transform(make_batch_transform(eval_tf))

    train_loader = DataLoader(
        train, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    val_loader = DataLoader(val, batch_size=batch_size, num_workers=num_workers)
    test_loader = DataLoader(test, batch_size=batch_size, num_workers=num_workers)

    class_names = rows.features["label"].names

    return train_loader, val_loader, test_loader, class_names
