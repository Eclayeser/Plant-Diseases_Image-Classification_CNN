"""Test dataset splits, image transforms, normalisation and loader output."""

from collections import Counter

from datasets import ClassLabel, Dataset, Features, Value
from datasets import Image as ImageFeature
from PIL import Image
import torch
from torch.utils.data import RandomSampler, SequentialSampler
from leafapp import data
from leafapp.data import (
    get_loaders,
    get_normalization_stats,
    load_subset,
    make_batch_transform,
    make_transforms,
    split,
)
from tests.shared_helpers import FAKE_CLASS_NAMES, FAKE_IMAGE_SIZE
import pytest

SMALL_PHOTO = Image.new("RGB", (8, 8), color=(102, 204, 51))
FAKE_ROW_COUNT = 100


def first_pixel(transform):
    """The 3 channel values of the top-left pixel after the transform."""
    return transform(SMALL_PHOTO)[:, 0, 0]


@pytest.fixture
def fake_plant_village(monkeypatch):
    """Make load_dataset return a tiny balanced dataset instead of downloading plant_village."""
    features = Features({
        "id": Value("int64"),
        "image": ImageFeature(),
        "label": ClassLabel(names=FAKE_CLASS_NAMES),
    })
    rows = Dataset.from_dict(
        {
            "id": list(range(FAKE_ROW_COUNT)),
            "image": [SMALL_PHOTO] * FAKE_ROW_COUNT,
            "label": [i % len(FAKE_CLASS_NAMES) for i in range(FAKE_ROW_COUNT)],
        },
        features=features,
    )

    def fake_load_dataset(name, split):
        assert (name, split) == (data.DATASET_NAME, "train"), "load_subset should read the train split of plant_village"
        return rows

    monkeypatch.setattr(data, "load_dataset", fake_load_dataset)
    return rows


def row_ids(loader):
    """The ids of the rows behind a loader, in order, read without transforming the photos."""
    return list(loader.dataset.with_format(None)["id"])


def test_transforms_give_right_shape_and_range():
    """Both transforms give a [3, size, size] tensor with values in [0, 1]."""
    photo = Image.new("RGB", (256, 256), color=(120, 200, 80))
    train_tf, eval_tf = make_transforms(64)
    for tf in (train_tf, eval_tf):
        x = tf(photo)
        assert x.shape == (3, 64, 64)
        assert x.min().item() >= 0.0 and x.max().item() <= 1.0


def test_training_uses_fixed_augmentation_strengths():
    train_tf, eval_tf = make_transforms(64, augment=True)
    _, flip, rotation, jitter, _ = train_tf.transforms
    assert flip.p == 0.5
    assert rotation.degrees == [-15, 15]
    assert jitter.brightness == pytest.approx((0.8, 1.2))
    assert jitter.saturation == pytest.approx((0.8, 1.2))
    assert len(eval_tf.transforms) == 2


def test_no_augment_reuses_eval_transform():
    """With augment=False, the training transform is the evaluation transform."""
    train_tf, eval_tf = make_transforms(64, augment=False)
    assert train_tf is eval_tf


def test_batch_transform_converts_each_photo():
    """The batch transform converts every photo, also a greyscale one, and keeps the labels."""
    photo = Image.new("RGB", (256, 256), color=(120, 200, 80))
    _, eval_tf = make_transforms(64)
    transform_batch = make_batch_transform(eval_tf)
    out = transform_batch({"image": [photo, photo.convert("L")], "label": [3, 7]})
    assert len(out["pixels"]) == 2
    assert all(x.shape == (3, 64, 64) for x in out["pixels"])
    assert out["label"] == [3, 7]


def test_split_sizes_no_overlap_and_all_labels():
    """The split gives 70/15/15, shares no rows, and keeps every label in every set."""
    ds = Dataset.from_dict(
        {"id": list(range(100)), "label": [i % 4 for i in range(100)]}
    )
    ds = ds.cast_column("label", ClassLabel(names=["a", "b", "c", "d"]))
    train, val, test = split(ds, seed=0)
    assert (len(train), len(val), len(test)) == (70, 15, 15)
    train_ids, val_ids, test_ids = (set(p["id"]) for p in (train, val, test))
    assert not (train_ids & val_ids or train_ids & test_ids or val_ids & test_ids)
    for pile in (train, val, test):
        assert set(pile["label"]) == {0, 1, 2, 3}


def test_split_is_stratified_and_repeats_for_the_same_seed():
    """With 100 rows of each label, every set gets exactly its share of each label."""
    ds = Dataset.from_dict({"id": list(range(400)), "label": [i % 4 for i in range(400)]})
    ds = ds.cast_column("label", ClassLabel(names=["a", "b", "c", "d"]))

    piles = split(ds, seed=0)

    for pile, per_label in zip(piles, (70, 15, 15)):
        assert Counter(list(pile["label"])) == dict.fromkeys(range(4), per_label), (
            "Each set should keep every label's share"
        )
    for pile, same_seed, other_seed in zip(piles, split(ds, seed=0), split(ds, seed=1)):
        assert list(pile["id"]) == list(same_seed["id"]), "The same seed should give the same split"
        assert list(pile["id"]) != list(other_seed["id"]), "Another seed should give another split"


def test_normalize_is_applied_once_without_augment():
    """With augment off, train_tf and eval_tf normalise the photo exactly once."""
    train_tf, eval_tf = make_transforms(8, augment=False, normalize=True)
    assert torch.equal(train_tf(SMALL_PHOTO), eval_tf(SMALL_PHOTO)), "train_tf and eval_tf differ"
    assert torch.allclose(
        first_pixel(eval_tf), torch.tensor([-0.37, 1.54, -0.92]), atol=0.01
    ), "The photo was not normalised exactly once"


def test_normalize_off_keeps_totensor_values():
    """The default, normalize=False, leaves ToTensor's 0 to 1 values unchanged."""
    _, eval_tf = make_transforms(8)
    assert torch.allclose(
        first_pixel(eval_tf), torch.tensor([0.4, 0.8, 0.2]), atol=0.01
    ), "normalize=False should not change the values"


def test_normalize_plant_village_uses_own_stats():
    """normalize="plant_village" uses our training split's mean and std."""
    _, eval_tf = make_transforms(8, augment=False, normalize="plant_village")
    assert torch.allclose(
        first_pixel(eval_tf), torch.tensor([-0.35, 1.86, -1.01]), atol=0.01
    ), "normalize='plant_village' should use the plant_village mean and std"


@pytest.mark.parametrize("bad_value", ["plantvillage", ""])
def test_normalize_rejects_unknown_name(bad_value):
    """An unknown or empty normalize name raises a ValueError instead of being ignored."""
    with pytest.raises(ValueError):
        make_transforms(8, normalize=bad_value)


def test_none_string_means_no_normalization():
    assert get_normalization_stats("none") is None


@pytest.mark.parametrize("fraction", [0, -0.5, 1.5])
def test_load_subset_rejects_fraction_outside_zero_to_one(fraction):
    with pytest.raises(ValueError, match="fraction"):
        load_subset(fraction, seed=0)


def test_load_subset_keeps_each_label_share(fake_plant_village):
    subset = load_subset(0.5, seed=0)

    per_label = FAKE_ROW_COUNT // 2 // len(FAKE_CLASS_NAMES)
    assert Counter(list(subset["label"])) == {
        label: per_label for label in range(len(FAKE_CLASS_NAMES))
    }, "Every label should keep its share of the dataset"


def test_full_fraction_returns_every_row_shuffled(fake_plant_village):
    rows = load_subset(1, seed=0)

    ids = list(rows["id"])
    assert sorted(ids) == list(range(FAKE_ROW_COUNT)), "Should keep every row exactly once"
    assert ids != list(range(FAKE_ROW_COUNT)), "Rows should be shuffled"


@pytest.mark.parametrize("fraction", [0.5, 1])
def test_load_subset_repeats_for_the_same_seed(fake_plant_village, fraction):
    ids = list(load_subset(fraction, seed=0)["id"])

    assert ids == list(load_subset(fraction, seed=0)["id"]), "The same seed should give the same rows in the same order"
    assert ids != list(load_subset(fraction, seed=1)["id"]), "Another seed should give other rows or another order"


def test_get_loaders_builds_tensor_batches_and_shuffles_only_training(fake_plant_village):
    train_loader, val_loader, test_loader, class_names = get_loaders(
        fraction=1, image_size=FAKE_IMAGE_SIZE, batch_size=4
    )

    batch = next(iter(train_loader))
    assert batch["pixels"].shape == (4, 3, FAKE_IMAGE_SIZE, FAKE_IMAGE_SIZE)
    assert batch["label"].shape == (4,)
    assert class_names == FAKE_CLASS_NAMES
    assert [len(loader.dataset) for loader in (train_loader, val_loader, test_loader)] == [70, 15, 15]
    assert isinstance(train_loader.sampler, RandomSampler), "Training batches should be shuffled"
    assert isinstance(val_loader.sampler, SequentialSampler)
    assert isinstance(test_loader.sampler, SequentialSampler)


def test_get_loaders_augments_only_the_training_photos(fake_plant_village):
    torch.manual_seed(0)  # the augmentation is random
    train_loader, val_loader, test_loader, _ = get_loaders(fraction=1, image_size=FAKE_IMAGE_SIZE, batch_size=4)

    for loader in (val_loader, test_loader):
        batch = next(iter(loader))
        assert batch["pixels"].shape == (4, 3, FAKE_IMAGE_SIZE, FAKE_IMAGE_SIZE)
        assert torch.allclose(batch["pixels"][:, :, 0, 0], torch.tensor([0.4, 0.8, 0.2]), atol=0.01), (
            "Validation and test photos should only be resized: no augmentation, and no normalisation by default"
        )
    first_read, second_read = (train_loader.dataset[0]["pixels"] for _ in range(2))
    assert not torch.equal(first_read, second_read), "A training photo should be augmented differently each time"
    assert all(loader.num_workers == 0 for loader in (train_loader, val_loader, test_loader))


def test_get_loaders_passes_the_seed_and_normalisation_to_every_loader(fake_plant_village):
    settings = {
        "fraction": 1, "image_size": FAKE_IMAGE_SIZE, "batch_size": 4,
        "augment": False, "normalize": "plant_village", "num_workers": 1,
    }
    loaders = get_loaders(seed=3, **settings)[:3]
    same_seed = get_loaders(seed=3, **settings)[:3]
    other_seed = get_loaders(seed=4, **settings)[:3]

    for loader, same, other in zip(loaders, same_seed, other_seed):
        assert row_ids(loader) == row_ids(same), "The same seed should give the same train, validation and test rows"
        assert row_ids(loader) != row_ids(other), "Another seed should give another split"
        assert torch.allclose(
            loader.dataset[0]["pixels"][:, 0, 0], torch.tensor([-0.35, 1.86, -1.01]), atol=0.01
        ), "Every loader should normalise with the plant_village mean and std"
        assert loader.num_workers == 1
