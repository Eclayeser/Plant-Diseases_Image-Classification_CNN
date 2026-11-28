"""Image corruptions for robustness evaluation, applied to tensors in [0, 1] before normalisation."""
import io

import torch
from PIL import Image
from torchvision.transforms import functional as F
from leafapp.data import get_normalization_stats
from torchvision import transforms

SEVERITIES = (1, 2, 3)

# One value per severity level (1, 2, 3).
BRIGHTNESS_FACTORS = (0.7, 0.5, 0.3)   # darker; training covered about 0.8 to 1.2
ROTATION_DEGREES = (15, 30, 45)        # training covered up to 15
BLUR_SIGMAS = (1.0, 2.0, 3.0)
NOISE_STDS = (0.05, 0.1, 0.2)
JPEG_QUALITIES = (30, 15, 5)


def _brightness(image, severity, generator):
    return image * BRIGHTNESS_FACTORS[severity - 1]


def _rotation(image, severity, generator):
    return F.rotate(image, ROTATION_DEGREES[severity - 1])


def _blur(image, severity, generator):
    sigma = BLUR_SIGMAS[severity - 1]
    # about 3 sigma either side, but reflect padding can't exceed the image size
    radius = min(round(3 * sigma), min(image.shape[-2:]) - 1)
    return F.gaussian_blur(image, kernel_size=2 * radius + 1, sigma=sigma)


def _noise(image, severity, generator):
    noise = torch.randn(image.shape, generator=generator) * NOISE_STDS[severity - 1]
    return image + noise


def _jpeg(image, severity, generator):
    buffer = io.BytesIO()  # an in-memory file, so nothing is written to disk
    F.to_pil_image(image).save(buffer, format="JPEG", quality=JPEG_QUALITIES[severity - 1])
    buffer.seek(0)
    return F.to_tensor(Image.open(buffer).convert("RGB"))


CORRUPTIONS = {
    "brightness": _brightness,
    "rotation": _rotation,
    "blur": _blur,
    "noise": _noise,
    "jpeg": _jpeg,
}


class Corrupt:
    """Apply one corruption at one severity to a tensor image, then clamp to [0, 1].

    A class rather than a closure so DataLoader workers on Windows can pickle it.
    """

    def __init__(self, name, severity, seed=0):
        if name not in CORRUPTIONS:
            raise ValueError(f"Unknown corruption '{name}'. Choose from: {list(CORRUPTIONS)}")
        if severity not in SEVERITIES:
            raise ValueError(f"severity must be one of {SEVERITIES}, got {severity!r}")
        self.name = name
        self.severity = severity
        self.seed = seed

    def __call__(self, image):
        generator = torch.Generator().manual_seed(self.seed)
        return CORRUPTIONS[self.name](image, self.severity, generator).clamp(0, 1)



def make_corrupted_transform(image_size, normalize, corruption=None, severity=None, seed=0):
    """Evaluation transform with an optional corruption between ToTensor and Normalize.

    With corruption=None it matches the evaluation transform from make_transforms.
    """
    steps = [transforms.Resize((image_size, image_size)), transforms.ToTensor()]
    if corruption is not None:
        steps.append(Corrupt(corruption, severity, seed))
    stats = get_normalization_stats(normalize)
    if stats is not None:
        steps.append(transforms.Normalize(*stats))
    return transforms.Compose(steps)