"""Image corruptions for robustness evaluation, applied to tensors in [0, 1] before normalisation."""
import torch

SEVERITIES = (1, 2, 3)

# One value per severity level (1, 2, 3).
BRIGHTNESS_FACTORS = (0.7, 0.5, 0.3)   # darker; training covered about 0.8 to 1.2


def _brightness(image, severity, generator):
    return image * BRIGHTNESS_FACTORS[severity - 1]


CORRUPTIONS = {
    "brightness": _brightness,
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