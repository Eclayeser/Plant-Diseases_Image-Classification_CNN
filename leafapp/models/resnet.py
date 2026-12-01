"""Adapt ResNet18 to the dataset's classes."""

from torch import nn
from torchvision import models

from leafapp.config import NUM_CLASSES

def build_resnet18(num_classes=NUM_CLASSES, pretrained=True):
    """Pretrained ResNet18 with the last layer replaced for plant_village 
    classes.

    fc is Linear(512, 1000) for the 1000 ImageNet classes, which is
    replaced with Linear(512, num_classes). The new fc starts with random
    weights and the other layers keep the ImageNet ones.

    Set pretrained=False when loading a checkpoint to skip downloading
    ImageNet weights.
    """
   
    if pretrained:
        weights = models.ResNet18_Weights.DEFAULT
    else:
        weights = None

    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)

    return model