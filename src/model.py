"""
MODEL DEFINITION
----------------
EfficientNet-B0 with modified classifier head.
"""

import torch.nn as nn
from torchvision import models
from .config import CLASSES


def build_model():
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    for p in model.parameters():
        p.requires_grad = False
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(CLASSES))
    return model
