"""
DATA LOADING MODULE
-------------------
Handles ImageFolder datasets and DataLoaders.
"""

from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from torchvision import transforms
from .config import IMG_SIZE, BATCH_SIZE


def get_transforms(train=True):
    if train:
        return transforms.Compose([
            transforms.Resize(IMG_SIZE),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
        ])
    return transforms.Compose([
        transforms.Resize(IMG_SIZE),
        transforms.ToTensor(),
    ])


def get_dataloader(path, train=True):
    dataset = ImageFolder(path, transform=get_transforms(train))
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=train)
    return loader, dataset
