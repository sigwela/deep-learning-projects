"""
TRAINING SCRIPT
---------------
Runs training and saves a trained model.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from data import get_dataloader
from model import build_model
from config import MODEL_PATH

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

train_loader, train_ds = get_dataloader('data/train', True)
model = build_model().to(DEVICE)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.classifier.parameters(), lr=1e-3)

for epoch in range(5):
    model.train()
    for imgs, labels in train_loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        loss = criterion(model(imgs), labels)
        loss.backward()
        optimizer.step()
    print(f'Epoch {epoch+1} complete')

torch.save(model.state_dict(), MODEL_PATH)
print('✅ Model saved')
