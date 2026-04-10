"""
INFERENCE SCRIPT
----------------
Loads trained model and predicts a single image.
"""

import argparse, torch
from PIL import Image
from torchvision import transforms
from model import build_model
from config import MODEL_PATH, CLASSES, IMG_SIZE

parser = argparse.ArgumentParser()
parser.add_argument('--image', required=True)
args = parser.parse_args()

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

model = build_model().to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()

transform = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.ToTensor()
])

img = Image.open(args.image).convert('RGB')
x = transform(img).unsqueeze(0).to(DEVICE)

with torch.no_grad():
    pred = model(x).argmax(1).item()

print('Prediction:', CLASSES[pred])
