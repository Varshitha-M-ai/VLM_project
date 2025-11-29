import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, models
import albumentations as A
from albumentations.pytorch import ToTensorV2
from PIL import Image
import numpy as np

MODEL_PATH = os.path.join(os.path.dirname(__file__), '../models/organ_classifier.pth')


def get_transforms(small_data=False, size=(224, 224)):
    """
    Create image augmentation pipeline.
    Resize is always applied FIRST.
    Augmentation is kept mild to avoid destroying medical features.
    """
    base = [
        A.Resize(height=size[0], width=size[1]),
        A.HorizontalFlip(p=0.5),
        A.RandomBrightnessContrast(p=0.2),
        A.Normalize(),
        ToTensorV2(),
    ]

    # Same pipeline for small-data, but can be extended if needed
    return A.Compose(base)


class AlbumentationsDataset(torch.utils.data.Dataset):
    """
    A wrapper to use Albumentations transforms with torchvision.datasets.ImageFolder.
    """

    def __init__(self, root, transform=None):
        self.dataset = datasets.ImageFolder(root)
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        path, label = self.dataset.samples[idx]
        image = np.array(Image.open(path).convert('RGB'))

        if self.transform:
            image = self.transform(image=image)['image']

        return image, label


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss, correct, total = 0.0, 0, 0

    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * imgs.size(0)
        _, preds = outputs.max(1)
        correct += preds.eq(labels).sum().item()
        total += imgs.size(0)

    return running_loss / total, correct / total


def validate(model, loader, criterion, device):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0

    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)

            outputs = model(imgs)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * imgs.size(0)
            _, preds = outputs.max(1)
            correct += preds.eq(labels).sum().item()
            total += imgs.size(0)

    return running_loss / total, correct / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='data/train', help='Path to training data')
    parser.add_argument('--epochs', type=int, default=None, help='Override epoch count')
    parser.add_argument('--batch-size', type=int, default=None, help='Override batch size')
    parser.add_argument('--small-data', action='store_true', help='Small dataset mode')
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # hyperparameters
    small_data = args.small_data
    batch_size = args.batch_size if args.batch_size else (4 if small_data else 8)
    epochs = args.epochs if args.epochs else (6 if small_data else 20)

    transform = get_transforms(small_data=small_data, size=(224, 224))

    # dataset loading
    dataset = AlbumentationsDataset(args.data, transform=transform)

    if len(dataset) < 2:
        raise RuntimeError("Not enough images in data/train/. Add organ folders with images.")

    # split (80% train / 20% val)
    val_split = 0.2
    val_size = max(1, int(len(dataset) * val_split))
    train_size = len(dataset) - val_size

    train_set, val_set = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=0)

    # -----------------------------------------------------------
    # MODEL: EfficientNet-B0 (torchvision, stable)
    # -----------------------------------------------------------
    model = models.efficientnet_b0(pretrained=True)

    # Freeze feature extractor
    for param in model.features.parameters():
        param.requires_grad = False

    # Replace classifier head
    n_classes = len(dataset.dataset.classes)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, n_classes)

    model = model.to(device)

    # loss + optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.classifier.parameters(), lr=1e-3)

    # training loop
    best_acc = 0.0

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)

        print(
            f"Epoch {epoch}/{epochs} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}"
        )

        # Save the best model
        if val_acc > best_acc:
            best_acc = val_acc
            os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
            torch.save(model.state_dict(), MODEL_PATH)
            print(f"✔ Best model saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
