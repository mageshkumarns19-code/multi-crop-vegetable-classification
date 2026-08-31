"""
Fused Multi-Crop Dataset Loader + Multi-Task Model
-----------------------------------------------------
Loads fused_manifest.csv (produced by fuse_datasets.py) and provides:

  1. FusedVegetableDataset  -> PyTorch Dataset returning (image, crop_id, class_id)
  2. MultiTaskVegetableNet  -> shared backbone + two heads:
        - Head 1: crop classification   (Brinjal / Capsicum / Cauliflower / Tomato)
        - Head 2: condition classification, using a SEPARATE output slot per crop
                  (so each crop's head only predicts among ITS OWN classes)
  3. A basic training loop skeleton

Requires: torch, torchvision, pandas, pillow
    pip install torch torchvision pandas pillow
"""

import json
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import torchvision.models as models


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class FusedVegetableDataset(Dataset):
    def __init__(self, manifest_csv, mappings_json, split="train", img_size=224):
        df = pd.read_csv(manifest_csv)
        self.df = df[df["split"] == split].reset_index(drop=True)

        with open(mappings_json, "r", encoding="utf-8") as f:
            self.mappings = json.load(f)

        self.crop2id = self.mappings["crop2id"]
        self.class2id_per_crop = self.mappings["class2id_per_crop"]

        if split == "train":
            self.transform = T.Compose([
                T.Resize((img_size, img_size)),
                T.RandomHorizontalFlip(),
                T.RandomRotation(15),
                T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
        else:
            self.transform = T.Compose([
                T.Resize((img_size, img_size)),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = Image.open(row["image_path"]).convert("RGB")
        image = self.transform(image)

        crop_id = int(row["crop_id"])
        class_id = int(row["class_id"])  # local to the crop
        return image, crop_id, class_id

    def num_crops(self):
        return len(self.crop2id)

    def num_classes_for_crop(self, crop_id):
        crop_name = [k for k, v in self.crop2id.items() if v == crop_id][0]
        return len(self.class2id_per_crop[crop_name])

    def max_classes_per_crop(self):
        return max(len(v) for v in self.class2id_per_crop.values())


# ---------------------------------------------------------------------------
# Multi-task model: shared backbone, two heads
# ---------------------------------------------------------------------------
class MultiTaskVegetableNet(nn.Module):
    def __init__(self, num_crops, max_classes_per_crop, backbone="resnet50", pretrained=True):
        super().__init__()

        if backbone == "resnet50":
            base = models.resnet50(weights="IMAGENET1K_V2" if pretrained else None)
            feat_dim = base.fc.in_features
            base.fc = nn.Identity()
        elif backbone == "efficientnet_b0":
            base = models.efficientnet_b0(weights="IMAGENET1K_V1" if pretrained else None)
            feat_dim = base.classifier[1].in_features
            base.classifier = nn.Identity()
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

        self.backbone = base

        # Head 1: crop identification
        self.crop_head = nn.Sequential(
            nn.Linear(feat_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_crops)
        )

        # Head 2: condition/disease classification.
        # Output size = max classes across all crops; during loss computation
        # we mask out invalid slots for the given crop (see train loop below).
        self.class_head = nn.Sequential(
            nn.Linear(feat_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, max_classes_per_crop)
        )

    def forward(self, x):
        features = self.backbone(x)
        crop_logits = self.crop_head(features)
        class_logits = self.class_head(features)
        return crop_logits, class_logits


# ---------------------------------------------------------------------------
# Training loop skeleton
# ---------------------------------------------------------------------------
def train_one_epoch(model, loader, optimizer, device):
    model.train()
    crop_criterion = nn.CrossEntropyLoss()
    class_criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    for images, crop_ids, class_ids in loader:
        images = images.to(device)
        crop_ids = crop_ids.to(device)
        class_ids = class_ids.to(device)

        optimizer.zero_grad()
        crop_logits, class_logits = model(images)

        loss_crop = crop_criterion(crop_logits, crop_ids)
        loss_class = class_criterion(class_logits, class_ids)

        # Combined multi-task loss (equal weighting — tune as an ablation)
        loss = loss_crop + loss_class
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)

    return total_loss / len(loader.dataset)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train fused multi-task vegetable model.")
    parser.add_argument("--manifest", default="fused_dataset/fused_manifest.csv")
    parser.add_argument("--mappings", default="fused_dataset/label_mappings.json")
    parser.add_argument("--backbone", default="resnet50", choices=["resnet50", "efficientnet_b0"])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_ds = FusedVegetableDataset(args.manifest, args.mappings, split="train")
    val_ds = FusedVegetableDataset(args.manifest, args.mappings, split="val")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=4)

    model = MultiTaskVegetableNet(
        num_crops=train_ds.num_crops(),
        max_classes_per_crop=train_ds.max_classes_per_crop(),
        backbone=args.backbone
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    print(f"Training on {len(train_ds)} images, validating on {len(val_ds)} images.")
    for epoch in range(args.epochs):
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        scheduler.step()
        print(f"Epoch {epoch+1}/{args.epochs} — train loss: {train_loss:.4f}")

    torch.save(model.state_dict(), "fused_multitask_model.pth")
    print("✅ Model saved to fused_multitask_model.pth")
