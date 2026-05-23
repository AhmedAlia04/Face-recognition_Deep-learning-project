"""
Dataset — Triplet Sampler & Augmentation Pipeline

Folder structure expected:
    dataset_root/
        person_001/
            img_001.jpg
            img_002.jpg
        person_002/
            ...

The TripletFaceDataset randomly samples (anchor, positive, negative) triplets
on-the-fly each epoch, giving the model virtually unlimited variety.
"""

import os
import random
from pathlib import Path
from typing import Tuple, Dict, List

from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


# ─────────────────────────────────────────────
#  Augmentation pipelines
# ─────────────────────────────────────────────
def get_transforms(split: str = "train", image_size: int = 224):
    """Return train or val transform pipeline."""

    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std  = [0.229, 0.224, 0.225]

    if split == "train":
        return transforms.Compose([
            transforms.Resize((image_size + 20, image_size + 20)),
            transforms.RandomCrop(image_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(
                brightness=0.3, contrast=0.3,
                saturation=0.2, hue=0.05
            ),
            transforms.RandomGrayscale(p=0.05),
            transforms.RandomRotation(degrees=10),
            transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5)),
            transforms.ToTensor(),
            transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
            transforms.RandomErasing(p=0.2, scale=(0.02, 0.1)),
        ])
    else:   # val / test
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
        ])


# ─────────────────────────────────────────────
#  Triplet Dataset
# ─────────────────────────────────────────────
class TripletFaceDataset(Dataset):
    """
    Yields (anchor, positive, negative) image triplets.
    Each person folder must contain ≥ 2 images.
    """

    def __init__(
        self,
        root: str,
        transform=None,
        min_images_per_class: int = 2,
    ):
        self.root = Path(root)
        self.transform = transform

        # Build label → [paths] map
        self.label_to_paths: Dict[int, List[Path]] = {}
        self.label_to_name: Dict[int, str] = {}

        for label, person_dir in enumerate(sorted(self.root.iterdir())):
            if not person_dir.is_dir():
                continue
            imgs = [
                p for p in person_dir.iterdir()
                if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
            ]
            if len(imgs) >= min_images_per_class:
                self.label_to_paths[label] = imgs
                self.label_to_name[label] = person_dir.name

        self.labels = list(self.label_to_paths.keys())
        assert len(self.labels) >= 2, "Need at least 2 identity classes."

        # Flat list of all images + their labels (for epoch length)
        self.samples: List[Tuple[Path, int]] = [
            (p, lbl)
            for lbl, paths in self.label_to_paths.items()
            for p in paths
        ]

    def __len__(self) -> int:
        return len(self.samples)

    def _load(self, path: Path) -> torch.Tensor:
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img

    def __getitem__(self, idx: int):
        anchor_path, anchor_label = self.samples[idx]

        # Positive: different image of the same person
        positive_path = random.choice([
            p for p in self.label_to_paths[anchor_label]
            if p != anchor_path
        ])

        # Negative: any image from a different person
        neg_label = random.choice([l for l in self.labels if l != anchor_label])
        negative_path = random.choice(self.label_to_paths[neg_label])

        return (
            self._load(anchor_path),
            self._load(positive_path),
            self._load(negative_path),
            anchor_label,
        )


# ─────────────────────────────────────────────
#  Verification Dataset  (for eval / demo)
# ─────────────────────────────────────────────
class VerificationDataset(Dataset):
    """
    Yields (img1, img2, same_person_flag) pairs for ROC evaluation.
    Builds balanced positive/negative pairs automatically.
    """

    def __init__(self, root: str, transform=None, num_pairs: int = 2000):
        self.transform = transform
        dataset = TripletFaceDataset(root, transform=None)
        self.pairs: List[Tuple[Path, Path, int]] = []

        half = num_pairs // 2
        labels = dataset.labels

        # Positive pairs
        for _ in range(half):
            lbl = random.choice(labels)
            paths = dataset.label_to_paths[lbl]
            if len(paths) < 2:
                continue
            a, b = random.sample(paths, 2)
            self.pairs.append((a, b, 1))

        # Negative pairs
        for _ in range(half):
            lbl_a, lbl_b = random.sample(labels, 2)
            a = random.choice(dataset.label_to_paths[lbl_a])
            b = random.choice(dataset.label_to_paths[lbl_b])
            self.pairs.append((a, b, 0))

        random.shuffle(self.pairs)

    def __len__(self) -> int:
        return len(self.pairs)

    def _load(self, path: Path) -> torch.Tensor:
        img = Image.open(path).convert("RGB")
        return self.transform(img) if self.transform else transforms.ToTensor()(img)

    def __getitem__(self, idx: int):
        a, b, label = self.pairs[idx]
        return self._load(a), self._load(b), torch.tensor(label, dtype=torch.float32)


# ─────────────────────────────────────────────
#  Helper: build DataLoaders
# ─────────────────────────────────────────────
def build_dataloaders(
    train_root: str,
    val_root: str,
    image_size: int = 224,
    batch_size: int = 32,
    num_workers: int = 4,
):
    train_ds = TripletFaceDataset(
        train_root, transform=get_transforms("train", image_size)
    )
    val_ds = VerificationDataset(
        val_root, transform=get_transforms("val", image_size)
    )

    train_loader = DataLoader(
        train_ds, batch_size=batch_size,
        shuffle=True, num_workers=num_workers, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size,
        shuffle=False, num_workers=num_workers, pin_memory=True
    )
    return train_loader, val_loader