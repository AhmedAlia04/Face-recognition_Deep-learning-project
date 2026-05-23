# Face Recognition — Deep Learning Pipeline

A production-ready face recognition system built on a **Siamese Network + Triplet Loss** architecture,
with optional **ArcFace** loss for state-of-the-art accuracy.

---

## Architecture Overview

```
Input Image (224×224)
       │
       ▼
 MobileNetV2 Backbone  ←── ImageNet pre-trained weights
 (shared weights across all branches)
       │
       ▼
 Projection Neck
 Linear(1280→512) → BN → ReLU → Dropout(0.3) → Linear(512→128)
       │
       ▼
  L2 Normalisation  →  128-d unit-sphere embedding
       │
  ┌────┴────┐
  │         │
Triplet   ArcFace
  Loss      Loss  (optional, for closed-set classification)
```

**Key design decisions:**
| Choice | Why |
|---|---|
| MobileNetV2 backbone | Lightweight, fast, excellent transfer learning from ImageNet |
| 128-d L2-norm embedding | FaceNet standard; enables direct cosine similarity |
| Triplet loss + margin=0.3 | Metric learning; works without class labels at inference |
| Semi-hard mining | Avoids collapsed loss; more stable than random mining |
| ArcFace (optional) | +2–3% accuracy for closed-set; uses angular margin |

---

## Project Structure

```
face_recognition/
├── model.py          # EmbeddingNetwork, SiameseFaceNet, TripletLoss, ArcFaceLoss
├── dataset.py        # TripletFaceDataset, VerificationDataset, augmentation pipelines
├── train.py          # Full training loop, LR schedule, ROC evaluation, checkpointing
├── inference.py      # FaceGallery, FaceRecognizer (1:1 verify + 1:N identify)
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Prepare your dataset
```
data/
  train/
    person_001/   ← ≥2 images per folder
      img1.jpg
      img2.jpg
    person_002/
      ...
  val/
    (same structure)
```

### 3. Train
```bash
python train.py
```

Edit the `TrainConfig` at the bottom of `train.py` to change hyperparameters.

### 4. Inference — verify two faces
```bash
python inference.py \
  --checkpoint checkpoints/best_model.pt \
  --verify alice1.jpg alice2.jpg
```

### 5. Inference — enroll + identify
```bash
python inference.py \
  --checkpoint checkpoints/best_model.pt \
  --enroll Alice data/alice.jpg \
  --enroll Bob   data/bob.jpg \
  --identify data/unknown.jpg \
  --threshold 0.5
```

---

## Programmatic API

```python
from inference import FaceRecognizer

rec = FaceRecognizer.from_checkpoint("checkpoints/best_model.pt", threshold=0.5)

# Enroll identities (accepts path, PIL Image, or numpy array)
rec.enroll("Alice", "alice.jpg")
rec.enroll("Bob",   "bob.jpg")

# 1:N identification
results = rec.identify("unknown.jpg", top_k=3)
# → [("Alice", 0.87), ("Bob", 0.42), ...]

# 1:1 verification
is_same, score = rec.verify("probe.jpg", "gallery.jpg")
# → (True, 0.83)
```

---

## Evaluation Metrics

The model is evaluated using:
- **TAR @ FAR=1%** (True Accept Rate at 1% False Accept Rate) — primary metric
- **TAR @ FAR=0.1%** — stricter threshold
- **ROC curve** with best Youden's-J threshold selection

---

## Hyperparameter Guide

| Param | Default | Notes |
|---|---|---|
| `embedding_dim` | 128 | 64 for speed, 256 for accuracy |
| `margin` | 0.3 | 0.2–0.5 typical range |
| `lr` | 1e-3 | Backbone gets 10× lower LR |
| `batch_size` | 32 | Larger → better hard mining |
| `epochs` | 40 | With cosine annealing |
| `threshold` | 0.5 | Tune per application FAR target |

---

## Training Tips

1. **Start with frozen backbone** for the first 5 epochs, then unfreeze.
2. **Larger batches** improve hard-negative mining quality significantly.
3. Use **ArcFaceLoss** in addition to TripletLoss when you have class labels.
4. For very high accuracy, replace MobileNetV2 with **ResNet-50** or **EfficientNet-B4**.
5. Pre-align faces using a landmark detector (e.g. MTCNN) before training.