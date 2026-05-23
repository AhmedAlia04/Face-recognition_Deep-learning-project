"""
Face Recognition Model — Deep Learning Pipeline
Architecture: Siamese Network with FaceNet-style Embedding + Triplet Loss
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


# ─────────────────────────────────────────────
#  1.  Backbone  (MobileNetV2 pre-trained)
# ─────────────────────────────────────────────
class EmbeddingNetwork(nn.Module):
    """
    Extracts a 128-d L2-normalised face embedding.
    Uses MobileNetV2 as a lightweight, pre-trained backbone
    and replaces the classifier head with a projection neck.
    """

    def __init__(self, embedding_dim: int = 128, pretrained: bool = True):
        super().__init__()
        backbone = models.mobilenet_v2(
            weights=models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        )
        # Keep all feature layers; drop the original classifier
        self.features = backbone.features           # output: (B, 1280, 7, 7) for 224px input

        # Projection neck
        self.neck = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),               # (B, 1280, 1, 1)
            nn.Flatten(),                           # (B, 1280)
            nn.Linear(1280, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, embedding_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.neck(x)
        return F.normalize(x, p=2, dim=1)          # ← L2 normalise → unit sphere


# ─────────────────────────────────────────────
#  2.  Siamese wrapper  (shares the backbone)
# ─────────────────────────────────────────────
class SiameseFaceNet(nn.Module):
    """
    Wraps EmbeddingNetwork so that it can receive
    (anchor, positive, negative) triplets in one forward pass.
    """

    def __init__(self, embedding_dim: int = 128, pretrained: bool = True):
        super().__init__()
        self.encoder = EmbeddingNetwork(embedding_dim, pretrained)

    def forward(
        self,
        anchor: torch.Tensor,
        positive: torch.Tensor | None = None,
        negative: torch.Tensor | None = None,
    ):
        z_a = self.encoder(anchor)
        if positive is None and negative is None:
            return z_a                              # inference mode
        z_p = self.encoder(positive)
        z_n = self.encoder(negative)
        return z_a, z_p, z_n


# ─────────────────────────────────────────────
#  3.  Triplet Loss  (online / offline)
# ─────────────────────────────────────────────
class TripletLoss(nn.Module):
    """
    ||f(a) - f(p)||² + margin  ≤  ||f(a) - f(n)||²

    margin: minimum separation between positive and negative pairs.
    reduction: 'mean' | 'sum' | 'none'
    """

    def __init__(self, margin: float = 0.3, reduction: str = "mean"):
        super().__init__()
        self.margin = margin
        self.reduction = reduction

    def forward(
        self,
        anchor: torch.Tensor,
        positive: torch.Tensor,
        negative: torch.Tensor,
    ) -> torch.Tensor:
        d_pos = torch.sum((anchor - positive) ** 2, dim=1)   # ||a-p||²
        d_neg = torch.sum((anchor - negative) ** 2, dim=1)   # ||a-n||²
        loss = F.relu(d_pos - d_neg + self.margin)

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


# ─────────────────────────────────────────────
#  4.  ArcFace loss  (optional, state-of-the-art)
# ─────────────────────────────────────────────
class ArcFaceLoss(nn.Module):
    """
    ArcFace: Additive Angular Margin Loss for Deep Face Recognition (CVPR 2019).
    Maximises the decision boundary margin in the angular space.

    Args:
        in_features  : embedding dimension
        num_classes  : number of identity classes
        s            : feature scale (norm of the output sphere)
        m            : additive angular margin (radians)
    """

    def __init__(
        self,
        in_features: int = 128,
        num_classes: int = 1000,
        s: float = 64.0,
        m: float = 0.5,
    ):
        super().__init__()
        import math
        self.s = s
        self.m = m
        self.cos_m = math.cos(m)
        self.sin_m = math.sin(m)
        self.th = math.cos(math.pi - m)
        self.mm = math.sin(math.pi - m) * m

        self.weight = nn.Parameter(torch.FloatTensor(num_classes, in_features))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        import math
        # Cosine similarity between embeddings and class centres
        cosine = F.linear(embeddings, F.normalize(self.weight))
        sine = torch.sqrt(torch.clamp(1.0 - cosine ** 2, 1e-9, 1.0))

        phi = cosine * self.cos_m - sine * self.sin_m          # cos(θ + m)
        phi = torch.where(cosine > self.th, phi, cosine - self.mm)

        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1).long(), 1)

        output = one_hot * phi + (1.0 - one_hot) * cosine
        output *= self.s
        return F.cross_entropy(output, labels)