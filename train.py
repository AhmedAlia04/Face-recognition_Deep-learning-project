"""
Training & Evaluation Loop
- Cosine-annealing LR schedule
- Hard-negative mining for stable triplet training
- ROC / TAR@FAR evaluation each epoch
- Checkpoint saving (best val TAR@FAR=1e-3)
"""

import os
import time
import logging
from pathlib import Path

import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
import numpy as np
from sklearn.metrics import roc_curve

from model import SiameseFaceNet, TripletLoss
from dataset import build_dataloaders

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ─────────────────────────────────────────────
#  Config dataclass
# ─────────────────────────────────────────────
from dataclasses import dataclass, field

@dataclass
class TrainConfig:
    train_root: str    = "data/train"
    val_root:   str    = "data/val"
    output_dir: str    = "checkpoints"

    # Architecture
    embedding_dim: int = 128
    pretrained:    bool = True

    # Triplet loss
    margin: float = 0.3

    # Optimiser
    lr:           float = 1e-3
    weight_decay: float = 5e-4
    epochs:       int   = 40
    batch_size:   int   = 32
    num_workers:  int   = 4

    # Scheduler
    eta_min: float = 1e-6

    image_size: int = 224
    seed:       int = 42


# ─────────────────────────────────────────────
#  Hard Triplet Mining (semi-hard)
# ─────────────────────────────────────────────
def mine_hard_triplets(embeddings: torch.Tensor, labels: torch.Tensor, margin: float):
    """
    Semi-hard mining: for each anchor, find the hardest positive
    and the semi-hard negative (d_neg > d_pos but < d_pos + margin).
    Returns mean triplet loss over valid triplets.
    """
    dist_mat = torch.cdist(embeddings, embeddings, p=2) ** 2  # squared L2

    loss_total = torch.tensor(0.0, device=embeddings.device)
    n_valid = 0

    for i in range(len(labels)):
        label_i = labels[i]
        pos_mask = (labels == label_i)
        neg_mask = ~pos_mask
        pos_mask[i] = False  # exclude self

        if pos_mask.sum() == 0 or neg_mask.sum() == 0:
            continue

        d_pos = dist_mat[i][pos_mask].max()   # hardest positive

        # Semi-hard negatives: d_neg in (d_pos, d_pos + margin)
        d_negs = dist_mat[i][neg_mask]
        semi_hard = d_negs[(d_negs > d_pos) & (d_negs < d_pos + margin)]

        if semi_hard.numel() > 0:
            d_neg = semi_hard.min()
        else:
            d_neg = d_negs.min()       # fall back to hardest negative

        loss_total += torch.relu(d_pos - d_neg + margin)
        n_valid += 1

    return loss_total / max(n_valid, 1)


# ─────────────────────────────────────────────
#  Verification evaluation (ROC)
# ─────────────────────────────────────────────
@torch.no_grad()
def evaluate(model, val_loader, device) -> dict:
    model.eval()
    sims, gts = [], []

    for img1, img2, labels in val_loader:
        img1, img2 = img1.to(device), img2.to(device)
        e1 = model.encoder(img1)
        e2 = model.encoder(img2)
        # Cosine similarity ∈ [-1, 1]; higher = more similar
        sim = torch.sum(e1 * e2, dim=1).cpu().numpy()
        sims.extend(sim.tolist())
        gts.extend(labels.numpy().tolist())

    sims = np.array(sims)
    gts  = np.array(gts)

    fpr, tpr, thresholds = roc_curve(gts, sims)

    # TAR (True Accept Rate) at FAR = 0.1%, 1%
    tar_at = {}
    for target_far in [0.001, 0.01]:
        idx = np.searchsorted(fpr, target_far)
        tar_at[f"TAR@FAR={target_far}"] = float(tpr[min(idx, len(tpr) - 1)])

    # Best threshold (Youden's J)
    j = tpr - fpr
    best_idx = np.argmax(j)
    tar_at["best_threshold"] = float(thresholds[best_idx])
    tar_at["best_TAR"]       = float(tpr[best_idx])
    tar_at["best_FAR"]       = float(fpr[best_idx])

    return tar_at


# ─────────────────────────────────────────────
#  Main training loop
# ─────────────────────────────────────────────
def train(cfg: TrainConfig):
    torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Device: {device}")

    Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)

    # ── Data ──────────────────────────────────
    train_loader, val_loader = build_dataloaders(
        cfg.train_root, cfg.val_root,
        image_size=cfg.image_size,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
    )
    log.info(f"Train batches: {len(train_loader)} | Val pairs: {len(val_loader.dataset)}")

    # ── Model ─────────────────────────────────
    model = SiameseFaceNet(cfg.embedding_dim, cfg.pretrained).to(device)
    criterion = TripletLoss(margin=cfg.margin)

    # Two-phase LR: fine-tune backbone at lower rate
    optimizer = optim.AdamW([
        {"params": model.encoder.features.parameters(), "lr": cfg.lr * 0.1},
        {"params": model.encoder.neck.parameters(),     "lr": cfg.lr},
    ], weight_decay=cfg.weight_decay)

    scheduler = CosineAnnealingLR(
        optimizer, T_max=cfg.epochs, eta_min=cfg.eta_min
    )

    best_tar = 0.0
    history  = []

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        epoch_loss = 0.0
        t0 = time.time()

        for batch_idx, (anchor, positive, negative, labels) in enumerate(train_loader):
            anchor   = anchor.to(device)
            positive = positive.to(device)
            negative = negative.to(device)

            optimizer.zero_grad()

            # Standard triplet forward pass
            z_a, z_p, z_n = model(anchor, positive, negative)
            loss = criterion(z_a, z_p, z_n)

            # Also add hard-mining loss from the mixed batch embeddings
            all_emb = torch.cat([z_a, z_p, z_n], dim=0)
            rep     = labels.shape[0]
            all_lbl = torch.cat([labels, labels, labels + 10000], dim=0).to(device)
            hard_loss = mine_hard_triplets(all_emb, all_lbl, cfg.margin)

            total_loss = loss + 0.5 * hard_loss
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            epoch_loss += total_loss.item()

        scheduler.step()
        avg_loss = epoch_loss / len(train_loader)
        elapsed  = time.time() - t0

        # ── Evaluate ──────────────────────────
        metrics = evaluate(model, val_loader, device)
        tar_1pct = metrics["TAR@FAR=0.01"]

        log.info(
            f"Epoch {epoch:03d}/{cfg.epochs} | "
            f"loss={avg_loss:.4f} | "
            f"TAR@FAR1%={tar_1pct:.4f} | "
            f"TAR@FAR0.1%={metrics['TAR@FAR=0.001']:.4f} | "
            f"best_thresh={metrics['best_threshold']:.4f} | "
            f"LR={scheduler.get_last_lr()[0]:.2e} | "
            f"{elapsed:.1f}s"
        )

        history.append({
            "epoch": epoch,
            "loss":  avg_loss,
            **metrics,
        })

        # ── Checkpoint ────────────────────────
        if tar_1pct > best_tar:
            best_tar = tar_1pct
            ckpt_path = Path(cfg.output_dir) / "best_model.pt"
            torch.save({
                "epoch":          epoch,
                "model_state":    model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "config":         cfg.__dict__,
                "metrics":        metrics,
            }, ckpt_path)
            log.info(f"  ✔ Saved best checkpoint → {ckpt_path}")

    log.info(f"Training complete. Best TAR@FAR1% = {best_tar:.4f}")
    return model, history


if __name__ == "__main__":
    cfg = TrainConfig(
        train_root   = "data/train",
        val_root     = "data/val",
        output_dir   = "checkpoints",
        embedding_dim = 128,
        epochs       = 10,
        batch_size   = 16,
        lr           = 1e-3,
        margin       = 0.3,
    )
    train(cfg)