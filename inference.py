"""
Inference Engine — Face Recognition
Supports:
  • 1:1 Verification   – "Are these the same person?"
  • 1:N Identification – "Who is this person?"
  • Gallery management – add / remove identities at runtime
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from model import EmbeddingNetwork

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────
#  Pre-processing for a single face crop
# ─────────────────────────────────────────────
_INFERENCE_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])


def preprocess_image(img_or_path) -> torch.Tensor:
    """Accept a file path, PIL Image, or numpy array; return a 1×3×224×224 tensor."""
    if isinstance(img_or_path, (str, Path)):
        img = Image.open(img_or_path).convert("RGB")
    elif isinstance(img_or_path, np.ndarray):
        img = Image.fromarray(img_or_path).convert("RGB")
    elif isinstance(img_or_path, Image.Image):
        img = img_or_path.convert("RGB")
    else:
        raise TypeError(f"Unsupported type: {type(img_or_path)}")
    return _INFERENCE_TRANSFORM(img).unsqueeze(0)   # (1, 3, 224, 224)


# ─────────────────────────────────────────────
#  Gallery — in-memory identity store
# ─────────────────────────────────────────────
class FaceGallery:
    """
    Stores named face embeddings.
    • Multi-shot: if you add several images for one identity,
      the gallery uses the mean embedding (centroid).
    """

    def __init__(self):
        self._embeddings: dict[str, np.ndarray] = {}   # name → 128-d mean vector

    def add(self, name: str, embedding: np.ndarray):
        embedding = embedding.flatten()
        embedding = embedding / (np.linalg.norm(embedding) + 1e-9)
        if name in self._embeddings:
            # Running average (equal weight for simplicity)
            prev = self._embeddings[name]
            merged = (prev + embedding) / 2.0
            self._embeddings[name] = merged / (np.linalg.norm(merged) + 1e-9)
        else:
            self._embeddings[name] = embedding

    def remove(self, name: str):
        self._embeddings.pop(name, None)

    def __len__(self):
        return len(self._embeddings)

    def names(self):
        return list(self._embeddings.keys())

    def matrix(self) -> tuple[list[str], np.ndarray]:
        """Returns (names_list, stacked_matrix) shape (N, D)."""
        names = list(self._embeddings.keys())
        mat   = np.stack([self._embeddings[n] for n in names], axis=0)
        return names, mat


# ─────────────────────────────────────────────
#  Main recogniser class
# ─────────────────────────────────────────────
class FaceRecognizer:
    """
    High-level API for face recognition.

    Usage
    -----
    rec = FaceRecognizer.from_checkpoint("checkpoints/best_model.pt")
    rec.enroll("Alice", "alice_photo.jpg")
    rec.enroll("Bob",   "bob_photo.jpg")

    # Identification
    name, score = rec.identify("unknown.jpg")

    # Verification
    is_same, score = rec.verify("probe.jpg", "alice_photo.jpg", threshold=0.5)
    """

    def __init__(
        self,
        model: EmbeddingNetwork,
        device: torch.device | None = None,
        threshold: float = 0.5,
    ):
        self.device    = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model     = model.to(self.device).eval()
        self.gallery   = FaceGallery()
        self.threshold = threshold

    # ── Factory ───────────────────────────────
    @classmethod
    def from_checkpoint(cls, ckpt_path: str, threshold: float = 0.5) -> "FaceRecognizer":
        ckpt   = torch.load(ckpt_path, map_location="cpu")
        config = ckpt.get("config", {})
        emb_dim = config.get("embedding_dim", 128)
        model  = EmbeddingNetwork(embedding_dim=emb_dim, pretrained=False)
        model.load_state_dict(ckpt["model_state"])
        log.info(f"Loaded checkpoint from epoch {ckpt.get('epoch', '?')}.")
        return cls(model, threshold=threshold)

    # ── Embedding ─────────────────────────────
    @torch.no_grad()
    def embed(self, img_or_path) -> np.ndarray:
        tensor = preprocess_image(img_or_path).to(self.device)
        emb    = self.model(tensor)           # (1, D) — already L2 normalised
        return emb.cpu().numpy().flatten()

    # ── Gallery management ────────────────────
    def enroll(self, name: str, img_or_path):
        """Add / update an identity in the gallery."""
        emb = self.embed(img_or_path)
        self.gallery.add(name, emb)
        log.info(f"Enrolled '{name}'. Gallery size: {len(self.gallery)}")

    def remove(self, name: str):
        self.gallery.remove(name)

    # ── 1:1 Verification ──────────────────────
    def verify(
        self,
        img1,
        img2,
        threshold: Optional[float] = None,
    ) -> tuple[bool, float]:
        """
        Returns (is_same_person: bool, cosine_similarity: float).
        similarity ∈ [-1, 1]; higher = more likely same person.
        """
        thr = threshold if threshold is not None else self.threshold
        e1  = self.embed(img1)
        e2  = self.embed(img2)
        sim = float(np.dot(e1, e2))   # both L2-normalised → cosine sim
        return sim >= thr, sim

    # ── 1:N Identification ────────────────────
    def identify(
        self,
        img_or_path,
        threshold: Optional[float] = None,
        top_k: int = 1,
    ) -> list[tuple[str, float]]:
        """
        Returns a sorted list of (name, similarity) tuples (highest first).
        If the top-1 similarity is below `threshold`, first entry is ("unknown", score).
        """
        if len(self.gallery) == 0:
            raise RuntimeError("Gallery is empty. Call enroll() first.")

        thr   = threshold if threshold is not None else self.threshold
        probe = self.embed(img_or_path)                   # (D,)
        names, matrix = self.gallery.matrix()             # (N, D)
        sims  = matrix @ probe                            # cosine similarities (N,)

        sorted_idx = np.argsort(sims)[::-1][:top_k]
        results = [(names[i], float(sims[i])) for i in sorted_idx]

        if results[0][1] < thr:
            results[0] = ("unknown", results[0][1])

        return results

    # ── Batch embedding (useful for indexing) ─
    @torch.no_grad()
    def embed_batch(self, images: list) -> np.ndarray:
        tensors = torch.cat([preprocess_image(img) for img in images], dim=0)
        tensors = tensors.to(self.device)
        embs    = self.model(tensors)
        return embs.cpu().numpy()


# ─────────────────────────────────────────────
#  CLI  demo
# ─────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Face recognition inference demo")
    parser.add_argument("--checkpoint", required=True, help="Path to best_model.pt")
    parser.add_argument("--enroll",     nargs=2, metavar=("NAME", "IMAGE"),
                        action="append", default=[], help="Enroll a person (repeatable)")
    parser.add_argument("--identify",   metavar="IMAGE",
                        help="Identify a probe image")
    parser.add_argument("--verify",     nargs=2, metavar=("IMG1", "IMG2"),
                        help="Verify two face images")
    parser.add_argument("--threshold",  type=float, default=0.5)
    args = parser.parse_args()

    rec = FaceRecognizer.from_checkpoint(args.checkpoint, threshold=args.threshold)

    for name, img_path in args.enroll:
        rec.enroll(name, img_path)

    if args.identify:
        results = rec.identify(args.identify, top_k=3)
        print("\nIdentification results:")
        for rank, (name, score) in enumerate(results, 1):
            print(f"  #{rank}  {name:<20}  similarity={score:.4f}")

    if args.verify:
        is_same, score = rec.verify(*args.verify)
        label = "✔ SAME person" if is_same else "✘ DIFFERENT persons"
        print(f"\nVerification: {label}  (similarity={score:.4f})")