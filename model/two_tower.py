"""Two-tower dot-product scoring model."""

from __future__ import annotations

import numpy as np

from config import Config
from model.projector import Projector


class TwoTower:
    """Project prepared vectors and score positive and negative pairs."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.use_projector = bool(cfg.use_projector)
        if self.use_projector:
            self.user_proj = Projector(cfg.user_dim, cfg.emb_dim, seed=42)
            self.item_proj = Projector(cfg.item_dim, cfg.emb_dim, seed=43)
        self.global_bias = np.float32(0.0)

    def user_vector(self, user_vec: np.ndarray) -> np.ndarray:
        """Map a user vector to the shared embedding space."""
        array = np.asarray(user_vec, dtype=np.float32)
        if self.use_projector:
            return self.user_proj.forward(array)
        if array.shape[-1] != self.cfg.emb_dim:
            raise ValueError("without a projector, vector width must equal emb_dim")
        return array

    def item_vector(self, item_vec: np.ndarray) -> np.ndarray:
        """Map an item vector to the shared embedding space."""
        array = np.asarray(item_vec, dtype=np.float32)
        if self.use_projector:
            return self.item_proj.forward(array)
        if array.shape[-1] != self.cfg.emb_dim:
            raise ValueError("without a projector, vector width must equal emb_dim")
        return array

    def forward(
        self,
        user_vecs: np.ndarray,
        pos_vecs: np.ndarray,
        neg_vecs: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, tuple]:
        """Compute positive and negative dot-product logits."""
        u = (
            np.asarray([self.user_vector(x) for x in user_vecs], dtype=np.float32)
            if self.use_projector
            else np.asarray(user_vecs, dtype=np.float32)
        )
        p = (
            np.asarray([self.item_vector(x) for x in pos_vecs], dtype=np.float32)
            if self.use_projector
            else np.asarray(pos_vecs, dtype=np.float32)
        )
        n = (
            np.asarray(
                [[self.item_vector(x) for x in row] for row in neg_vecs],
                dtype=np.float32,
            )
            if self.use_projector
            else np.asarray(neg_vecs, dtype=np.float32)
        )
        pos_logits = np.sum(u * p, axis=1, dtype=np.float32) + self.global_bias
        neg_logits = np.einsum("bd,bkd->bk", u, n) + self.global_bias
        cache = (u, p, n, np.asarray(user_vecs, dtype=np.float32),
                 np.asarray(pos_vecs, dtype=np.float32),
                 np.asarray(neg_vecs, dtype=np.float32))
        return pos_logits.astype(np.float32), neg_logits.astype(np.float32), cache

    def backward(
        self,
        cache: tuple,
        grad_pos: np.ndarray,
        grad_neg: np.ndarray,
        lr: float,
    ) -> None:
        """Apply gradients through the dot product and optional projectors."""
        u, p, n, raw_users, raw_pos, raw_neg = cache
        grad_pos = np.asarray(grad_pos, dtype=np.float32)
        grad_neg = np.asarray(grad_neg, dtype=np.float32)

        # Gradient for u: dL/du = sum over positives grad_pos*p
        # plus sum over negatives grad_neg*n.
        grad_u = grad_pos[:, None] * p + np.einsum("bk,bkd->bd", grad_neg, n)
        grad_p = grad_pos[:, None] * u
        grad_n = grad_neg[:, :, None] * u[:, None, :]

        if self.use_projector:
            self.user_proj.backward(raw_users, grad_u, lr)
            self.item_proj.backward(raw_pos, grad_p, lr)
            flat_raw_neg = raw_neg.reshape(-1, raw_neg.shape[-1])
            flat_grad_neg = grad_n.reshape(-1, grad_n.shape[-1])
            self.item_proj.backward(flat_raw_neg, flat_grad_neg, lr)

        bias_gradient = (
            grad_pos.sum(dtype=np.float32)
            + grad_neg.sum(dtype=np.float32)
        )
        self.global_bias -= np.float32(lr) * np.float32(bias_gradient)