import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple


class AttnAlignTokens(nn.Module):
    def __init__(
        self,
        C: int,
        D: int = 128,
        heads: int = 4,
        attn_tau: float = 1.0,
        attn_dropout: float = 0.0,
    ):
        super().__init__()
        self.hx = nn.Sequential(
            nn.LayerNorm(C), nn.Linear(C, D), nn.GELU(), nn.Linear(D, D)
        )
        self.hr = nn.Sequential(
            nn.LayerNorm(C), nn.Linear(C, D), nn.GELU(), nn.Linear(D, D)
        )
        self.mha = nn.MultiheadAttention(
            embed_dim=C, num_heads=heads, dropout=attn_dropout, batch_first=True
        )
        self.attn_tau = attn_tau
        self.tau = 0.07  # your contrastive tau

    def forward(self, tx: torch.Tensor, tr: torch.Tensor):
        """
        tx: [B, T, C]       photo tokens (queries)
        tr: [B, V, T, C]    render tokens
        """
        B, V, T, C = tr.shape

        # --- build keys/values as per-view token summaries ---
        # simple mean; you can swap for CLS pooling if you have it
        K = tr.mean(dim=2)  # [B, V, C]
        Vv = K  # [B, V, C]

        # queries are the photo tokens (optionally temperature-scaled)
        Q = tx if self.attn_tau == 1.0 else tx / max(self.attn_tau, 1e-8)  # [B, T, C]

        # attention over views
        # attn_out: [B, T, C]; attn_w: [B, H, T, V]
        attn_out, attn_w = self.mha(
            Q, K, Vv, need_weights=True, average_attn_weights=False
        )

        # per-view weights: sum over heads and query positions -> [B, V], then softmax
        w_logits = attn_w.sum(dim=1).sum(dim=1)  # [B, V]
        w = torch.softmax(w_logits, dim=1)  # [B, V]

        # embeddings for contrastive loss: mean-pool tokens -> head -> L2 normalize
        zx = F.normalize(self.hx(tx.mean(dim=1)), dim=-1)  # [B, D]
        zr = F.normalize(self.hr(attn_out.mean(dim=1)), dim=-1)  # [B, D]

        # gate entropy for logging
        eps = 1e-9
        H = -(w.clamp_min(eps) * w.clamp_min(eps).log()).sum(dim=1).mean()

        aux = {"H": H, "w_views": w}
        return zx, zr, w, aux
