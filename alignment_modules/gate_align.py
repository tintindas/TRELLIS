import torch.nn as nn
import torch.nn.functional as F


class GateAlign(nn.Module):
    def __init__(self, C, D=128):
        super().__init__()
        self.hx = nn.Sequential(
            nn.LayerNorm(C), nn.Linear(C, D), nn.GELU(), nn.Linear(D, D)
        )
        self.hr = nn.Sequential(
            nn.LayerNorm(C), nn.Linear(C, D), nn.GELU(), nn.Linear(D, D)
        )
        self.gate = nn.Sequential(nn.LayerNorm(C), nn.Linear(C, 1))  # per-view score
        self.tau = 0.07  # temperature (also try 0.1–0.2)

    def forward(self, fx, fr):
        """
        fx: [B,C] photo features
        fr: [B,V,C] render features
        returns: zx, zr (normalized projected embeddings), and weights w
        """
        # learned gating over views
        scores = self.gate(fr).squeeze(-1)  # [B,V]
        w = torch.softmax(scores, dim=1)  # [B,V]
        fpool = (w.unsqueeze(-1) * fr).sum(1)  # [B,C]

        # project + normalize
        zx = F.normalize(self.hx(fx), dim=-1)  # [B,D]
        zr = F.normalize(self.hr(fpool), dim=-1)  # [B,D]
        return zx, zr, w
