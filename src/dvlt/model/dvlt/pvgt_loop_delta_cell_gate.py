"""Reweight terminal PVGT spatial cells using DVLT loop-state movement."""
from __future__ import annotations
import torch
import torch.nn.functional as F
from torch import Tensor, nn


class LoopDeltaCellGate(nn.Module):
    """One 768-to-12 projection (9,216 parameters), initialized as identity."""
    def __init__(self, dim: int = 768, cells: int = 12, source: str = "delta"):
        super().__init__()
        if source not in ("delta", "terminal"):
            raise ValueError(source)
        self.dim = int(dim)
        self.cells = int(cells)
        self.source = source
        self.proj = nn.Linear(dim, cells, bias=False)
        nn.init.zeros_(self.proj.weight)
        self.last_stats = None

    def forward(self, messages: Tensor, final: Tensor, previous: Tensor) -> Tensor:
        if messages.shape[:-2] != final.shape[:-1] or final.shape != previous.shape:
            raise RuntimeError("gate state shape")
        if messages.shape[-2] != self.cells or final.shape[-1] != self.dim:
            raise RuntimeError("gate dimensions")
        state = final - previous if self.source == "delta" else final
        state = F.layer_norm(state.float().detach(), (self.dim,))
        logits = self.proj(state).clamp(-2.0, 2.0)
        weight = F.softmax(logits, dim=-1) * self.cells
        with torch.no_grad():
            self.last_stats = {
                "cell_weight_std": float(weight.std(dim=-1).mean()),
                "cell_weight_max": float(weight.max(dim=-1).values.mean()),
                "state_rms": float(state.square().mean().sqrt()),
            }
        return messages * weight.to(messages.dtype).unsqueeze(-1)
