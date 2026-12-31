"""Small residual adapter over frozen recurrent DVLT trajectory features."""
from __future__ import annotations

import torch
from torch import nn


class RecurrentTrajectorySideAdapter(nn.Module):
    """Map a few recurrent states to a zero-initialized final-token residual."""

    def __init__(self, embed_dim: int = 768, hidden_dim: int = 128, history_steps=(2, 5, 10),
                 readout_mode: str = "trajectory"):
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.hidden_dim = int(hidden_dim)
        self.history_steps = tuple(int(i) for i in history_steps)
        self.readout_mode = str(readout_mode)
        if not self.history_steps or tuple(sorted(set(self.history_steps))) != self.history_steps:
            raise ValueError("history_steps must be a nonempty, strictly increasing sequence")
        if self.readout_mode not in {"trajectory", "final_only", "mean_only"}:
            raise ValueError(f"unknown readout_mode: {self.readout_mode}")
        expected = 1 if self.readout_mode == "final_only" else 3
        if len(self.history_steps) != expected:
            raise ValueError(f"{self.readout_mode} requires {expected} captured history states")
        # All three controls retain the same three-slot 3*D -> hidden -> D MLP.
        input_dim = self.embed_dim * 3
        self.norm = nn.LayerNorm(input_dim)
        self.down = nn.Linear(input_dim, self.hidden_dim)
        self.activation = nn.GELU()
        self.up = nn.Linear(self.hidden_dim, self.embed_dim)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, trajectory, final_features):
        if len(trajectory) != len(self.history_steps):
            raise ValueError(f"expected {len(self.history_steps)} trajectory states, got {len(trajectory)}")
        if self.readout_mode == "final_only":
            slots = (trajectory[0], trajectory[0], trajectory[0])
        elif self.readout_mode == "mean_only":
            mean_state = torch.stack(tuple(trajectory), dim=0).mean(dim=0)
            slots = (mean_state, mean_state, mean_state)
        else:
            slots = tuple(trajectory)
        hidden = torch.cat(slots, dim=-1)
        residual = self.up(self.activation(self.down(self.norm(hidden))))
        return final_features + residual.to(dtype=final_features.dtype)
