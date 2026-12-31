from __future__ import annotations

import math

import torch
from torch import Tensor, nn


class RecurrentAnchorValueGate(nn.Module):
    """Mix the initial and evolving normalized patch states before Global V projection."""

    def __init__(self, dim: int, rank: int = 8, initial_current_fraction: float = 0.99):
        super().__init__()
        if dim <= 0 or rank <= 0 or not 0.0 < initial_current_fraction < 1.0:
            raise ValueError("dim/rank must be positive and initial fraction must lie in (0, 1)")
        self.dim = int(dim)
        self.rank = int(rank)
        self.apply_mode = "full"
        self.terminal_step = 15
        self.down = nn.Linear(2 * dim, rank, bias=True)
        self.up = nn.Linear(rank, dim, bias=True)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.down.bias)
        nn.init.normal_(self.up.weight, mean=0.0, std=1e-4)
        nn.init.constant_(self.up.bias, math.log(initial_current_fraction / (1.0 - initial_current_fraction)))

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def applies(self, step_idx: int | None) -> bool:
        if step_idx is None:
            raise RuntimeError("anchor-value gate requires the recurrent step index")
        if self.apply_mode == "full":
            return True
        if self.apply_mode == "terminal":
            return int(step_idx) == self.terminal_step
        raise ValueError(f"unknown anchor-value apply mode: {self.apply_mode}")

    def mix_input(
        self,
        anchor: Tensor,
        current: Tensor,
        tokens_per_view: int | None,
        special_tokens: int,
    ) -> Tensor:
        if anchor.shape != current.shape or current.shape[-1] != self.dim:
            raise ValueError(
                f"anchor/current must match [B,N,{self.dim}], got {tuple(anchor.shape)} and {tuple(current.shape)}"
            )
        if tokens_per_view is None or tokens_per_view <= 0 or current.shape[1] % tokens_per_view:
            raise ValueError("anchor-value gate requires a valid per-view token layout")
        beta = torch.sigmoid(self.up(torch.nn.functional.gelu(
            self.down(torch.cat((anchor.float(), current.float()), dim=-1))
        )))
        token_ids = torch.arange(current.shape[1], device=current.device).remainder(tokens_per_view)
        patch_mask = (token_ids >= int(special_tokens)).view(1, -1, 1)
        beta = torch.where(patch_mask, beta, torch.ones_like(beta))
        mixed = anchor.float() * (1.0 - beta) + current.float() * beta
        return mixed.to(dtype=current.dtype)
