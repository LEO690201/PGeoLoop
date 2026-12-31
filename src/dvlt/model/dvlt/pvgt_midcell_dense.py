"""Budget-normalized recurrent cells injected into DVLT's depth upsampler."""
from __future__ import annotations
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from dvlt.model.dvlt.pvgt_dualscale_dense import PVGTDualScaleDenseReadout


class PVGTNormalizedMidCellReadout(PVGTDualScaleDenseReadout):
    """PVGT cell map at the second conv upsample stage plus RGB pixel residual.

    The recurrent writer caps each cell movement at one percent of its anchor.
    Normalize by that known cap before reading it, preserving sign and relative
    movement while avoiding suppression beside full-resolution RGB features.
    Both this stage injection and the existing output residual replay the base
    decoder exactly at initialization.
    """

    def __init__(self, *, mid_channels: int = 128, cell_budget: float = .01,
                 mid_budget: float = .05, **kwargs) -> None:
        super().__init__(**kwargs)
        if mid_channels < 1 or not 0 < cell_budget <= 1 or not 0 < mid_budget <= .5:
            raise ValueError('mid-cell dimensions or budgets')
        self.mid_channels = int(mid_channels)
        self.cell_budget = float(cell_budget)
        self.mid_budget = float(mid_budget)
        self.mid_projection = nn.Conv2d(self.cell_dim, self.mid_channels, 1, bias=False)
        nn.init.zeros_(self.mid_projection.weight)
        self.enabled = True
        self.mid_enabled = True
        self._mid_grid: Tensor | None = None
        self._mid_cursor = 0
        self.last_mid_stats: dict[str, float] | None = None

    def normalize_cell(self, cell_delta: Tensor, anchor: Tensor) -> Tensor:
        if cell_delta.shape != anchor.shape or cell_delta.ndim != 5:
            raise ValueError('cell state and anchor layout')
        cap = self.cell_budget * anchor.float().norm(dim=-1, keepdim=True)
        signal = cell_delta.float() / cap.clamp_min(1e-8)
        if not torch.isfinite(signal).all():
            raise RuntimeError('nonfinite normalized cell')
        return signal

    def native_cell_grid(self, signal: Tensor, height: int, width: int) -> Tensor:
        if signal.ndim != 5 or height % self.patch_size or width % self.patch_size:
            raise ValueError('native cell grid layout')
        batch, views, patches, heads, channels = signal.shape
        ph, pw = height // self.patch_size, width // self.patch_size
        if patches != ph * pw or heads != self.cell_rows * self.cell_cols or channels != self.cell_dim:
            raise ValueError('native cell shape')
        grid = signal.reshape(batch * views, ph, pw, self.cell_rows, self.cell_cols, channels)
        grid = grid.permute(0, 5, 1, 3, 2, 4).reshape(
            batch * views, channels, ph * self.cell_rows, pw * self.cell_cols)
        if self.cell_intervention == 'roll':
            grid = torch.roll(grid, shifts=grid.shape[-1] // 2, dims=-1)
        elif self.cell_intervention == 'zero':
            grid = torch.zeros_like(grid)
        elif self.cell_intervention != 'aligned':
            raise ValueError(self.cell_intervention)
        return grid

    def inject_mid(self, feature: Tensor) -> Tensor:
        if not self.enabled or not self.mid_enabled or self._mid_grid is None:
            return feature
        if feature.ndim != 4 or feature.shape[1] != self.mid_channels:
            raise RuntimeError('depth upsampler feature layout')
        n = feature.shape[0]
        start, end = self._mid_cursor, self._mid_cursor + n
        if end > self._mid_grid.shape[0]:
            raise RuntimeError('depth decode chunk exceeded cell grid')
        self._mid_cursor = end
        grid = F.interpolate(self._mid_grid[start:end], size=feature.shape[-2:],
                             mode='bilinear', align_corners=False)
        raw = self.mid_projection(grid.to(feature.dtype)).float()
        base = feature.float()
        cap = self.mid_budget * base.norm(dim=1, keepdim=True)
        ratio = (cap / raw.norm(dim=1, keepdim=True).clamp_min(1e-8)).clamp(max=1.)
        delta = raw * ratio
        with torch.no_grad():
            self.last_mid_stats = {
                'feature_ratio': float((delta.norm(dim=1) /
                                        base.norm(dim=1).clamp_min(1e-8)).mean()),
                'clip_fraction': float((ratio < 1).float().mean()),
                'raw_abs_mean': float(raw.abs().mean()),
                'normalized_cell_abs_mean': float(grid.abs().mean()),
            }
        return feature + delta.to(feature.dtype)
