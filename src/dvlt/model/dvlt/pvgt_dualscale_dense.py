"""PVGT-inspired pixel/cell dense residual for DVLT depth and world points."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class PVGTDualScaleDenseReadout(nn.Module):
    """Read full-resolution RGB detail and spatially reassembled recurrent cells.

    This is an output residual on top of the frozen DVLT depth decoder. It keeps
    the original prediction exactly at initialization and permits same-weight
    cell roll/zero interventions without changing the pixel stream.
    """

    def __init__(self, *, patch_size: int = 14, cell_rows: int = 3,
                 cell_cols: int = 4, cell_dim: int = 32,
                 max_log_depth_delta: float = 0.10) -> None:
        super().__init__()
        if patch_size < 1 or cell_rows < 1 or cell_cols < 1 or cell_dim < 1:
            raise ValueError('invalid spatial dimensions')
        if not 0 < max_log_depth_delta <= 0.5:
            raise ValueError('log-depth residual budget')
        self.patch_size = int(patch_size)
        self.cell_rows = int(cell_rows)
        self.cell_cols = int(cell_cols)
        self.cell_dim = int(cell_dim)
        self.max_log_depth_delta = float(max_log_depth_delta)
        self.cell_intervention = 'aligned'
        self.pixel_stem = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.GELU(),
            nn.Conv2d(16, 32, 3, padding=1), nn.GELU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.GELU(),
        )
        self.cell_projection = nn.Conv2d(cell_dim, 32, 1, bias=False)
        self.fusion = nn.Sequential(nn.Conv2d(65, 32, 3, padding=1), nn.GELU())
        self.output = nn.Conv2d(32, 1, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        self.last_stats: dict[str, float] | None = None

    def _cell_grid(self, cell_delta: Tensor, height: int, width: int) -> Tensor:
        if cell_delta.ndim != 5:
            raise ValueError('cell delta must be [B,S,P,heads,dim]')
        batch, views, patches, heads, channels = cell_delta.shape
        if heads != self.cell_rows * self.cell_cols or channels != self.cell_dim:
            raise ValueError('cell layout')
        if height % self.patch_size or width % self.patch_size:
            raise ValueError('image/patch grid mismatch')
        ph, pw = height // self.patch_size, width // self.patch_size
        if patches != ph * pw:
            raise ValueError('cell patch count')
        grid = cell_delta.reshape(batch * views, ph, pw, self.cell_rows,
                                  self.cell_cols, channels)
        grid = grid.permute(0, 5, 1, 3, 2, 4).reshape(
            batch * views, channels, ph * self.cell_rows, pw * self.cell_cols)
        if self.cell_intervention == 'roll':
            grid = torch.roll(grid, shifts=grid.shape[-1] // 2, dims=-1)
        elif self.cell_intervention == 'zero':
            grid = torch.zeros_like(grid)
        elif self.cell_intervention != 'aligned':
            raise ValueError(self.cell_intervention)
        return F.interpolate(grid, size=(height, width), mode='bilinear',
                             align_corners=False)

    def forward(self, predictions: dict[str, Tensor], images: Tensor,
                cell_delta: Tensor) -> dict[str, Tensor]:
        if images.ndim != 5 or images.shape[2] != 3:
            raise ValueError('images must be [B,S,3,H,W]')
        batch, views, _, height, width = images.shape
        depth = predictions['depth']
        rays = predictions['rays']
        if depth.shape != (batch, views, height, width, 1) or rays.shape != (
                batch, views, height, width, 6):
            raise ValueError('DVLT depth/ray layout')
        pixel = self.pixel_stem(images.reshape(batch * views, 3, height, width))
        cell = self.cell_projection(self._cell_grid(cell_delta, height, width).to(pixel.dtype))
        log_depth = depth.reshape(batch * views, height, width).float().clamp_min(1e-6).log()
        log_depth = log_depth - log_depth.mean(dim=(-2, -1), keepdim=True).detach()
        fused = self.fusion(torch.cat((pixel, cell, log_depth[:, None].to(pixel.dtype)), dim=1))
        log_delta = self.max_log_depth_delta * torch.tanh(self.output(fused).float())
        new_depth = depth.float() * log_delta.permute(0, 2, 3, 1).reshape_as(depth).exp()
        new_points = rays[..., 3:6].float() + rays[..., :3].float() * new_depth
        result = dict(predictions)
        result['depth'] = new_depth.to(depth.dtype)
        result['world_points'] = new_points.to(predictions['world_points'].dtype)
        with torch.no_grad():
            self.last_stats = {'cell_intervention': self.cell_intervention,
                               'log_delta_abs_mean': float(log_delta.abs().mean()),
                               'log_delta_abs_max': float(log_delta.abs().amax())}
        return result
