"""Compact PVGT-inspired cell/patched-token exchange inside a DVLT loop.

The pixel stem runs on a 3x4 cell grid per 14x14 patch. Each exchange
uses one shared local 13-token block: one patch token and 12 spatial cells.
This is a task-adapted reciprocal approximation, not PVGT's full pixel stream.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class ReciprocalLoopCells(nn.Module):
    def __init__(self, embed_dim: int, patch_start_idx: int, cell_dim: int = 32,
                 rows: int = 3, cols: int = 4, feedback_budget: float = .01,
                 cell_state_budget: float | None = None, exchange_steps: tuple[int, ...] = (3, 7, 11)) -> None:
        super().__init__()
        if rows * cols != 12 or not 0 < feedback_budget <= .1:
            raise ValueError('expected 12 spatial cells and bounded feedback')
        self.embed_dim = embed_dim
        self.patch_start_idx = patch_start_idx
        self.cell_dim = cell_dim
        self.rows = rows
        self.cols = cols
        if cell_state_budget is not None and not 0 < cell_state_budget <= 10:
            raise ValueError('cell state budget must be in (0, 10]')
        self.feedback_budget = feedback_budget
        self.cell_state_budget = cell_state_budget
        self.exchange_steps = tuple(exchange_steps)
        if len(set(exchange_steps)) != len(exchange_steps):
            raise ValueError('duplicate exchange step')
        self.pixel_stem = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.GELU(),
            nn.Conv2d(16, 32, 3, padding=1), nn.GELU(),
            nn.Conv2d(32, cell_dim, 3, padding=1),
        )
        self.token_down = nn.Linear(embed_dim, cell_dim)
        self.local_norm = nn.LayerNorm(cell_dim)
        self.local_attn = nn.MultiheadAttention(cell_dim, 2, batch_first=True)
        self.local_ffn = nn.Sequential(nn.LayerNorm(cell_dim), nn.Linear(cell_dim, 4 * cell_dim),
                                       nn.GELU(), nn.Linear(4 * cell_dim, cell_dim))
        self.token_up = nn.Linear(cell_dim, embed_dim, bias=False)
        nn.init.zeros_(self.token_up.weight)
        self.cell_pos = nn.Parameter(torch.zeros(1, 1, rows * cols, cell_dim))
        self.diagnostic_records: list[dict[str, float | int]] = []
        self.reset()

    def reset(self) -> None:
        self.anchor: Tensor | None = None
        self.state: Tensor | None = None
        self.snapshots: list[Tensor] = []
        self._shape: tuple[int, int] | None = None
        self._last_step = -1

    def initialize(self, images: Tensor, patch_size: int) -> None:
        self.reset()
        if images.ndim != 5 or images.shape[2] != 3:
            raise ValueError('images must be [B,S,3,H,W]')
        batch, views, _, height, width = images.shape
        if height % patch_size or width % patch_size:
            raise ValueError('image grid must divide by patch size')
        gh, gw = height // patch_size, width // patch_size
        patches = images.reshape(batch * views, 3, gh, patch_size, gw, patch_size)
        patches = patches.permute(0, 2, 4, 1, 3, 5).reshape(-1, 3, patch_size, patch_size)
        cells = F.adaptive_avg_pool2d(patches.float(), (self.rows, self.cols))
        cells = cells.reshape(batch * views, gh, gw, 3, self.rows, self.cols)
        cells = cells.permute(0, 3, 1, 4, 2, 5).reshape(batch * views, 3, gh * self.rows, gw * self.cols)
        stem = self.pixel_stem(cells)
        stem = stem.reshape(batch * views, self.cell_dim, gh, self.rows, gw, self.cols)
        stem = stem.permute(0, 2, 4, 3, 5, 1).reshape(batch * views, gh * gw, self.rows * self.cols, self.cell_dim)
        self.anchor = stem + self.cell_pos
        self.state = self.anchor
        self._shape = (batch * views, gh * gw)

    def exchange(self, x: Tensor, step: int, head_candidate: Tensor | None = None) -> Tensor:
        if step not in self.exchange_steps:
            return x
        if self.state is None or self.anchor is None or self._shape is None:
            raise RuntimeError('initialize reciprocal cells before loop')
        if step <= self._last_step:
            raise RuntimeError('exchange steps must advance')
        bs, patches = self._shape
        if x.ndim != 3 or x.shape[0] != bs or x.shape[1] != self.patch_start_idx + patches or x.shape[2] != self.embed_dim:
            raise ValueError('DVLT token layout changed')
        token = x[:, self.patch_start_idx:].float()
        cell = self.state.float()
        if head_candidate is not None:
            if head_candidate.shape != (bs, patches, self.rows * self.cols, self.cell_dim):
                raise ValueError('head candidate layout changed')
            cell = cell + .1 * head_candidate.float()
        local = torch.cat((self.token_down(token).unsqueeze(2), cell), dim=2)
        local = local.reshape(bs * patches, 13, self.cell_dim)
        normed = self.local_norm(local)
        attn, _ = self.local_attn(normed, normed, normed, need_weights=False)
        updated = local + attn
        updated = updated + self.local_ffn(updated)
        updated = updated.reshape(bs, patches, 13, self.cell_dim)
        proposed_cell = updated[:, :, 1:]
        if self.cell_state_budget is None:
            self.state = proposed_cell
            cell_clip_fraction = 0.0
        else:
            cell_delta = proposed_cell - self.anchor.float()
            anchor_scale = self.anchor.detach().float().norm(dim=-1, keepdim=True).mean(dim=2, keepdim=True)
            cell_delta_norm = cell_delta.detach().norm(dim=-1, keepdim=True).clamp_min(1e-8)
            cell_scale = (self.cell_state_budget * anchor_scale / cell_delta_norm).clamp(max=1)
            self.state = self.anchor.float() + cell_delta * cell_scale
            cell_clip_fraction = float((cell_scale < .999).float().mean().detach())
        self.snapshots.append(self.state)
        self._last_step = step
        delta = self.token_up(updated[:, :, 0] - local.reshape(bs, patches, 13, self.cell_dim)[:, :, 0])
        base_norm = token.detach().norm(dim=-1, keepdim=True)
        delta_norm = delta.detach().norm(dim=-1, keepdim=True).clamp_min(1e-8)
        scale = (self.feedback_budget * base_norm / delta_norm).clamp(max=1)
        delta = delta * scale
        with torch.no_grad():
            anchor_norm = self.anchor.detach().float().norm(dim=-1).mean().clamp_min(1e-8)
            state_norm = self.state.detach().float().norm(dim=-1).mean()
            cell_drift = (self.state.detach().float() - self.anchor.detach().float()).norm(dim=-1).mean() / anchor_norm
            self.diagnostic_records.append({
                'step':int(step),
                'feedback_ratio':float((delta.detach().norm(dim=-1) / base_norm.squeeze(-1).clamp_min(1e-8)).mean()),
                'clip_fraction':float((scale < .999).float().mean()),
                'cell_anchor_drift_ratio':float(cell_drift),
                'anchor_norm':float(anchor_norm),
                'cell_state_norm':float(state_norm),
                'cell_clip_fraction':cell_clip_fraction,
            })
        return torch.cat((x[:, :self.patch_start_idx], x[:, self.patch_start_idx:] + delta.to(x.dtype)), dim=1)

    def readout(self, source: str) -> Tensor:
        if self.anchor is None or not self.snapshots:
            raise RuntimeError('reciprocal loop has not completed')
        if source == 'static':
            return self.anchor
        if source == 'last':
            return self.snapshots[-1]
        if source == 'full':
            return torch.stack(self.snapshots).mean(dim=0)
        raise ValueError(source)
