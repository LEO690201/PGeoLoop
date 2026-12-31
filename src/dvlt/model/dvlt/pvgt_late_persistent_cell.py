"""Late PVGT spatial cells retained across two DVLT Global attention loops."""
from __future__ import annotations
import math
import torch
import torch.nn.functional as F
from torch import Tensor, nn


class PVGTLatePersistentCell(nn.Module):
    def __init__(self, heads: int = 12, head_dim: int = 64, cell_dim: int = 32,
                 rank: int = 8, mode: str = 'aligned', value_budget: float = .005,
                 cell_budget: float = .01):
        super().__init__()
        if mode not in ('aligned', 'far_roll', 'reset'):
            raise ValueError(mode)
        if not (0 < value_budget <= 1 and 0 < cell_budget <= 1):
            raise ValueError('budgets')
        self.heads, self.head_dim, self.cell_dim, self.rank = heads, head_dim, cell_dim, rank
        self.mode, self.value_budget, self.cell_budget = mode, value_budget, cell_budget
        self.down = nn.Parameter(torch.empty(heads, head_dim, rank))
        self.up = nn.Parameter(torch.zeros(heads, rank, cell_dim))
        self.read = nn.Parameter(torch.empty(heads, cell_dim, head_dim))
        nn.init.normal_(self.down, std=1/math.sqrt(head_dim))
        nn.init.normal_(self.read, std=1/math.sqrt(cell_dim))
        self.enabled = True
        self.value_enabled = True
        self.terminal_enabled = True
        self.dose = 1.0
        self.clear()

    def clear(self):
        self._anchor = None
        self._state = None
        self._views = None
        self._patches = None
        self._special = None
        self._read_stats = []
        self._write_stats = []
        self.last_stats = None

    def prepare(self, cell_anchor: Tensor, special: int, grid_width: int):
        if self._anchor is not None or cell_anchor.ndim != 5 or cell_anchor.shape[-2:] != (self.heads, self.cell_dim):
            raise RuntimeError('cell anchor layout or stale state')
        batch, views, patches, _, _ = cell_anchor.shape
        if special < 0 or patches < 1 or grid_width < 2 or patches % grid_width:
            raise RuntimeError('token layout or patch grid')
        self._anchor = cell_anchor.detach().float()
        self._state = self._anchor
        self._views, self._patches, self._special, self._grid_width = views, patches, special, grid_width

    def _patch_heads(self, x: Tensor, tokens_per_view: int, special_tokens: int):
        if self._anchor is None or special_tokens != self._special or tokens_per_view != self._special + self._patches:
            raise RuntimeError('writer token layout')
        batch, heads, tokens, dim = x.shape
        if heads != self.heads or tokens != self._views * tokens_per_view or dim != self.head_dim:
            raise RuntimeError('writer attention shape')
        return x.reshape(batch, heads, self._views, tokens_per_view, dim)[:, :, :, special_tokens:].permute(0, 2, 3, 1, 4).contiguous()

    def capture_head_output(self, head_output: Tensor, step: int, tokens_per_view: int, special_tokens: int):
        if step not in (8, 10) or not self.enabled:
            return
        patch = self._patch_heads(head_output, tokens_per_view, special_tokens)
        if getattr(self, "head_detach", True):
            patch = patch.detach()
        patch = patch.float()
        if self.mode == 'far_roll':
            width = self._grid_width
            height = self._patches // width
            patch = torch.roll(patch.reshape(*patch.shape[:2], height, width, self.heads, self.head_dim),
                               shifts=width//2, dims=3).reshape_as(patch)
        if self.mode == 'reset' and step == 10:
            self._state = self._anchor
        hidden = torch.tanh(torch.einsum('bsphd,hdr->bsphr', F.layer_norm(patch, (self.head_dim,)), self.down.float()))
        candidate = torch.einsum('bsphr,hrc->bsphc', hidden, self.up.float())
        cap = self.cell_budget * self._anchor.norm(dim=-1, keepdim=True)
        previous = self._state
        delta = previous - self._anchor + candidate
        ratio = (cap / delta.norm(dim=-1, keepdim=True).clamp_min(1e-8)).clamp(max=1.)
        self._state = self._anchor + delta * ratio
        with torch.no_grad():
            self._write_stats.append({'step': step,
                'cell_clip_fraction': float((ratio < 1).float().mean()),
                'cell_preclip_ratio': float((delta.norm(dim=-1) / self._anchor.norm(dim=-1).clamp_min(1e-8)).mean()),
                'cell_state_movement_ratio': float(((self._state-previous).norm(dim=-1) / self._anchor.norm(dim=-1).clamp_min(1e-8)).mean())})

    def modify_value(self, value: Tensor, step: int, tokens_per_view: int, special_tokens: int):
        if step not in (9, 11) or not self.enabled or not self.value_enabled:
            return value
        self._patch_heads(value, tokens_per_view, special_tokens)
        signal = self._state - self._anchor
        raw = torch.einsum('bsphc,hcd->bsphd', signal, self.read.float()) * self.dose
        batch, heads, tokens, dim = value.shape
        raw = raw.permute(0, 3, 1, 2, 4)
        zeros = raw.new_zeros((batch, heads, self._views, self._special, dim))
        raw = torch.cat((zeros, raw), dim=3).reshape_as(value)
        value_f = value.detach().float()
        ratio = (self.value_budget * value_f.norm(dim=-1, keepdim=True) /
                 raw.norm(dim=-1, keepdim=True).clamp_min(1e-8)).clamp(max=1.)
        delta = raw * ratio
        result = value + delta.to(value.dtype)
        self._read_stats.append({'step': step,
            'value_delta_ratio': float((delta.norm(dim=-1) / value_f.norm(dim=-1).clamp_min(1e-8)).mean().detach()),
            'value_clip_fraction': float((ratio < 1).float().mean().detach()),
            'value_changed_fraction': float((result != value).float().mean().detach())})
        self.last_stats = {'writes': list(self._write_stats), 'reads': list(self._read_stats),
            'cell_delta_ratio': float(((self._state-self._anchor).norm(dim=-1) /
                                       self._anchor.norm(dim=-1).clamp_min(1e-8)).mean().detach())}
        return result

    def patch_delta(self):
        if self._anchor is None or self._state is None:
            raise RuntimeError('cell unavailable')
        return (self._state - self._anchor) * self.dose if self.enabled and self.terminal_enabled else torch.zeros_like(self._anchor)
