"""Signed K8 geometry enters the next recurrent Value read, gated by K8 cells."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .pvgt_late_persistent_cell import PVGTLatePersistentCell


class PVGTK8SignedEarlyValue(PVGTLatePersistentCell):
    """Compare identical K8 geometry at K9 (early) and K11 (late).

    Both arms retain the original K8/K10 cell writer and its Value/terminal reads.
    Only the timing of the additional signed geometric Value message differs.
    """

    def __init__(self, *args, geometry_read_step: int = 9, **kwargs):
        super().__init__(*args, **kwargs)
        if geometry_read_step not in (9, 11):
            raise ValueError(geometry_read_step)
        self.geometry_read_step = geometry_read_step
        self.geometry_stage_logits = nn.Parameter(torch.zeros(self.heads, 3))
        self.geometry_basis = nn.Parameter(torch.zeros(self.heads, self.head_dim))
        self.geometry_gate = nn.Parameter(torch.zeros(self.heads, self.cell_dim))
        self.geometry_budget = .02
        self.geometry_scale = 1.0
        self.geometry_mode = 'aligned'
        self.geometry_cell_mode = 'aligned'
        self._geometry_signal = None
        self.geometry_stats = []

    def clear(self):
        super().clear()
        self._geometry_signal = None
        self._k8_state = None
        self.geometry_stats = []

    def capture_head_output(self, head_output: Tensor, step: int, tokens_per_view: int, special_tokens: int):
        result = super().capture_head_output(head_output, step, tokens_per_view, special_tokens)
        if step == 8 and self.enabled:
            self._k8_state = self._state
        return result

    def set_geometry_signal(self, signal: Tensor):
        if self._geometry_signal is not None or signal.ndim != 5 or signal.shape[-2:] != (self.heads, 3):
            raise RuntimeError('K8 geometry signal shape or stale state')
        if not torch.isfinite(signal).all() or signal.abs().max() > 1.00001:
            raise RuntimeError('K8 geometry signal range')
        self._geometry_signal = signal.detach().float()

    def _geometry_value(self, value: Tensor, step: int, tokens_per_view: int, special_tokens: int):
        if self._geometry_signal is None or self._anchor is None or self._k8_state is None:
            raise RuntimeError('K8 geometry/cell state missing')
        self._patch_heads(value, tokens_per_view, special_tokens)
        signal = self._geometry_signal
        if signal.shape[:4] != self._anchor.shape[:4]:
            raise RuntimeError('K8 geometry/cell layout mismatch')
        if self.geometry_mode == 'roll':
            width = self._grid_width
            height = self._patches // width
            signal = torch.roll(signal.reshape(signal.shape[0], signal.shape[1], height, width, self.heads, 3),
                                shifts=width // 2, dims=3).reshape_as(signal)
        elif self.geometry_mode == 'zero':
            signal = torch.zeros_like(signal)
        elif self.geometry_mode != 'aligned':
            raise ValueError(self.geometry_mode)
        weights = torch.softmax(self.geometry_stage_logits.float(), dim=-1)
        signed = (signal * weights[None, None, None]).sum(-1, keepdim=True)
        cell_state = self._k8_state
        if self.geometry_cell_mode == 'anchor':
            cell_state = self._anchor
        elif self.geometry_cell_mode == 'roll':
            width = self._grid_width
            height = self._patches // width
            cell_state = torch.roll(cell_state.reshape(cell_state.shape[0], cell_state.shape[1],
                                    height, width, self.heads, self.cell_dim),
                                    shifts=width // 2, dims=3).reshape_as(cell_state)
        elif self.geometry_cell_mode != 'aligned':
            raise ValueError(self.geometry_cell_mode)
        cell = F.layer_norm(cell_state.float(), (self.cell_dim,))
        gate = torch.sigmoid(torch.einsum('bsphc,hc->bsph', cell, self.geometry_gate.float())
                             / self.cell_dim ** .5).unsqueeze(-1)
        raw = signed * gate * self.geometry_basis.float()[None, None, None] * self.geometry_scale
        raw = raw.permute(0, 3, 1, 2, 4)
        batch, heads, _, dim = value.shape
        zeros = raw.new_zeros((batch, heads, self._views, self._special, dim))
        raw = torch.cat((zeros, raw), dim=3).reshape_as(value)
        value_f = value.detach().float()
        ratio = (self.geometry_budget * value_f.norm(dim=-1, keepdim=True) /
                 raw.norm(dim=-1, keepdim=True).clamp_min(1e-8)).clamp(max=1.)
        delta = raw * ratio
        with torch.no_grad():
            self.geometry_stats.append({'step': step,
                'proposal_abs_mean': float(signed.abs().mean()),
                'proposal_nonzero_fraction': float((signed != 0).float().mean()),
                'positive_gate_mean': float(gate.mean()),
                'value_delta_ratio': float((delta.norm(dim=-1) / value_f.norm(dim=-1).clamp_min(1e-8)).mean()),
                'value_clip_fraction': float((ratio < 1).float().mean())})
        return value + delta.to(value.dtype)

    def modify_value(self, value: Tensor, step: int, tokens_per_view: int, special_tokens: int):
        result = super().modify_value(value, step, tokens_per_view, special_tokens)
        if step == self.geometry_read_step and self.enabled and self.value_enabled:
            result = self._geometry_value(result, step, tokens_per_view, special_tokens)
        if step == 11 and self.last_stats is not None:
            self.last_stats['signed_geometry'] = list(self.geometry_stats)
        return result
