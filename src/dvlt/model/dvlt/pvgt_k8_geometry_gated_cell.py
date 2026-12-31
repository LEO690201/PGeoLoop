"""K8 predicted geometry conditions a PVGT cell retained into DVLT K11 Value."""
from __future__ import annotations

import torch
from torch import Tensor, nn
from .pvgt_late_persistent_cell import PVGTLatePersistentCell


class PVGTK8GeometryGatedCell(PVGTLatePersistentCell):
    """Both aligned and reset arms use the same geometric gate after K10 write.

    The K9 read is disabled: the only recurrent contrast is K8 state retained at
    K10 versus reset before K10. No K12 geometry is accepted by this module.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.geometry_head_gain = nn.Parameter(torch.ones(self.heads))
        self.geometry_stage_logits = nn.Parameter(torch.zeros(self.heads, 3))
        self.geometry_mode = 'aligned'
        self._geometry_signal = None
        self._geometry_stats = None

    def clear(self):
        super().clear()
        self._geometry_signal = None
        self._geometry_stats = None

    def set_geometry_signal(self, signal: Tensor):
        if self._geometry_signal is not None or signal.ndim != 5 or signal.shape[-2:] != (self.heads, 3):
            raise RuntimeError('K8 geometry signal shape or stale state')
        if not torch.isfinite(signal).all() or signal.abs().max() > 1.00001:
            raise RuntimeError('K8 geometry signal range')
        self._geometry_signal = signal.detach().float()

    def _factor(self):
        if self._geometry_signal is None or self._anchor is None:
            raise RuntimeError('K8 geometry signal or cell anchor missing')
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
            raise RuntimeError('unknown geometry mode')
        weights = torch.softmax(self.geometry_stage_logits.float(), dim=-1)
        proposal = (signal * weights[None, None, None]).sum(dim=-1, keepdim=True)
        factor = 1.0 + torch.tanh(self.geometry_head_gain.float())[None, None, None, :, None] * proposal
        return factor, proposal

    def capture_head_output(self, head_output: Tensor, step: int,
                            tokens_per_view: int, special_tokens: int):
        result = super().capture_head_output(head_output, step, tokens_per_view, special_tokens)
        if step == 10 and self.enabled:
            factor, proposal = self._factor()
            candidate = (self._state - self._anchor) * factor
            cap = self.cell_budget * self._anchor.norm(dim=-1, keepdim=True)
            ratio = (cap / candidate.norm(dim=-1, keepdim=True).clamp_min(1e-8)).clamp(max=1.)
            self._state = self._anchor + candidate * ratio
            with torch.no_grad():
                self._geometry_stats = {
                    'proposal_abs_mean': float(proposal.abs().mean()),
                    'proposal_nonzero_fraction': float((proposal != 0).float().mean()),
                    'factor_abs_delta_mean': float((factor - 1).abs().mean()),
                    'postgate_cell_clip_fraction': float((ratio < 1).float().mean()),
                    'postgate_state_ratio': float(((self._state - self._anchor).norm(dim=-1) /
                                                  self._anchor.norm(dim=-1).clamp_min(1e-8)).mean())}
        return result

    def modify_value(self, value: Tensor, step: int, tokens_per_view: int, special_tokens: int):
        if step == 9:
            return value
        result = super().modify_value(value, step, tokens_per_view, special_tokens)
        if step == 11 and self.last_stats is not None:
            self.last_stats['geometry_gate'] = self._geometry_stats
        return result
