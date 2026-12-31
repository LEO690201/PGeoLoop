"""Matched K8 historical versus K9 instantaneous PVGT cell feedback."""
from __future__ import annotations
import torch
import torch.nn.functional as F
from torch import Tensor
from dvlt.model.dvlt.pvgt_late_persistent_cell import PVGTLatePersistentCell


class PVGTOneStepValueCell(PVGTLatePersistentCell):
    """One Value injection at K9; compare sources with identical parameters and budget."""

    def __init__(self, *, source: str, **kwargs):
        if source not in ('history', 'instant'):
            raise ValueError(source)
        super().__init__(**kwargs)
        self.source = source
        self.terminal_enabled = False

    def capture_head_output(self, head_output: Tensor, step: int,
                            tokens_per_view: int, special_tokens: int):
        if step == 8:
            return super().capture_head_output(head_output, step, tokens_per_view, special_tokens)
        return None

    def modify_value(self, value: Tensor, step: int,
                     tokens_per_view: int, special_tokens: int):
        if step != 9 or not self.enabled or not self.value_enabled:
            return value
        if self._state is None or self._anchor is None:
            raise RuntimeError('K8/anchor cell missing before K9 Value')
        if self.source == 'history':
            signal = self._state - self._anchor
            candidate_clip_fraction = None
        else:
            patch = self._patch_heads(value, tokens_per_view, special_tokens).detach().float()
            hidden = torch.tanh(torch.einsum(
                'bsphd,hdr->bsphr', F.layer_norm(patch, (self.head_dim,)), self.down.float()))
            candidate = torch.einsum('bsphr,hrc->bsphc', hidden, self.up.float())
            cap = self.cell_budget * self._anchor.norm(dim=-1, keepdim=True)
            ratio = (cap / candidate.norm(dim=-1, keepdim=True).clamp_min(1e-8)).clamp(max=1.)
            signal = candidate * ratio
            candidate_clip_fraction = float((ratio < 1).float().mean().detach())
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
        self._read_stats.append({'step': step, 'source': self.source,
            'value_delta_ratio': float((delta.norm(dim=-1) /
                                        value_f.norm(dim=-1).clamp_min(1e-8)).mean().detach()),
            'value_clip_fraction': float((ratio < 1).float().mean().detach()),
            'value_changed_fraction': float((result != value).float().mean().detach()),
            'candidate_clip_fraction': candidate_clip_fraction})
        self.last_stats = {'writes': list(self._write_stats), 'reads': list(self._read_stats),
            'cell_delta_ratio': float(((self._state-self._anchor).norm(dim=-1) /
                                       self._anchor.norm(dim=-1).clamp_min(1e-8)).mean().detach())}
        return result

    def patch_delta(self):
        if self._anchor is None or self._state is None:
            raise RuntimeError('cell unavailable')
        return torch.zeros_like(self._anchor)
