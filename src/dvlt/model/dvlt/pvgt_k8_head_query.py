"""Late, head-specific K8 content controls the next DVLT attention Query."""
from __future__ import annotations
import math
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from .pvgt_late_persistent_cell import PVGTLatePersistentCell

class PVGTK8HeadQuery(PVGTLatePersistentCell):
    """Matched K8 head versus current K9 Query input, with fixed Q norm budget."""
    def __init__(self, *args, source: str = 'history', query_budget: float = .02, **kwargs):
        super().__init__(*args, **kwargs)
        if source not in ('history', 'current', 'roll', 'zero'):
            raise ValueError(source)
        self.source = source
        self.query_budget = query_budget
        self.query_scale = 1.0
        self.query_down = nn.Parameter(torch.empty(self.heads, self.head_dim, self.rank))
        self.query_up = nn.Parameter(torch.empty(self.heads, self.rank, self.head_dim))
        nn.init.normal_(self.query_down, std=1/math.sqrt(self.head_dim))
        nn.init.normal_(self.query_up, std=.02/math.sqrt(self.rank))
        self.query_stats = []

    def clear(self):
        super().clear()
        self._k8_head = None
        self._geometry_mask = None
        self.query_stats = []

    def set_geometry_mask(self, signal: Tensor):
        if self._geometry_mask is not None or self._anchor is None:
            raise RuntimeError('stale or unprepared geometry mask')
        if signal.shape != (*self._anchor.shape[:4], 3):
            raise RuntimeError('geometry signal layout')
        self._geometry_mask = (signal.detach().float().abs().amax(dim=-1, keepdim=True) > 0).float()

    def capture_head_output(self, head_output: Tensor, step: int, tokens_per_view: int, special_tokens: int):
        if step == 8 and self.enabled:
            self._k8_head = self._patch_heads(head_output, tokens_per_view, special_tokens).float()
        return super().capture_head_output(head_output, step, tokens_per_view, special_tokens)

    def modify_query(self, query: Tensor, step: int, tokens_per_view: int, special_tokens: int):
        if step != 9 or not self.enabled:
            return query
        if self._k8_head is None:
            raise RuntimeError('K8 head must be captured before K9 Query')
        patch = self._patch_heads(query, tokens_per_view, special_tokens)
        if self.source == 'history':
            feature = self._k8_head
        elif self.source == 'current':
            feature = patch.float()
        elif self.source == 'roll':
            width = self._grid_width
            height = self._patches // width
            feature = torch.roll(self._k8_head.reshape(*self._k8_head.shape[:2], height, width, self.heads, self.head_dim), shifts=width//2, dims=3).reshape_as(self._k8_head)
        else:
            feature = torch.zeros_like(self._k8_head)
        hidden = torch.tanh(torch.einsum('bsphd,hdr->bsphr', F.layer_norm(feature, (self.head_dim,)), self.query_down.float()))
        raw_patch = torch.einsum('bsphr,hrd->bsphd', hidden, self.query_up.float()) * self.query_scale
        if self._geometry_mask is not None:
            raw_patch = raw_patch * self._geometry_mask
        raw = raw_patch.permute(0, 3, 1, 2, 4)
        zeros = raw.new_zeros((query.shape[0], self.heads, self._views, self._special, self.head_dim))
        raw = torch.cat((zeros, raw), dim=3).reshape_as(query)
        query_f = query.detach().float()
        ratio = (self.query_budget * query_f.norm(dim=-1, keepdim=True) / raw.norm(dim=-1, keepdim=True).clamp_min(1e-8)).clamp(max=1.)
        delta = raw * ratio
        self.query_stats.append({'step': step, 'source': self.source,
            'query_delta_ratio': float((delta.norm(dim=-1)/query_f.norm(dim=-1).clamp_min(1e-8)).mean().detach()),
            'query_clip_fraction': float((ratio < 1).float().mean().detach())})
        return query + delta.to(query.dtype)

    def modify_value(self, value: Tensor, step: int, tokens_per_view: int, special_tokens: int):
        # Keep the inherited cell writer/terminal read; isolate the new Query path.
        return value
