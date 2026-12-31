"""Bounded recurrent PVGT cells with an explicit late-loop replacement update."""
from __future__ import annotations
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from dvlt.model.dvlt.pvgt_late_persistent_cell import PVGTLatePersistentCell


class PVGTReplacementCell(PVGTLatePersistentCell):
    """Keep the old cell at K8, then blend a fresh K10 candidate inside the budget ball."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.mix_logit = nn.Parameter(torch.zeros(self.heads))

    def capture_head_output(self, head_output: Tensor, step: int,
                            tokens_per_view: int, special_tokens: int):
        if step not in (8, 10) or not self.enabled:
            return
        patch = self._patch_heads(head_output, tokens_per_view, special_tokens)
        if getattr(self, 'head_detach', True):
            patch = patch.detach()
        patch = patch.float()
        if self.mode == 'far_roll':
            width = self._grid_width
            height = self._patches // width
            patch = torch.roll(
                patch.reshape(*patch.shape[:2], height, width, self.heads, self.head_dim),
                shifts=width // 2, dims=3).reshape_as(patch)
        if self.mode == 'reset' and step == 10:
            self._state = self._anchor
        hidden = torch.tanh(torch.einsum(
            'bsphd,hdr->bsphr', F.layer_norm(patch, (self.head_dim,)), self.down.float()))
        candidate = torch.einsum('bsphr,hrc->bsphc', hidden, self.up.float())
        cap = self.cell_budget * self._anchor.norm(dim=-1, keepdim=True)
        candidate_ratio = (cap / candidate.norm(dim=-1, keepdim=True).clamp_min(1e-8)).clamp(max=1.)
        bounded = candidate * candidate_ratio
        previous = self._state
        if step == 8 or self.mode == 'reset':
            delta = bounded
        else:
            gate = torch.sigmoid(self.mix_logit.float()).view(1, 1, 1, self.heads, 1)
            delta = (1. - gate) * (previous - self._anchor) + gate * bounded
        # Convexity guarantees the norm bound; the final clamp handles roundoff only.
        final_ratio = (cap / delta.norm(dim=-1, keepdim=True).clamp_min(1e-8)).clamp(max=1.)
        self._state = self._anchor + delta * final_ratio
        with torch.no_grad():
            prior = previous - self._anchor
            prior_norm = prior.norm(dim=-1)
            bounded_norm = bounded.norm(dim=-1)
            cosine = (prior * bounded).sum(dim=-1) / (prior_norm * bounded_norm).clamp_min(1e-8)
            self._write_stats.append({
                'step': step,
                'candidate_clip_fraction': float((candidate_ratio < 1).float().mean()),
                'state_clip_fraction': float((final_ratio < 1).float().mean()),
                'candidate_preclip_ratio': float((candidate.norm(dim=-1) / self._anchor.norm(dim=-1).clamp_min(1e-8)).mean()),
                'cell_state_movement_ratio': float(((self._state - previous).norm(dim=-1) / self._anchor.norm(dim=-1).clamp_min(1e-8)).mean()),
                'prior_candidate_cosine': float(cosine.mean()) if step == 10 and self.mode != 'reset' else None,
                'replacement_gate_mean': float(torch.sigmoid(self.mix_logit).mean()) if step == 10 and self.mode != 'reset' else None,
            })
