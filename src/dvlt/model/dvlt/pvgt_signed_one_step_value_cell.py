"""Signed K8-history residual read at K9 Value for DVLT Loop."""
from __future__ import annotations
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from dvlt.model.dvlt.pvgt_one_step_value_cell import PVGTOneStepValueCell


class PVGTSignedOneStepValueCell(PVGTOneStepValueCell):
    """Allow positive or negative bounded history residual per cell/head at K9."""

    def __init__(self, *, gate_mode: str = 'conditional', **kwargs):
        if gate_mode not in ('signed', 'instant', 'positive', 'negative'):
            raise ValueError(gate_mode)
        super().__init__(source='history', **kwargs)
        self.gate_mode = gate_mode
        self.gate_bias = nn.Parameter(torch.zeros(self.heads))
        self.gate_feature_weights = nn.Parameter(torch.zeros(self.heads, 4))

    def _roll_history(self, history: Tensor):
        width = self._grid_width
        height = self._patches // width
        return torch.roll(history.reshape(history.shape[0], history.shape[1], height,
                                          width, self.heads, self.cell_dim),
                          shifts=width // 2, dims=3).reshape_as(history)

    def modify_value(self, value: Tensor, step: int, tokens_per_view: int,
                     special_tokens: int):
        if step != 9 or not self.enabled or not self.value_enabled:
            return value
        if self._state is None or self._anchor is None:
            raise RuntimeError('K8/anchor cell missing before K9 Value')
        history = self._state - self._anchor
        patch = self._patch_heads(value, tokens_per_view, special_tokens).detach().float()
        hidden = torch.tanh(torch.einsum(
            'bsphd,hdr->bsphr', F.layer_norm(patch, (self.head_dim,)), self.down.float()))
        current = torch.einsum('bsphr,hrc->bsphc', hidden, self.up.float())
        cap = self.cell_budget * self._anchor.norm(dim=-1, keepdim=True)
        current_clip = (cap / current.norm(dim=-1, keepdim=True).clamp_min(1e-8)).clamp(max=1.)
        current = current * current_clip
        mode = self.gate_mode
        if mode == 'signed':
            cosine = F.cosine_similarity(history, current, dim=-1, eps=1e-8)
            discrepancy = ((history-current).norm(dim=-1) /
                           cap.squeeze(-1).clamp_min(1e-8)).clamp(max=2.)
            features = torch.stack((cosine, torch.log1p(discrepancy),
                (history.norm(dim=-1) / cap.squeeze(-1).clamp_min(1e-8)).clamp(max=2.),
                (current.norm(dim=-1) / cap.squeeze(-1).clamp_min(1e-8)).clamp(max=2.)), dim=-1)
            logit = self.gate_bias.view(1, 1, 1, -1) + torch.einsum(
                'bsphf,hf->bsph', features, self.gate_feature_weights)
            gate = torch.tanh(logit).unsqueeze(-1)
        else:
            level = {'instant': 0., 'positive': 1., 'negative': -1.}[mode]
            gate = history.new_full(history.shape[:-1] + (1,), level)
        signal = current + gate * history
        signal_clip = (cap / signal.norm(dim=-1, keepdim=True).clamp_min(1e-8)).clamp(max=1.)
        signal = signal * signal_clip
        # Detached diagnostics: does the cell cap erase the K8-history gate effect?
        with torch.no_grad():
            pre_effect = ((gate.detach() * history.detach()).norm(dim=-1) /
                          cap.detach().squeeze(-1).clamp_min(1e-8)).mean()
            post_effect = ((signal.detach() - current.detach()).norm(dim=-1) /
                           cap.detach().squeeze(-1).clamp_min(1e-8)).mean()
            gate_cap_diagnostics = {
                'history_current_cosine_mean': float(F.cosine_similarity(
                    history.detach(), current.detach(), dim=-1, eps=1e-8).mean()),
                'gate_effect_preclip_cell_ratio': float(pre_effect),
                'gate_effect_postclip_cell_ratio': float(post_effect),
                'gate_effect_retained_fraction': float(post_effect / pre_effect) if float(pre_effect) > 1e-8 else None,
            }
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
        self._read_stats.append({'step': step, 'gate_mode': mode,
            'gate_mean': float(gate.mean().detach()),
            'gate_std': float(gate.squeeze(-1).std(dim=(0, 1, 2), unbiased=False).mean().detach()),
            'gate_positive_fraction': float((gate > .01).float().mean().detach()),
            'gate_negative_fraction': float((gate < -.01).float().mean().detach()),
            'value_delta_ratio': float((delta.norm(dim=-1) /
                value_f.norm(dim=-1).clamp_min(1e-8)).mean().detach()),
            'value_clip_fraction': float((ratio < 1).float().mean().detach()),
            'value_changed_fraction': float((result != value).float().mean().detach()),
            'current_clip_fraction': float((current_clip < 1).float().mean().detach()),
            'signal_clip_fraction': float((signal_clip < 1).float().mean().detach()),
            **gate_cap_diagnostics})
        self.last_stats = {'writes': list(self._write_stats), 'reads': list(self._read_stats),
            'cell_delta_ratio': float((history.norm(dim=-1) /
                self._anchor.norm(dim=-1).clamp_min(1e-8)).mean().detach())}
        return result
