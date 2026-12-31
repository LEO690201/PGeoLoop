"""Exploratory one-pass phase-composed Loop LoRA with patch-feature contrast gating."""
import torch
import torch.nn.functional as F
from torch import nn


class DualPhaseFeatureGate(nn.Module):
    def __init__(self, k10, k11, grid_h, grid_w, quantile):
        super().__init__()
        if not 0 < quantile < 1:
            raise ValueError(quantile)
        self.k10 = k10
        self.k11 = k11
        self.grid_h = int(grid_h)
        self.grid_w = int(grid_w)
        self.quantile = float(quantile)
        self.layout = None
        self.gate_fractions = []
        self.external_gate = None

    def set_token_layout(self, tokens_per_view, special_tokens):
        self.layout = (int(tokens_per_view), int(special_tokens))

    def _mask(self, x):
        if self.layout is None:
            raise RuntimeError('token layout missing')
        P, special = self.layout
        B, N, C = x.shape
        if N % P or P - special != self.grid_h * self.grid_w:
            raise RuntimeError(('unexpected token grid', N, P, special))
        S = N // P
        if self.external_gate is not None:
            mask=self.external_gate
            if mask.shape != (B,S,self.grid_h,self.grid_w):raise RuntimeError(('gate shape',mask.shape))
            self.gate_fractions.append(float(mask.float().mean()))
            token=torch.zeros((B*S,P,1),device=x.device,dtype=x.dtype)
            token[:,special:,0]=mask.reshape(B*S,-1).to(x.dtype)
            return token.reshape(B,N,1)
        patch = x.reshape(B, S, P, C)[:, :, special:].float().reshape(B*S, self.grid_h, self.grid_w, C)
        z = F.normalize(patch, dim=-1)
        score = torch.zeros((B*S, self.grid_h, self.grid_w), device=x.device)
        h = 1 - (z[:, :, 1:] * z[:, :, :-1]).sum(-1)
        v = 1 - (z[:, 1:] * z[:, :-1]).sum(-1)
        score[:, :, 1:] = torch.maximum(score[:, :, 1:], h)
        score[:, :, :-1] = torch.maximum(score[:, :, :-1], h)
        score[:, 1:] = torch.maximum(score[:, 1:], v)
        score[:, :-1] = torch.maximum(score[:, :-1], v)
        threshold = torch.quantile(score.flatten(1), self.quantile, dim=1)[:, None, None]
        mask = score >= threshold
        self.gate_fractions.append(float(mask.float().mean()))
        token = torch.zeros((B*S, P, 1), device=x.device, dtype=x.dtype)
        token[:, special:, 0] = mask.flatten(1).to(x.dtype)
        return token.reshape(B, N, 1)

    def o_delta(self, x, step):
        return None

    def add_qv(self, packed, x, step):
        if step == 9:
            return self.k10.add_qv(packed, x, step)
        if step != 10:
            return packed
        gate = self._mask(x)
        d = self.k11.dim
        q = packed[..., :d] + self.k11.q_delta(x, step) * gate
        k = packed[..., d:2*d]
        v = packed[..., 2*d:] + self.k11.v_delta(x, step) * gate
        return torch.cat((q, k, v), dim=-1)
