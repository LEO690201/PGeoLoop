"""Small bounded Q/K/V gate contrasting recurrent and static token signals."""
import torch
from torch import nn
from .pvgt_joint_loop_lora import SharedLateQKVLora


class LearnedLoopTokenGate(SharedLateQKVLora):
    def __init__(self, *, mode, amplitude=0.5, **kwargs):
        super().__init__(**kwargs)
        if mode not in ('recurrent', 'static') or not 0 < amplitude <= 1:
            raise ValueError((mode, amplitude))
        self.mode = mode
        self.amplitude = float(amplitude)
        self.net = nn.Sequential(nn.Linear(3, 16), nn.GELU(), nn.Linear(16, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.layout = None
        self.prev_x = None
        self.prev_step = None
        self.current_gate = None
        self.gate_stats = []
        self.gate_penalties = []

    def set_token_layout(self, tokens_per_view, special_tokens):
        self.layout = (int(tokens_per_view), int(special_tokens))

    def reset_state(self):
        self.prev_x = None
        self.prev_step = None
        self.current_gate = None
        self.gate_stats = []
        self.gate_penalties = []

    def regularizer(self):
        if not self.gate_penalties:
            raise RuntimeError('no active Loop gate')
        return torch.stack(self.gate_penalties).mean()

    def _gate(self, packed, x, dq, dv, step):
        if self.layout is None or self.prev_x is None or self.prev_step != step - 1 or self.prev_x.shape != x.shape:
            raise RuntimeError(('missing adjacent Loop token state', self.prev_step, step))
        P, special = self.layout
        B, N, C = x.shape
        if N % P or not 0 <= special < P:
            raise RuntimeError(('token layout', N, P, special))
        S = N // P
        d = self.dim
        with torch.no_grad():
            now = x.detach().float().reshape(B, S, P, C)[:, :, special:]
            prev = self.prev_x.float().reshape(B, S, P, C)[:, :, special:]
            mean = now.mean(dim=2, keepdim=True)
            spatial = 1 - torch.nn.functional.cosine_similarity(now, mean, dim=-1)
            temporal = 1 - torch.nn.functional.cosine_similarity(now, prev, dim=-1)
            neighbor = torch.roll(now, shifts=1, dims=2)
            local_contrast = 1 - torch.nn.functional.cosine_similarity(now, neighbor, dim=-1)
            qbase = packed[..., :d].detach().float().reshape(B, S, P, C)[:, :, special:]
            vbase = packed[..., 2*d:].detach().float().reshape(B, S, P, C)[:, :, special:]
            qwrite = dq.detach().float().reshape(B, S, P, C)[:, :, special:]
            vwrite = dv.detach().float().reshape(B, S, P, C)[:, :, special:]
            lora_ratio = (qwrite.norm(dim=-1) + vwrite.norm(dim=-1)) / (qbase.norm(dim=-1) + vbase.norm(dim=-1)).clamp_min(1e-8)
            primary = temporal if self.mode == 'recurrent' else local_contrast
            features = torch.stack((primary, spatial, lora_ratio), dim=-1)
            center = features.mean(dim=2, keepdim=True)
            spread = features.std(dim=2, keepdim=True, unbiased=False).clamp_min(1e-4)
            features = ((features - center) / spread).clamp(-5, 5)
        patch_gate = 1 + self.amplitude * torch.tanh(self.net(features).squeeze(-1))
        gate = torch.ones((B, S, P), device=x.device, dtype=patch_gate.dtype)
        gate[:, :, special:] = patch_gate
        self.gate_penalties.append((patch_gate - 1).square().mean())
        with torch.no_grad():
            self.gate_stats.append({'step': int(step), 'gate_mean': float(patch_gate.mean()), 'gate_std': float(patch_gate.std(unbiased=False)), 'gate_min': float(patch_gate.min()), 'gate_max': float(patch_gate.max()), 'primary_mean': float(primary.mean())})
        return gate.reshape(B, N, 1).to(x.dtype)

    def add_qv(self, packed, x, step):
        step = int(step)
        if self.prev_step is not None and step != self.prev_step + 1:
            raise RuntimeError(('non-consecutive Loop step', self.prev_step, step))
        self.current_gate = None
        if self.enabled and step in self.active_steps:
            dq = super().q_delta(x, step)
            dv = super().v_delta(x, step)
            self.current_gate = self._gate(packed, x, dq, dv, step)
            d = self.dim
            updated = torch.cat((packed[..., :d] + dq * self.current_gate, packed[..., d:2*d], packed[..., 2*d:] + dv * self.current_gate), dim=-1)
        else:
            updated = packed
        self.prev_x = x.detach()
        self.prev_step = step
        return updated

    def k_delta(self, x, step):
        delta = super().k_delta(x, step)
        if delta is None:
            return None
        if self.current_gate is None or self.prev_step != int(step):
            raise RuntimeError(('K branch gate missing', step))
        return delta * self.current_gate
