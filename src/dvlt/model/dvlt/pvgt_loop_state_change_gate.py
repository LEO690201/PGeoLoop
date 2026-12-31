"""Inference-only token redistribution of late shared Loop LoRA by recurrent change."""
import torch
from .pvgt_joint_loop_lora import SharedLateQKVLora


class LoopStateChangeGate(SharedLateQKVLora):
    def __init__(self, *, mode, low=0.5, high=1.5, **kwargs):
        super().__init__(**kwargs)
        if mode not in ('high_change', 'low_change') or not (0 <= low < 1 < high):
            raise ValueError((mode, low, high))
        self.mode = mode
        self.low = float(low)
        self.high = float(high)
        self.layout = None
        self.prev_x = None
        self.prev_step = None
        self.current_gate = None
        self.gate_stats = []

    def set_token_layout(self, tokens_per_view, special_tokens):
        self.layout = (int(tokens_per_view), int(special_tokens))

    def reset_state(self):
        self.prev_x = None
        self.prev_step = None
        self.current_gate = None
        self.gate_stats = []

    def _gate(self, x, step):
        if self.layout is None:
            raise RuntimeError('token layout missing')
        P, special = self.layout
        B, N, C = x.shape
        if N % P or not 0 <= special < P:
            raise RuntimeError(('invalid token layout', N, P, special))
        if self.prev_x is None or self.prev_step != step - 1 or self.prev_x.shape != x.shape:
            raise RuntimeError(('missing adjacent recurrent state', self.prev_step, step))
        S = N // P
        with torch.no_grad():
            a = x.detach().float().reshape(B, S, P, C)
            b = self.prev_x.float().reshape(B, S, P, C)
            change = (a[:, :, special:] - b[:, :, special:]).norm(dim=-1) / b[:, :, special:].norm(dim=-1).clamp_min(1e-8)
            flat = change.reshape(B * S, -1)
            median = flat.median(dim=-1).values.reshape(B, S, 1)
            high_change = change >= median
            selected = high_change if self.mode == 'high_change' else ~high_change
            gate = torch.ones((B, S, P), device=x.device, dtype=x.dtype)
            gate[:, :, special:] = torch.where(selected, self.high, self.low).to(x.dtype)
            self.gate_stats.append({'step': int(step), 'change_mean': float(change.mean()), 'selected_fraction': float(selected.float().mean()), 'gate_mean': float(gate[:, :, special:].float().mean())})
        return gate.reshape(B, N, 1)

    def add_qv(self, packed, x, step):
        step = int(step)
        if self.prev_step is not None and step != self.prev_step + 1:
            raise RuntimeError(('non-consecutive Loop step', self.prev_step, step))
        self.current_gate = self._gate(x, step) if self.enabled and step in self.active_steps else None
        self.prev_x = x.detach()
        self.prev_step = step
        if self.current_gate is None:
            return packed
        d = self.dim
        dq = super().q_delta(x, step) * self.current_gate
        dv = super().v_delta(x, step) * self.current_gate
        return torch.cat((packed[..., :d] + dq, packed[..., d:2*d], packed[..., 2*d:] + dv), dim=-1)

    def k_delta(self, x, step):
        delta = super().k_delta(x, step)
        if delta is None:
            return None
        if self.current_gate is None or self.prev_step != int(step):
            raise RuntimeError(('K branch token gate missing', step))
        return delta * self.current_gate
