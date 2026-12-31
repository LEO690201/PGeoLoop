"""Head-aligned PVGT cell modulation of an already trained shared late Value LoRA."""

import torch
from torch import nn

from .pvgt_joint_loop_lora import SharedLateQKVLora


class CellModulatedLateQKVLora(SharedLateQKVLora):
    """Keep Q/K LoRA fixed and modulate its Value residual in Loop steps 9–12.

    ``cell_mode='patch_mean'`` is an equal-parameter spatial control which
    removes the PVGT head-to-cell correspondence without changing LoRA weights.
    """

    requires_pvgt_cells = True

    def __init__(self, *, cell_mode: str, alpha: float = 0.1, heads: int = 12,
                 cell_dim: int = 32, **kwargs):
        super().__init__(**kwargs)
        if cell_mode not in {'aligned', 'patch_mean', 'head_roll'}:
            raise ValueError(f'unknown cell mode: {cell_mode}')
        if not 0.0 < alpha <= 1.0 or self.dim % heads:
            raise ValueError('invalid modulation scale or head layout')
        self.cell_mode = cell_mode
        self.alpha = float(alpha)
        self.heads = int(heads)
        self.cell_dim = int(cell_dim)
        self.cell_weight = nn.Parameter(torch.zeros(heads, cell_dim))
        self.time_weight = nn.Parameter(torch.zeros(heads, cell_dim))
        self.last_modulation_stats = None
        self.modulation_enabled = True
        self.time_condition_enabled = True

    def add_qv(self, packed, x, step, pvgt_cells=None,
               tokens_per_view=None, special_tokens=None):
        if not self.enabled or int(step) not in self.active_steps:
            return packed
        if not self.modulation_enabled:
            return super().add_qv(packed, x, step)
        if pvgt_cells is None or tokens_per_view is None or special_tokens is None:
            raise RuntimeError('cell modulation requires PVGT state and token layout')
        if pvgt_cells.num_heads != self.heads or pvgt_cells.cell_dim != self.cell_dim:
            raise ValueError('PVGT head/cell dimension mismatch')
        state = pvgt_cells._state_for_read(
            int(tokens_per_view), int(special_tokens),
            intervention=pvgt_cells.qkv_memory_intervention,
        )
        if state.shape != (*x.shape[:2], self.heads, self.cell_dim):
            raise ValueError('PVGT state/token layout mismatch')
        cell = pvgt_cells.state_norm(state.float())
        if self.cell_mode == 'patch_mean':
            cell = cell.mean(dim=2, keepdim=True).expand_as(cell)
        elif self.cell_mode == 'head_roll':
            cell = cell.roll(1, dims=2)
        # adapter_step 8..11 corresponds to Loop rounds K9..K12.
        tau = (float(step) - 9.5) / 1.5 if self.time_condition_enabled else 0.0
        weight = self.cell_weight.float() + tau * self.time_weight.float()
        gate = torch.tanh(torch.einsum('bnhc,hc->bnh', cell, weight))
        mask = torch.arange(x.shape[1], device=x.device).remainder(int(tokens_per_view)) >= int(special_tokens)
        gate = gate * mask.view(1, -1, 1)
        dq = self.q_delta(x, step)
        dv = self.v_delta(x, step)
        gain = (1.0 + self.alpha * gate).to(dv.dtype)
        dv = (dv.reshape(*x.shape[:2], self.heads, self.dim // self.heads) * gain.unsqueeze(-1)).reshape_as(dv)
        d = self.dim
        with torch.no_grad():
            self.last_modulation_stats = {
                'step': int(step), 'gate_abs_mean': float(gate.abs().mean()),
                'gain_abs_delta_mean': float((gain.float() - 1.0).abs().mean()),
                'patch_fraction': float(mask.float().mean()),
            }
        return torch.cat((packed[..., :d] + dq, packed[..., d:2*d], packed[..., 2*d:] + dv), dim=-1)
