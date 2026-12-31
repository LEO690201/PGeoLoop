"""Frozen PVGT K8 transport message conditions the shared Loop LoRA Q direction at K10."""
from __future__ import annotations
import torch
from torch import Tensor
from .pvgt_joint_loop_lora import SharedLateQKVLora

class PvgtMessageQSharedLora(SharedLateQKVLora):
    def __init__(self, *, condition_scale:float=.1, condition_mode:str='aligned', **kwargs):
        super().__init__(**kwargs)
        if condition_scale<=0 or condition_scale>1 or condition_mode not in ('aligned','patch_shuffle'):
            raise ValueError('PVGT Q condition contract')
        self.condition_scale=float(condition_scale)
        self.condition_mode=condition_mode
        self._pvgt_condition:Tensor|None=None
        self.last_condition_stats=None

    def set_condition(self, condition:Tensor):
        if self._pvgt_condition is not None or condition.ndim!=3 or condition.shape[-1]!=self.dim:
            raise RuntimeError('PVGT condition lifecycle/shape')
        self._pvgt_condition=condition.detach()

    def clear_condition(self):
        self._pvgt_condition=None

    def q_delta(self,x:Tensor,step:int):
        if not self.enabled or int(step) not in self.active_steps:
            return None
        if int(step)!=9:
            return super().q_delta(x,step)
        m=self._pvgt_condition
        if m is None or m.shape!=x.shape:
            raise RuntimeError(f'K10 PVGT Q condition mismatch: {None if m is None else tuple(m.shape)} vs {tuple(x.shape)}')
        m=m.to(device=x.device,dtype=x.dtype)
        with torch.no_grad():
            source_rms=m.float().square().mean(-1,keepdim=True).sqrt().clamp_min(1e-8)
            input_rms=x.detach().float().square().mean(-1,keepdim=True).sqrt()
            scaled=m.float()*(self.condition_scale*input_rms/source_rms)
            nonzero=(source_rms>1e-7)
            self.last_condition_stats={'step':9,'input_rms_ratio':float((scaled.square().mean(-1).sqrt()/input_rms.squeeze(-1).clamp_min(1e-8))[nonzero.squeeze(-1)].mean()) if nonzero.any() else 0.,'nonzero_token_fraction':float(nonzero.float().mean())}
        return self.q(x+scaled.to(x.dtype))*self.scale
