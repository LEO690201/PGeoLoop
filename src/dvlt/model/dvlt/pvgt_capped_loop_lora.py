"""Shared late-loop LoRA with a per-token trust region on Q/V writes."""
import torch
from .pvgt_joint_loop_lora import SharedLateQKVLora


class CappedSharedLateQKVLora(SharedLateQKVLora):
    def __init__(self, dim=768, rank=2, scale=1.0, active_steps=(8, 9, 10), q_cap=0.05, v_cap=0.15):
        super().__init__(dim=dim, rank=rank, scale=scale, active_steps=active_steps)
        if not (0 < q_cap < 1 and 0 < v_cap < 1):
            raise ValueError('caps must be in (0, 1)')
        self.q_cap=float(q_cap)
        self.v_cap=float(v_cap)

    @staticmethod
    def _limit(delta, base, cap):
        base_norm=base.detach().float().norm(dim=-1,keepdim=True).clamp_min(1e-8)
        delta_norm=delta.float().norm(dim=-1,keepdim=True).clamp_min(1e-8)
        factor=(cap*base_norm/delta_norm).clamp(max=1.)
        return delta*factor.to(delta.dtype), factor

    def add_qv(self,packed,x,step):
        if not self.enabled or int(step) not in self.active_steps:
            return packed
        d=self.dim
        base_q,base_k,base_v=packed[...,:d],packed[...,d:2*d],packed[...,2*d:]
        raw_q=self.q_delta(x,step)
        raw_v=self.v_delta(x,step)
        dq,q_factor=self._limit(raw_q,base_q,self.q_cap)
        dv,v_factor=self._limit(raw_v,base_v,self.v_cap)
        with torch.no_grad():
            self.last_stats={
                'step':int(step),
                'q_ratio':float((dq.float().norm(dim=-1)/base_q.float().norm(dim=-1).clamp_min(1e-8)).mean()),
                'v_ratio':float((dv.float().norm(dim=-1)/base_v.float().norm(dim=-1).clamp_min(1e-8)).mean()),
                'q_clip_fraction':float((q_factor<1).float().mean()),
                'v_clip_fraction':float((v_factor<1).float().mean()),
                'q_cap':self.q_cap,'v_cap':self.v_cap,
            }
        return torch.cat((base_q+dq,base_k,base_v+dv),dim=-1)
