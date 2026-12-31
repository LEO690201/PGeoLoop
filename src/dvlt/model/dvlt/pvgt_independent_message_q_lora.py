"""Independent PVGT-message Q direction at K10 alongside shared K9-K11 QKV LoRA."""
from __future__ import annotations
import torch
from torch import Tensor
from torch.nn import functional as F
from .pvgt_joint_loop_lora import SharedLateQKVLora, LowRank

class PvgtIndependentMessageQSharedLora(SharedLateQKVLora):
    def __init__(self, *, condition_scale:float=.1, condition_mode:str='aligned', **kwargs):
        super().__init__(**kwargs)
        if condition_scale<=0 or condition_scale>1 or condition_mode not in ('aligned','patch_shuffle','view_mean'):
            raise ValueError('PVGT independent Q condition contract')
        self.condition_scale=float(condition_scale)
        self.condition_mode=condition_mode
        self.q_message=LowRank(self.dim,self.rank)
        self._pvgt_condition:Tensor|None=None
        self.last_condition_stats=None

    def set_condition(self,condition:Tensor):
        if self._pvgt_condition is not None or condition.ndim!=3 or condition.shape[-1]!=self.dim:
            raise RuntimeError('PVGT independent Q condition lifecycle/shape')
        self._pvgt_condition=condition.detach()

    def clear_condition(self):
        self._pvgt_condition=None

    def q_delta(self,x:Tensor,step:int):
        base=SharedLateQKVLora.q_delta(self,x,step)
        if base is None or int(step)!=9:return base
        m=self._pvgt_condition
        if m is None or m.shape!=x.shape:
            raise RuntimeError(f'K10 PVGT independent Q mismatch: {None if m is None else tuple(m.shape)} vs {tuple(x.shape)}')
        m=m.to(device=x.device,dtype=x.dtype)
        with torch.no_grad():
            source_rms=m.float().square().mean(-1,keepdim=True).sqrt()
            input_rms=x.detach().float().square().mean(-1,keepdim=True).sqrt()
            scaled=m.float()*(self.condition_scale*input_rms/source_rms.clamp_min(1e-8))
            valid=(source_rms.squeeze(-1)>1e-7)
        message=self.q_message(scaled.to(x.dtype))*self.scale
        combined=base+message
        with torch.no_grad():
            b=base.detach().float();q=combined.detach().float();z=message.detach().float()
            if valid.any():
                base_norm=b.norm(dim=-1).clamp_min(1e-8)
                msg_ratio=(z.norm(dim=-1)/base_norm)[valid].mean()
                orth=(z-F.cosine_similarity(z,b,dim=-1).unsqueeze(-1)*z.norm(dim=-1,keepdim=True)*F.normalize(b,dim=-1)).norm(dim=-1)
                orth_ratio=(orth/base_norm)[valid].mean()
                cosine=F.cosine_similarity(b,q,dim=-1)[valid].mean()
                input_ratio=(scaled.square().mean(-1).sqrt()/input_rms.squeeze(-1).clamp_min(1e-8))[valid].mean()
                self.last_condition_stats={'step':9,'input_rms_ratio':float(input_ratio),'nonzero_token_fraction':float(valid.float().mean()),'message_to_base_q_ratio':float(msg_ratio),'orthogonal_to_base_q_ratio':float(orth_ratio),'base_vs_combined_q_cosine':float(cosine)}
            else:
                self.last_condition_stats={'step':9,'input_rms_ratio':0.,'nonzero_token_fraction':0.,'message_to_base_q_ratio':0.,'orthogonal_to_base_q_ratio':0.,'base_vs_combined_q_cosine':1.}
        return combined
