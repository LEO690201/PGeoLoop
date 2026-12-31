"""Small shared QKV update active only while late PVGT cells interact with DVLT."""
import math
from torch import nn


class LowRank(nn.Module):
    def __init__(self, dim, rank):
        super().__init__()
        self.down=nn.Linear(dim,rank,bias=False)
        self.up=nn.Linear(rank,dim,bias=False)
        nn.init.kaiming_uniform_(self.down.weight,a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)

    def forward(self,x):
        return self.up(self.down(x))


class SharedLateQKVLora(nn.Module):
    def __init__(self,dim=768,rank=2,scale=1.0,active_steps=(8,9,10,11)):
        super().__init__()
        self.dim,self.rank,self.scale=dim,rank,scale
        self.active_steps=tuple(active_steps)
        self.last_stats=None
        self.enabled=True
        self.q=LowRank(dim,rank)
        self.k=LowRank(dim,rank)
        self.v=LowRank(dim,rank)

    def _delta(self,branch,x,step):
        return getattr(self,branch)(x)*self.scale if self.enabled and int(step) in self.active_steps else None

    def q_delta(self,x,step): return self._delta('q',x,step)
    def k_delta(self,x,step): return self._delta('k',x,step)
    def v_delta(self,x,step): return self._delta('v',x,step)
    def o_delta(self,x,step): return None

    def add_qv(self,packed,x,step):
        if not self.enabled or int(step) not in self.active_steps:return packed
        d=self.dim
        import torch
        dq=self.q_delta(x,step);dv=self.v_delta(x,step)
        with torch.no_grad():
            self.last_stats={'step':int(step),'q_ratio':float((dq.float().norm(dim=-1)/packed[...,:d].float().norm(dim=-1).clamp_min(1e-8)).mean()),'v_ratio':float((dv.float().norm(dim=-1)/packed[...,2*d:].float().norm(dim=-1).clamp_min(1e-8)).mean())}
        return torch.cat((packed[...,:d]+dq,packed[...,d:2*d],packed[...,2*d:]+dv),dim=-1)
