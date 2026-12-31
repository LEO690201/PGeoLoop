"""Causal gated geometry transfer from the 8th Global head output to step 9 Value."""
from __future__ import annotations
import math
import torch
import torch.nn.functional as F
from torch import Tensor,nn
class PVGTGeometryRecurrentWriter(nn.Module):
    def __init__(self,heads:int=12,head_dim:int=64,rank:int=8,mode:str='history',value_budget:float=.02,geometry_scale:float=10.):
        super().__init__()
        if mode not in ('history','history_roll','current') or not 0<value_budget<=1 or geometry_scale<=0:raise ValueError('writer mode/budget/scale')
        self.heads=heads;self.head_dim=head_dim;self.rank=rank;self.mode=mode;self.value_budget=value_budget;self.geometry_scale=geometry_scale
        self.down=nn.Parameter(torch.empty(heads,head_dim,rank))
        self.up=nn.Parameter(torch.zeros(heads,rank,head_dim))
        nn.init.normal_(self.down,std=1/math.sqrt(head_dim))
        self.use_geometry=True
        self._gate=None;self._previous=None;self.last_stats=None
    def clear(self):
        self._gate=None;self._previous=None;self.last_stats=None
    def prepare(self,geometry:Tensor,special:int):
        if self._gate is not None:raise RuntimeError('previous geometry not cleared')
        if geometry.ndim!=5 or geometry.shape[-2:]!=(self.heads,1):raise RuntimeError('geometry cell shape')
        B,S,P,H,_=geometry.shape
        if special<0:raise RuntimeError('special count')
        zeros=geometry.new_zeros((B,S,special,H,1))
        self._gate=torch.cat((zeros,geometry.detach()),dim=2).reshape(B,S*(special+P),H,1).permute(0,2,1,3).contiguous()
    def modify_value(self,v:Tensor,step:int,tokens_per_view:int,special_tokens:int):
        if step!=8:return v
        if self._gate is None or self._gate.shape!=v.shape[:-1]+(1,):raise RuntimeError('writer geometry layout')
        if tokens_per_view<=special_tokens:raise RuntimeError('writer token layout')
        if self.mode in ('history','history_roll'):
            if self._previous is None or self._previous.shape!=v.shape:raise RuntimeError('8th head output unavailable')
            feature=self._previous
            if self.mode=='history_roll':
                batch,heads,tokens,dim=feature.shape
                if tokens%tokens_per_view or tokens_per_view<=special_tokens:raise RuntimeError('roll layout')
                views=tokens//tokens_per_view
                grouped=feature.reshape(batch,heads,views,tokens_per_view,dim)
                feature=torch.cat((grouped[:,:,:,:special_tokens],torch.roll(grouped[:,:,:,special_tokens:],shifts=1,dims=3)),dim=3).reshape_as(feature)
        else:feature=v.detach()
        with torch.autocast(device_type=v.device.type,enabled=False):
            h=F.layer_norm(feature.float(),(self.head_dim,))
            hidden=torch.tanh(torch.einsum('bhnd,hdr->bhnr',h,self.down.float()))
            raw=torch.einsum('bhnr,hrd->bhnd',hidden,self.up.float())
            gate=self._gate.float()*self.geometry_scale if self.use_geometry else torch.zeros_like(self._gate.float())
            raw=raw*gate
            ratio=(self.value_budget*v.detach().float().norm(dim=-1,keepdim=True)/raw.norm(dim=-1,keepdim=True).clamp_min(1e-8)).clamp(max=1.)
            delta=raw*ratio
        result=v+delta.to(v.dtype)
        self.last_stats={'value_delta_ratio':float((delta.norm(dim=-1)/v.detach().float().norm(dim=-1).clamp_min(1e-8)).mean().detach()),'value_clip_fraction':float((ratio<1).float().mean().detach()),'geometry_nonzero_fraction':float((self._gate!=0).float().mean().detach()),'value_changed_fraction':float((result!=v).float().mean().detach())}
        return result
    def capture_head_output(self,head_output:Tensor,step:int,tokens_per_view:int,special_tokens:int):
        if step==7:
            if self._gate is None or self._gate.shape!=head_output.shape[:-1]+(1,):raise RuntimeError('capture layout')
            self._previous=head_output.detach()
