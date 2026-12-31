"""Anchored PVGT head cells driven by adjacent DVLT loop attention innovations."""
from __future__ import annotations
import math
import torch
from torch import Tensor, nn

class HeadInnovationCells(nn.Module):
    """Per-head PVGT cell to QKV, with non-accumulating loop innovations.

    Dense Global attention only. The frozen orthogonal 64x4 projection is
    shared across the three interventions; 12 heads each train 4x32, 32x4,
    and 4x192 matrices: exactly 12,288 parameters without biases.
    """
    def __init__(self, heads:int=12, head_dim:int=64, cell_dim:int=32,
                 rank:int=4, cell_budget:float=.02, qkv_budget:float=.02,
                 mode:str='aligned', seed:int=20261222):
        super().__init__()
        if (heads,head_dim,cell_dim,rank)!=(12,64,32,4):
            raise ValueError('DVLT/PVGT head-cell shape contract')
        if not (0<cell_budget<=1 and 0<qkv_budget<=1):
            raise ValueError('positive intervention budgets required')
        if mode not in ('aligned','delta_zero','spatial_roll'):
            raise ValueError('unknown head innovation mode')
        self.heads=heads
        self.head_dim=head_dim
        self.cell_dim=cell_dim
        self.rank=rank
        self.cell_budget=float(cell_budget)
        self.qkv_budget=float(qkv_budget)
        self.mode=mode
        generator=torch.Generator(device='cpu').manual_seed(seed)
        random=torch.randn(heads,head_dim,rank,generator=generator)
        orth=torch.linalg.qr(random).Q
        self.register_buffer('fixed_projection',orth,persistent=True)
        self.innovation_to_cell=nn.Parameter(torch.empty(heads,rank,cell_dim))
        self.cell_down=nn.Parameter(torch.empty(heads,cell_dim,rank))
        self.qkv_up=nn.Parameter(torch.zeros(heads,rank,3*head_dim))
        nn.init.normal_(self.innovation_to_cell,std=1/math.sqrt(rank))
        nn.init.normal_(self.cell_down,std=1/math.sqrt(cell_dim))
        self.condition:Tensor|None=None
        self.last_stats=None
        if sum(p.numel() for p in self.parameters())!=12288:
            raise RuntimeError('trainable parameter count changed')

    def clear(self):
        self.condition=None
        self.last_stats=None

    def clear_condition(self):
        self.condition=None

    def prepare(self,anchor:Tensor,previous:Tensor,older:Tensor,
                special_tokens:int):
        if self.condition is not None:
            raise RuntimeError('condition not cleared')
        if anchor.ndim!=5 or anchor.shape[-2:]!=(12,32):
            raise RuntimeError('PVGT anchor shape')
        B,S,P,H,_=anchor.shape
        expected=(B,H,S*(P+special_tokens),self.head_dim)
        if previous.shape!=expected or older.shape!=expected:
            raise RuntimeError(f'head history shape: {tuple(previous.shape)}, {tuple(older.shape)} vs {expected}')
        def patches(x):
            return x.reshape(B,H,S,P+special_tokens,self.head_dim)[:,:,:,special_tokens:,:].permute(0,2,3,1,4)
        innovation=patches(previous.detach())-patches(older.detach())
        if self.mode=='delta_zero':
            innovation=torch.zeros_like(innovation)
        if self.mode=='spatial_roll':
            innovation=innovation.roll(1,dims=2)
            anchor=anchor.roll(1,dims=2)
        with torch.autocast(device_type=anchor.device.type,enabled=False):
            source=torch.einsum('bsphd,hdr->bsphr',innovation.float(),self.fixed_projection.float())
            raw=torch.tanh(torch.einsum('bsphr,hrc->bsphc',source,self.innovation_to_cell.float()))
            radius=self.cell_budget*anchor.detach().float().norm(dim=-1,keepdim=True)
            ratio=(radius/raw.norm(dim=-1,keepdim=True).clamp_min(1e-8)).clamp(max=1.)
            cell=anchor.float()+raw*ratio
        if special_tokens:
            special=cell.new_zeros((B,S,special_tokens,H,self.cell_dim))
            cell=torch.cat((special,cell),dim=2)
        self.condition=cell.reshape(B,S*(P+special_tokens),H,self.cell_dim)
        self.last_stats={
            'mode':self.mode,
            'cell_budget':self.cell_budget,
            'cell_clip_fraction':float((ratio<1).float().mean().detach()),
            'cell_delta_to_anchor_mean':float((raw.mul(ratio).norm(dim=-1)/anchor.detach().float().norm(dim=-1).clamp_min(1e-8)).mean().detach()),
            'innovation_rms':float(innovation.detach().float().square().mean().sqrt()),
        }

    def add_qv(self,packed:Tensor,x:Tensor,step:int):
        if int(step) not in (8,9,10):
            return packed
        if self.condition is None or self.condition.shape!=(packed.shape[0],packed.shape[1],self.heads,self.cell_dim):
            raise RuntimeError('head-cell condition lifecycle/shape')
        B,N,_=packed.shape
        base=packed.reshape(B,N,3,self.heads,self.head_dim).permute(0,1,3,2,4).float()
        with torch.autocast(device_type=packed.device.type,enabled=False):
            hidden=torch.einsum('bnhc,hcr->bnhr',self.condition.float(),self.cell_down.float())
            raw=torch.einsum('bnhr,hrd->bnhd',hidden,self.qkv_up.float()).reshape(B,N,self.heads,3,self.head_dim)
            base_norm=base.detach().norm(dim=(-1,-2),keepdim=True)
            raw_norm=raw.norm(dim=(-1,-2),keepdim=True)
            ratio=(self.qkv_budget*base_norm/raw_norm.clamp_min(1e-8)).clamp(max=1.)
            delta=raw*ratio
        self.last_stats['qkv_clip_fraction']=float((ratio<1).float().mean().detach())
        self.last_stats['qkv_delta_ratio']=float((delta.norm(dim=(-1,-2))/base_norm.squeeze(-1).squeeze(-1).clamp_min(1e-8)).mean().detach())
        return packed+delta.permute(0,1,3,2,4).reshape(B,N,3*self.heads*self.head_dim).to(packed.dtype)

    def q_delta(self,x:Tensor,step:int):
        raise RuntimeError('head innovation cells require dense Global attention')
    def v_delta(self,x:Tensor,step:int):
        raise RuntimeError('head innovation cells require dense Global attention')
    def k_delta(self,x:Tensor,step:int):
        return None
    def o_delta(self,x:Tensor,step:int):
        return None

class HeadOutputHistory(nn.Module):
    """Capture detached pre-merge Global head outputs, with no Value changes."""
    def __init__(self):
        super().__init__()
        self.outputs:list[Tensor]=[]
    def clear(self):
        self.outputs.clear()
    def modify_value(self,v:Tensor,step:int,tokens_per_view:int,special_tokens:int):
        return v
    def capture_head_output(self,head_output:Tensor,step:int,tokens_per_view:int,special_tokens:int):
        if self.outputs and step<=self.outputs[-1][0]:
            raise RuntimeError('non-increasing loop head-output capture')
        self.outputs.append((int(step),head_output.detach()))
        if len(self.outputs)>2:self.outputs.pop(0)
    def previous_two(self,step:int):
        if len(self.outputs)!=2 or self.outputs[-1][0]!=step-1 or self.outputs[-2][0]!=step-2:
            raise RuntimeError(f'missing adjacent Global head outputs before step {step}')
        return self.outputs[-1][1],self.outputs[-2][1]
