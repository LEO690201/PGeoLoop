"""Head-conditioned cross-view RGB-cell transport from fixed DINO patch candidates."""
from __future__ import annotations
import math
import torch
import torch.nn.functional as F
from torch import Tensor,nn


class LoopCellTransport(nn.Module):
    def __init__(self, embed_dim:int=768, heads:int=12, cell_dim:int=32,
                 topk:int=8, depth_budget:float=.01, mode:str='full',
                 stages:tuple[int,...]=(3,7,11), query_temperature:float=1.0,
                 loop_value:bool=False, value_source:str="matched",
                 candidate_route:str="dino", geometry_score:float=.02, candidate_pool:int=64, dino_quota:int=4, cell_geometry_bias:float=0.0, geometry_value:bool=False):
        if value_source not in ("matched","terminal","static","delta","delta_shuffle"):raise ValueError(value_source)
        super().__init__()
        if mode not in ('full','terminal','static','last','early','middle','terminal_shuffle'):
            raise ValueError(mode)
        if not(0<depth_budget<=1) or topk<1 or len(stages)!=3 or query_temperature<=0:
            raise ValueError('transport budget, topk or stages')
        self.embed_dim=embed_dim;self.heads=heads;self.cell_dim=cell_dim
        self.topk=topk;self.depth_budget=depth_budget;self.mode=mode
        # Default preserves all existing checkpoints and training jobs.
        # Opt in only when testing coupled gradients from terminal PVGT readout
        # back into a trainable recurrent Loop adapter.
        self.track_terminal_snapshot_grad=False
        self.query_temperature=float(query_temperature)
        if candidate_route not in ("dino","geometry","hybrid") or geometry_score<0 or candidate_pool<topk or (candidate_route=="hybrid" and not 0<dino_quota<topk) or cell_geometry_bias<0:
            raise ValueError("candidate route")
        self.candidate_route=candidate_route
        self.geometry_score=float(geometry_score)
        self.candidate_pool=candidate_pool
        self.dino_quota=int(dino_quota)
        self.cell_geometry_bias=float(cell_geometry_bias)
        self.pending_geometry=None
        self.geometry_value=bool(geometry_value)
        self.geo_value_proj=nn.Linear(1,cell_dim,bias=False) if geometry_value else None
        if self.geo_value_proj is not None:nn.init.zeros_(self.geo_value_proj.weight)
        self.loop_value=bool(loop_value)
        self.value_source=value_source
        self.attention_probe=None
        self.stages=tuple(stages)
        self.query_from_patch=nn.Linear(embed_dim,heads*cell_dim,bias=False)
        self.query_from_cell=nn.Parameter(torch.eye(cell_dim).repeat(heads,1,1))
        self.key_from_cell=nn.Linear(cell_dim,cell_dim,bias=False)
        self.value_from_cell=nn.Linear(cell_dim,cell_dim,bias=False)
        self.loop_value_proj=nn.Linear(embed_dim,heads*cell_dim,bias=False) if loop_value else None
        if self.loop_value_proj is not None:nn.init.zeros_(self.loop_value_proj.weight)
        self.stage_embed=nn.Parameter(torch.zeros(3,heads,cell_dim))
        self.time_logits=nn.Parameter(torch.zeros(heads,3))
        self.dino_scale=nn.Parameter(torch.tensor(2.0))
        self.depth_readout=nn.Linear(heads*cell_dim,embed_dim,bias=False)
        nn.init.zeros_(self.depth_readout.weight)
        self.clear()

    def clear(self):
        self._projected_cells=None
        self.anchor=None;self.candidates=None;self.dino_scores=None
        self.cell_uv=None;self.geo_values=None;self.grid_width=None
        self.initial=None;self.snapshots={};self.special=None;self.views=None;self.patches=None
        self.last_stats=None

    @staticmethod
    def target_view_indices(views:int,stage:int,device):
        source=torch.arange(views,device=device)
        offset=(1,-1,2)[stage]
        target=(source+offset).clamp(0,views-1)
        same=target==source
        target=torch.where(same,(source-offset).clamp(0,views-1),target)
        return target

    def initialize(self, dino:Tensor, cell_anchor:Tensor, batch:int, views:int, special:int):
        if dino.ndim!=3 or dino.shape[0]!=batch*views:
            raise ValueError(f'DINO shape {tuple(dino.shape)}')
        patches=dino.shape[1]
        if cell_anchor.shape!=(batch,views*(special+patches),self.heads,self.cell_dim):
            raise ValueError(f'cell anchor shape {tuple(cell_anchor.shape)}')
        if self.topk>patches:raise ValueError('topk exceeds patches')
        pending=self.pending_geometry
        self.clear();self.special=special;self.views=views;self.patches=patches
        self.pending_geometry=None
        if self.candidate_route in ("geometry","hybrid"):
            if pending is None:raise RuntimeError("geometry predictions required")
            uv_by_stage,grid_width,cell_uv_by_stage,geo_values_by_stage=pending
            if len(uv_by_stage)!=3 or grid_width<1 or patches%grid_width:
                raise RuntimeError("geometry grid")
            if any(x.shape!=(batch,views,patches,2) for x in uv_by_stage):
                raise RuntimeError("geometry shape")
            if self.cell_geometry_bias:
                if cell_uv_by_stage is None or len(cell_uv_by_stage)!=3 or any(x.shape!=(batch,views,patches,self.heads,2) for x in cell_uv_by_stage):
                    raise RuntimeError("cell geometry shape")
                if self.heads!=12:raise RuntimeError("3x4 cell grid requires 12 heads")
                self.cell_uv=[x.detach() for x in cell_uv_by_stage]
                self.grid_width=grid_width
            if self.geometry_value:
                if geo_values_by_stage is None or len(geo_values_by_stage)!=3 or any(x.shape!=(batch,views,patches,self.heads,1) for x in geo_values_by_stage):
                    raise RuntimeError("geometry value shape")
                self.geo_values=[x.detach() for x in geo_values_by_stage]
        self.anchor=cell_anchor.reshape(batch,views,special+patches,self.heads,self.cell_dim)[:,:,special:].detach()
        z=F.normalize(dino.detach().float().reshape(batch,views,patches,-1),dim=-1)
        candidates=[];scores=[]
        with torch.no_grad():
            for t in range(3):
                target=self.target_view_indices(views,t,z.device)
                target_z=z.index_select(1,target)
                sim=torch.matmul(z,target_z.transpose(-2,-1))
                if self.candidate_route in ("geometry","hybrid"):
                    pool=min(self.candidate_pool,patches)
                    value,index=sim.topk(pool,dim=-1)
                    uv=uv_by_stage[t].to(value.device).float()
                    valid=torch.isfinite(uv).all(dim=-1)
                    dx=(index%grid_width).float()+.5-uv[...,0,None]
                    dy=(index//grid_width).float()+.5-uv[...,1,None]
                    distance=(dx.square()+dy.square()).sqrt()
                    distance=torch.where(valid[...,None],distance,torch.zeros_like(distance))
                    rerank=value-self.geometry_score*distance.clamp(max=10.)
                    if self.candidate_route=="hybrid":
                        # Reserve strong semantic matches, then fill distinct
                        # geometry candidates from the same DINO top64 pool.
                        dino_index=index[...,:self.dino_quota]
                        dino_value=value[...,:self.dino_quota]
                        duplicate=(index[...,None]==dino_index[...,None,:]).any(dim=-1)
                        geo_rank=rerank.masked_fill(duplicate,float("-inf"))
                        geo_chosen=geo_rank.topk(self.topk-self.dino_quota,dim=-1).indices
                        index=torch.cat((dino_index,index.gather(-1,geo_chosen)),dim=-1)
                        value=torch.cat((dino_value,value.gather(-1,geo_chosen)),dim=-1)
                    else:
                        chosen=rerank.topk(self.topk,dim=-1).indices
                        index=index.gather(-1,chosen)
                        value=value.gather(-1,chosen)
                else:
                    value,index=sim.topk(self.topk,dim=-1)
                candidates.append(index);scores.append(value)
        self.candidates=candidates;self.dino_scores=scores

    def set_geometry(self,uv_by_stage:list[Tensor],grid_width:int,cell_uv_by_stage:list[Tensor]|None=None,geo_values_by_stage:list[Tensor]|None=None):
        if self.candidate_route not in ("geometry","hybrid") or self.pending_geometry is not None:
            raise RuntimeError("geometry route state")
        self.pending_geometry=(uv_by_stage,int(grid_width),cell_uv_by_stage,geo_values_by_stage)

    def record_initial(self,x:Tensor):
        if self.initial is None:self.initial=x.detach()[:,self.special:].reshape(-1,self.views,self.patches,self.embed_dim)

    def record(self,x:Tensor,step:int):
        if step in self.stages:
            state=x if self.track_terminal_snapshot_grad and int(step)==self.stages[-1] else x.detach()
            self.snapshots[int(step)]=state[:,self.special:].reshape(-1,self.views,self.patches,self.embed_dim)

    def _message(self,stage:int,patch_state:Tensor,value_state:Tensor|None=None):
        a=self.anchor
        B,S,P,H,C=a.shape
        if patch_state.shape!=(B,S,P,self.embed_dim):raise RuntimeError('patch state shape')
        dynamic=self.query_from_patch(patch_state).reshape(B,S,P,H,C)
        static=torch.einsum('bsphc,hcd->bsphd',a,self.query_from_cell)
        q=F.normalize(dynamic+static+self.stage_embed[stage][None,None,None],dim=-1)
        target=self.target_view_indices(S,stage,a.device)
        tgt=a[:,target]
        b=torch.arange(B,device=a.device)[:,None,None,None]
        s=torch.arange(S,device=a.device)[None,:,None,None]
        if getattr(self,'cache_cell_kv',False) and torch.is_inference_mode_enabled() and not self.training:
            if self._projected_cells is None:
                self._projected_cells=(F.normalize(self.key_from_cell(a),dim=-1),self.value_from_cell(a))
            idx=(b,target[None,:,None,None],self.candidates[stage])
            key,value=(tensor[idx] for tensor in self._projected_cells)
        else:
            chosen=tgt[b,s,self.candidates[stage]]  # [B,S,P,K,target_cell,C]
            key=F.normalize(self.key_from_cell(chosen),dim=-1)
            value=self.value_from_cell(chosen)
        logits=self.query_temperature*torch.einsum('bsphc,bspkdc->bsphkd',q,key)/math.sqrt(C)
        if self.cell_geometry_bias:
            # Each source head represents one spatial RGB cell. Project its
            # frozen native point into the target view and favor target cells
            # at the same predicted location. Invalid projections add no bias.
            uv=self.cell_uv[stage].float()  # [B,S,P,H,2] in patch units
            index=self.candidates[stage]
            cols=(torch.arange(12,device=a.device)%4).float()
            rows=(torch.arange(12,device=a.device)//4).float()
            tx=(index%self.grid_width).float()[...,None]+(cols+.5)/4
            ty=(index//self.grid_width).float()[...,None]+(rows+.5)/3
            dx=tx[:,:,:,None]-uv[...,0,None,None]
            dy=ty[:,:,:,None]-uv[...,1,None,None]
            distance=(dx.square()+dy.square()).sqrt()
            valid=torch.isfinite(uv).all(-1)
            distance=torch.where(valid[...,None,None],distance,torch.zeros_like(distance))
            logits=logits-self.cell_geometry_bias*distance.clamp(max=10.)
        prior=self.dino_scale.clamp(0.,8.)*self.dino_scores[stage]
        logits=logits+prior[:,:,:,None,:,None]
        weight=F.softmax(logits.flatten(-2),dim=-1).reshape_as(logits)
        if self.attention_probe is not None:
            self.attention_probe(stage,weight,logits,prior)
        cell_message=torch.einsum('bsphkd,bspkdc->bsphc',weight,value)
        if self.geo_value_proj is not None:
            cell_message=cell_message+self.geo_value_proj(self.geo_values[stage].to(cell_message.dtype)*10.)
        if self.loop_value_proj is None:
            return cell_message
        # Transport target-view loop content with the patch mass induced by
        # PVGT RGB-cell attention. This is zero-initialized, so the first
        # forward pass exactly matches the RGB-cell-only baseline.
        target_patch=(patch_state if value_state is None else value_state)[:,target]
        loop_value=self.loop_value_proj(target_patch).reshape(B,S,P,H,C)
        chosen_loop=loop_value[b,s,self.candidates[stage]]
        patch_mass=weight.sum(dim=-1)
        loop_message=torch.einsum('bsphk,bspkhc->bsphc',patch_mass,chosen_loop)
        return cell_message+loop_message

    def inject(self,depth_features:Tensor):
        if self.anchor is None or self.initial is None or set(self.snapshots)!=set(self.stages):
            raise RuntimeError('transport input and all loop states required')
        if depth_features.ndim!=3 or depth_features.shape[0]!=self.anchor.shape[0]*self.views:
            raise RuntimeError('depth feature shape')
        final=self.snapshots[self.stages[-1]]
        messages=[]
        for stage,step in enumerate(self.stages):
            if self.mode in ('full','last'):
                source=self.snapshots[step]
            elif self.mode=='terminal':
                source=final
            elif self.mode=='early':
                source=self.snapshots[self.stages[0]]
            elif self.mode=='middle':
                source=self.snapshots[self.stages[1]]
            elif self.mode=='terminal_shuffle':
                source=self.initial+torch.roll(final-self.initial,shifts=1,dims=2)
            else:
                source=self.initial
            if self.value_source in ("delta","delta_shuffle"):
                value_state=final-self.initial
                if self.value_source=="delta_shuffle":
                    generator=torch.Generator(device="cpu").manual_seed(20261215)
                    permutation=torch.randperm(self.patches,generator=generator).to(value_state.device)
                    value_state=value_state.index_select(2,permutation)
            else:
                value_state=(final if self.value_source=="terminal" else self.initial if self.value_source=="static" else source)
            messages.append(self._message(stage,source,value_state))
        if self.mode=='last':
            merged=messages[-1]
        else:
            weight=F.softmax(self.time_logits,dim=-1)
            merged=sum(messages[t]*weight[:,t][None,None,None,:,None] for t in range(3))
        gate = getattr(self, "loop_delta_cell_gate", None)
        if gate is not None:
            merged = gate(merged, final, self.snapshots[self.stages[1]])
        B,S,P,H,C=merged.shape
        delta=self.depth_readout(merged.reshape(B*S,P,H*C)).float()
        baseline=depth_features[:,self.special:].float()
        ratio=(self.depth_budget*baseline.norm(dim=-1,keepdim=True)/
               delta.norm(dim=-1,keepdim=True).clamp_min(1e-8)).clamp(max=1.)
        bounded=delta*ratio
        self.last_stats={'depth_delta_ratio':float((bounded.norm(dim=-1)/baseline.norm(dim=-1).clamp_min(1e-8)).mean().detach()),
                         'depth_clip_fraction':float((ratio<1).float().mean().detach())}
        return torch.cat((depth_features[:,:self.special],
                          depth_features[:,self.special:]+bounded.to(depth_features.dtype)),dim=1)
