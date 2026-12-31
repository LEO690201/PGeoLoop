"""Solv3R-style stationary solver adaptation for a pretrained DVLT core."""
from __future__ import annotations
import math
import torch
from torch import Tensor, nn


class ConstantDepthScaling(nn.Module):
    """Trainable call-independent gate initialized from native K-step means."""
    def __init__(self, initial: Tensor):
        super().__init__()
        value=torch.as_tensor(initial,dtype=torch.float32).detach().reshape(-1).clone()
        if value.numel()==0 or not torch.isfinite(value).all():
            raise ValueError("constant gate initialization must be finite and nonempty")
        self.scale=nn.Parameter(value)

    def forward(self, conditioning: Tensor|None=None) -> Tensor:
        batch=int(conditioning.shape[0]) if conditioning is not None else 1
        return self.scale.unsqueeze(0).expand(batch,-1)


class Solv3RStateAdapter(nn.Module):
    """Inject the original visual state and fix per-scene recurrent-state RMS."""
    def __init__(self,dim:int,rho:float,use_anchor:bool=True,use_rms:bool=True):
        super().__init__()
        if not math.isfinite(float(rho)) or float(rho)<=0:
            raise ValueError(f"rho must be finite and positive, got {rho}")
        self.use_anchor=bool(use_anchor)
        self.use_rms=bool(use_rms)
        self.anchor_norm=nn.LayerNorm(dim,elementwise_affine=False)
        self.anchor_proj=nn.Linear(dim,dim,bias=False)
        nn.init.zeros_(self.anchor_proj.weight)
        self.register_buffer("rho",torch.tensor(float(rho),dtype=torch.float32))
        self.last_pre_rms=None

    def inject(self,state:Tensor,initial_state:Tensor)->Tensor:
        if not self.use_anchor:
            return state
        if state.shape!=initial_state.shape:
            raise ValueError(f"state/anchor shape mismatch: {tuple(state.shape)} vs {tuple(initial_state.shape)}")
        return state+self.anchor_proj(self.anchor_norm(initial_state)).to(state.dtype)

    def normalize(self,state:Tensor,batch_size:int,views:int)->Tensor:
        if not self.use_rms:
            return state
        if state.shape[0]!=batch_size*views:
            raise ValueError(f"expected flattened batch {batch_size*views}, got {state.shape[0]}")
        tokens,dim=state.shape[1:]
        scene=state.reshape(batch_size,views,tokens,dim).float()
        rms=scene.square().mean(dim=(1,2,3),keepdim=True).sqrt().clamp_min(1e-8)
        self.last_pre_rms=rms.detach()
        return (scene*(self.rho.to(state.device)/rms)).reshape_as(state).to(state.dtype)


def mean_native_k_gates(depth_scale:nn.Module,steps:int=12)->Tensor:
    """Average native interval gates over the uniform K-step inference schedule."""
    if steps<2: raise ValueError("steps must be at least 2")
    parameter=next(depth_scale.parameters(),None)
    buffer=next(depth_scale.buffers(),None)
    device=parameter.device if parameter is not None else (buffer.device if buffer is not None else torch.device("cpu"))
    grid=torch.linspace(0,1,steps,device=device,dtype=torch.float32)
    values=[]
    with torch.no_grad():
        for i in range(steps):
            nxt=grid[i+1] if i+1<steps else grid.new_tensor(1.0)
            values.append(depth_scale(torch.stack((grid[i],nxt)).reshape(1,2)).float().squeeze(0))
    return torch.stack(values).mean(0)


def attach_solv3r_stationary(core:nn.Module,rho:float,replace_gates:bool=True,
                              use_anchor:bool=True,use_rms:bool=True)->Solv3RStateAdapter:
    """Replace time-conditioned gates by K12 means and attach state normalization."""
    if getattr(core,"solv3r_state_adapter",None) is not None:
        raise RuntimeError("Solv3R adapter is already attached")
    if getattr(core,"recurrence_mode",None)!="gated" or getattr(core,"_shared_blocks",False) is not True:
        raise ValueError("requires shared gated recurrent blocks")
    if getattr(core,"time_conditioning",None)!="interval" or getattr(core,"k_sampling",None)!="linspace":
        raise ValueError("requires interval-conditioned linspace DVLT")
    if len(core.recurrent_blocks)!=1: raise ValueError("expected exactly one shared recurrent block")
    block=core.recurrent_blocks[0]
    if replace_gates:
        for name in ("frame_attn","global_attn"):
            branch=getattr(block,name)
            if branch.depth_scale is None: raise ValueError(f"{name} has no native depth gate")
            branch.depth_scale=ConstantDepthScaling(mean_native_k_gates(branch.depth_scale,12))
    adapter=Solv3RStateAdapter(int(core.camera_token.shape[-1]),rho,use_anchor=use_anchor,use_rms=use_rms)
    adapter.to(device=core.camera_token.device)
    adapter.train(core.training)
    core.solv3r_state_adapter=adapter
    core._solv3r_anchor_override=None
    return adapter
