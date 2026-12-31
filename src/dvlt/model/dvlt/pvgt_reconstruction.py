"""12 视图、12 轮的冻结 DVLT + PVGT 适配器。每个实例串行使用。"""
from types import MethodType
from contextlib import contextmanager
import torch
from .pvgt_loop_cells import PVGTLoopCells
from .model import _slice_expand_flatten
from .pvgt_cell_transport import LoopCellTransport
from .pvgt_joint_loop_lora import SharedLateQKVLora

class PatchRegister(SharedLateQKVLora):
    """Share a patch V update and optionally register Q across early steps."""
    def __init__(self,*args,reader,reg_query,query_target="register",**kwargs):
        super().__init__(*args,**kwargs)
        if query_target not in ('register','camera','patch','all'):raise ValueError(query_target)
        self.query_target=query_target
        self.layout=lambda:(reader.views,reader.patches,reader.special)
        del self.k
        if not reg_query:del self.q

    def _delta(self,branch,x,step):
        if not self.enabled or int(step) not in self.active_steps:return None
        if not hasattr(self,branch):return torch.zeros_like(x)
        views,patches,cut=self.layout()
        n=patches+cut
        assert x.ndim==3 and x.shape[1]==views*n and cut>1
        y=x.reshape(-1,n,self.dim)
        active=slice(cut,None)
        if branch=='q':
            active=dict(register=slice(1,cut),camera=slice(0,1),patch=slice(cut,None),all=slice(None))[self.query_target]
        delta=torch.zeros_like(y)
        delta[:,active]=getattr(self,branch)(y[:,active])*self.scale
        return delta.reshape_as(x)


class InferencePatchRegister(PatchRegister):
    """Dense inference only. Skip diagnostic reductions and zero K projection."""
    def k_delta(self,x,step):
        return None

    def add_qv(self,packed,x,step):
        if not self.enabled or int(step) not in self.active_steps:
            return packed
        if not torch.is_inference_mode_enabled() or self.query_target!='register':
            raise RuntimeError('Requires inference mode and register Q')
        views,patches,cut=self.layout()
        n=patches+cut
        assert x.ndim==3 and x.shape[1]==views*n and cut>1
        d=self.dim
        y=x.reshape(-1,n,d)
        # Original deltas are first cast into zeros_like(x) then added to packed.
        result=packed.to(torch.promote_types(packed.dtype,x.dtype),copy=True).contiguous()
        z=result.view(-1,n,3*d)
        z[:,1:cut,:d].add_((self.q(y[:,1:cut])*self.scale).to(x.dtype))
        z[:,cut:,2*d:].add_((self.v(y[:,cut:])*self.scale).to(x.dtype))
        return result

def attach_transport(core,adapter,mode='full',topk=8,depth_budget=.01,stages=(3,7,11),query_temperature=1.0,loop_value=False,value_source="matched",candidate_route="dino",geometry_score=.02,candidate_pool=64,dino_quota=4,cell_geometry_bias=0.0,geometry_value=False):
    if hasattr(core,'pvgt_cell_transport'):
        raise RuntimeError('transport already attached')
    module=LoopCellTransport(embed_dim=int(core.embed_dim),heads=12,cell_dim=32,
                             topk=topk,depth_budget=depth_budget,mode=mode,stages=stages,
                             query_temperature=query_temperature,loop_value=loop_value,value_source=value_source,
                             candidate_route=candidate_route,geometry_score=geometry_score,candidate_pool=candidate_pool,dino_quota=dino_quota,cell_geometry_bias=cell_geometry_bias,geometry_value=geometry_value)
    module=module.to(next(core.parameters()).device)
    core.pvgt_cell_transport=module
    original_encode=core._encode_images
    original_step=core._step
    original_interval=core._interval_step
    original_depth=adapter.depth_features_for_decode
    def encode_with_transport(self,images):
        z=original_encode(images)
        if adapter._anchor is None:raise RuntimeError('PVGT C anchor unavailable after image encoding')
        if module.candidate_route == 'dino':
            height, width = int(images.shape[-2]), int(images.shape[-1])
            if height % 14 or width % 14 or (height // 14) * (width // 14) != int(z.shape[1]):
                raise RuntimeError('DINO patch grid does not match input images')
            module._grid_width_hint = width // 14
        module.initialize(z,adapter._anchor,int(images.shape[0]),int(images.shape[1]),int(self.patch_start_idx))
        return z
    def step_with_transport(self,x,k,rope_pos,B,S,global_kv_indices=None):
        if int(k)==0:module.record_initial(x)
        y=original_step(x,k,rope_pos,B,S,global_kv_indices=global_kv_indices)
        module.record(y,int(k))
        return y
    def interval_with_transport(self,x,t_now,t_next,rope_pos,B,S,*args,**kwargs):
        step=kwargs.get('step_idx')
        if step is None:raise RuntimeError('interval step index required')
        if int(step)==0:module.record_initial(x)
        y=original_interval(x,t_now,t_next,rope_pos,B,S,*args,**kwargs)
        module.record(y,int(step))
        return y
    def depth_with_transport(self,features,B,S,special):
        base=original_depth(features,B,S,special)
        if getattr(module, 'skip_inject', False):
            return base
        return module.inject(base)
    core._encode_images=MethodType(encode_with_transport,core)
    core._step=MethodType(step_with_transport,core)
    core._interval_step=MethodType(interval_with_transport,core)
    adapter.depth_features_for_decode=MethodType(depth_with_transport,adapter)
    return module

@contextmanager
def terminal_inference(adapter,reader):
    if not (torch.is_inference_mode_enabled() and not adapter.training and not reader.training
            and adapter.qkv_memory_intervention=='reset' and adapter.writeback_rule=='normalized_additive'
            and reader.mode=='terminal' and not adapter._trace_enabled
            and getattr(adapter,'_pr_identity_depth',False)):
        raise RuntimeError('Terminal inference requires the verified compact evaluation configuration')
    update=adapter.update_from_heads
    cache=getattr(reader,'cache_cell_kv',False)
    adapter._terminal_inference=True
    adapter._terminal_condition=None
    adapter.update_from_heads=lambda *args,**kwargs:None
    reader.cache_cell_kv=True
    try:
        yield
    finally:
        adapter._terminal_inference=False
        adapter._terminal_condition=None
        adapter.update_from_heads=update
        reader.cache_cell_kv=cache
        reader._projected_cells=None

def make_input(core,images):
    b,s,_,h,w=images.shape
    z=core._encode_images(images)
    reg=core.register_token.expand(b,s,-1,-1).reshape(b*s,core.num_register_tokens,-1)
    cam=_slice_expand_flatten(core.camera_token,b,s)
    x=torch.cat((cam,reg,z),dim=1)
    rope=core._get_rope_positions(b*s,h,w,images.device)
    if getattr(core,"global_kv_selection","uniform") in ("feature_variance","feature_variance_multiview","feature_variance_view_adaptive","feature_variance_redundancy_gate"):
        kv=core._make_feature_global_kv_indices(z,images)
    else:
        kv=core._make_global_kv_indices(h//core.patch_size,w//core.patch_size,s,images.device)
    return x,rope,kv,b,s,h,w



def install(base,checkpoint):
    """在原生主干上安装一次，权重只读，返回增强主干。"""
    device=next(base.parameters()).device
    payload=torch.load(checkpoint,map_location="cpu",weights_only=True)
    if payload["version"]!=1 or hasattr(base,'pvgt_loop_cells'):
        raise ValueError("Unsupported bundle or already installed")
    seed=payload['seed']
    metadata=payload['metadata']
    if metadata['memory_path_interventions']!={'qkv':'reset','depth':'last'}:
        raise ValueError("Unexpected memory path")
    mode = metadata["mode"]
    active_steps = tuple(metadata.get("active_steps") or range(12))
    writeback_rule = metadata.get("writeback_rule", "additive")
    use_depth_readout = bool(metadata.get("use_depth_readout", False))
    if not use_depth_readout:
        raise RuntimeError(f"checkpoint has no cell-to-depth readout: {checkpoint}")
    core = base.to(device).eval()
    attention = core.recurrent_blocks[0].global_attn.attn
    if getattr(attention, "phase_lora", None) is not None:
        raise RuntimeError("unexpected pre-existing Global-attention adapter")
    adapter = PVGTLoopCells(
        embed_dim=int(core.embed_dim), num_heads=int(attention.num_heads),
        head_dim=int(attention.head_dim), mode=mode, seed=seed,
        cell_dim=int(metadata["cell_dim"]),
        cell_rows=int(metadata["cell_grid"][0]), cell_cols=int(metadata["cell_grid"][1]),
        writeback_scale=float(metadata["writeback_scale"]),
        active_steps=active_steps, use_pvgt_norms=bool(metadata["use_pvgt_norms"]),
        qkv_residual_budget=metadata["qkv_residual_budget"],
        writeback_rule=writeback_rule, use_depth_readout=use_depth_readout,
        depth_readout_residual_budget=metadata.get("depth_readout_residual_budget"),
        use_patch_context=bool(metadata.get("use_patch_context", False)),
        context_residual_budget=float(metadata.get("context_residual_budget", 0.10)),
        cell_input_mode=metadata.get("cell_input_mode", "pooled_rgb"),
    ).to(device)
    adapter.load_state_dict(payload["source"], strict=True)
    adapter.set_context_intervention(metadata.get("context_intervention", "aligned"))
    core.pvgt_loop_cells = adapter
    object.__setattr__(attention, "_pvgt_loop_cells_ref", adapter)
    object.__setattr__(adapter, "_q_norm_ref", attention.q_norm)
    object.__setattr__(adapter, "_k_norm_ref", attention.k_norm)
    original_encode = core._encode_images
    def encode_and_initialize(self, images):
        adapter.reset_runtime()
        tokens = original_encode(images)
        adapter.initialize(images, self.patch_size, self.patch_start_idx, tokens)
        return tokens
    core._encode_images = MethodType(encode_and_initialize, core)
    if adapter.depth_readout is not None:
        original_decode = core._decode
        def decode_with_cell_depth(self, features, H, W, B, S, rope_pos, depth_features=None):
            if depth_features is not None:
                raise RuntimeError("unexpected pre-existing depth_features")
            depth_features = adapter.depth_features_for_decode(features, B, S, self.patch_start_idx)
            return original_decode(features, H, W, B, S, rope_pos, depth_features=depth_features)
        core._decode = MethodType(decode_with_cell_depth, core)

    adapter.set_memory_path_interventions('reset','last')
    adapter.depth_features_for_decode=MethodType(lambda self,features,B,S,special:features,adapter)
    adapter._pr_identity_depth=True
    module=attach_transport(core,adapter,mode='terminal',topk=8,depth_budget=.02,query_temperature=4.,candidate_route='dino',geometry_score=.02,candidate_pool=64,dino_quota=4,cell_geometry_bias=0.)
    module.load_state_dict(payload['reader'],strict=True)
    module.skip_inject=False
    loop=InferencePatchRegister(dim=attention.num_heads*attention.head_dim,rank=2,scale=1.,reader=module,reg_query=True,active_steps=(0,1,2)).to(device)
    loop.load_state_dict(payload['loop'],strict=True)
    attention.phase_lora=loop
    return core.requires_grad_(False).eval()


@torch.inference_mode()
def predict_rgb(core,images):
    """输入 CUDA float32 RGB [1,12,3,378,504]，值域 [0,1]，返回未对齐的原始预测。"""
    if images.shape!=(1,12,3,378,504) or images.dtype!=torch.float32 or not images.is_cuda or core.training:
        raise ValueError("Expected 12 float32 CUDA RGB views at 378x504 and an eval model")
    module=getattr(core,'pvgt_cell_transport',None)
    if module is not None:
        module.clear()
        core.pvgt_loop_cells.clear_state()
    from contextlib import nullcontext
    ctx=terminal_inference(core.pvgt_loop_cells,module) if module is not None else nullcontext()
    previous=core.inference_steps
    try:
        with ctx:
            x,rope,kv,b,s,h,w=make_input(core,images)
            core.inference_steps=12
            with torch.autocast('cuda',dtype=torch.bfloat16):
                features=core._solve_inference(x,rope,b,s,global_kv_indices=kv,image_size=(h,w))
                return core._decode(features,h,w,b,s,rope)
    finally:
        core.inference_steps=previous
        if module is not None:
            module.clear()
            core.pvgt_loop_cells.clear_state()
