"""Batch conversion and forward evaluation shared by training and evaluation."""
from __future__ import annotations
import torch
from dvlt.common.constants import DataField
from dvlt.common.rays import compute_world_rays
from dvlt.model.dvlt.model import _slice_expand_flatten

def move(batch,device):
    return {k:(v.to(device,non_blocking=True) if isinstance(v,torch.Tensor) else v) for k,v in batch.items()}


def add_rays(batch):
    h,w=batch[DataField.IMAGES].shape[-2:]
    batch[DataField.WORLD_RAYS]=compute_world_rays(batch[DataField.EXTRINSICS_C2W],batch[DataField.INTRINSICS],h,w)
    return batch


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


def predict(core,batch,k):
    images=batch[DataField.IMAGES]
    x,rope,kv,b,s,h,w=make_input(core,images)
    if getattr(core,"global_kv_redundancy_last",None) is not None:
        print(f"GATM_REDUNDANCY_GATE score={core.global_kv_redundancy_last:.6f} threshold={core.global_kv_redundancy_threshold:.6f} compressed={core.global_kv_redundancy_last >= core.global_kv_redundancy_threshold}", flush=True)
    core.inference_steps=int(k)
    with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
        feature=core._solve_inference(x,rope,b,s,global_kv_indices=kv,image_size=(h,w))
        return core._decode(feature,h,w,b,s,rope)
