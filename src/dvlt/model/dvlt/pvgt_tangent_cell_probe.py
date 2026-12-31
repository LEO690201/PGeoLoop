"""Inference-only tangent update diagnostic for saturated late PVGT cells."""
import torch
import torch.nn.functional as F
from .pvgt_late_persistent_cell import PVGTLatePersistentCell


class PVGTTangentCellProbe(PVGTLatePersistentCell):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.write_rule='radial'
        self.max_angle=.2

    def capture_head_output(self,head_output,step,tokens_per_view,special_tokens):
        if step!=10 or self.write_rule=='radial' or not self.enabled:
            return super().capture_head_output(head_output,step,tokens_per_view,special_tokens)
        if self.write_rule not in ('tangent','reverse'):
            raise ValueError(self.write_rule)
        patch=self._patch_heads(head_output,tokens_per_view,special_tokens).detach().float()
        if self.mode=='far_roll':
            width=self._grid_width;height=self._patches//width
            patch=torch.roll(patch.reshape(*patch.shape[:2],height,width,self.heads,self.head_dim),shifts=width//2,dims=3).reshape_as(patch)
        previous=self._state
        hidden=torch.tanh(torch.einsum('bsphd,hdr->bsphr',F.layer_norm(patch,(self.head_dim,)),self.down.float()))
        candidate=torch.einsum('bsphr,hrc->bsphc',hidden,self.up.float())
        cap=self.cell_budget*self._anchor.norm(dim=-1,keepdim=True)
        residual=previous-self._anchor
        proposal=residual+candidate
        ratio=(cap/proposal.norm(dim=-1,keepdim=True).clamp_min(1e-8)).clamp(max=1.)
        radial=self._anchor+proposal*ratio
        radius=residual.norm(dim=-1,keepdim=True)
        normal=residual/radius.clamp_min(1e-8)
        tangent=candidate-(candidate*normal).sum(dim=-1,keepdim=True)*normal
        if self.write_rule=='reverse':tangent=-tangent
        tangent_norm=tangent.norm(dim=-1,keepdim=True)
        tangent_unit=tangent/tangent_norm.clamp_min(1e-8)
        angle=(tangent_norm/cap.clamp_min(1e-8)).clamp(max=self.max_angle)
        direction=normal*torch.cos(angle)+tangent_unit*torch.sin(angle)
        tangent_state=self._anchor+cap*F.normalize(direction,dim=-1)
        mask=(radius>=.9*cap)&(radius>1e-8)&(cap>1e-8)
        self._state=torch.where(mask,tangent_state,radial)
        with torch.no_grad():
            self._write_stats.append({'step':step,'cell_clip_fraction':float((ratio<1).float().mean()),
                'cell_preclip_ratio':float((proposal.norm(dim=-1)/self._anchor.norm(dim=-1).clamp_min(1e-8)).mean()),
                'cell_state_movement_ratio':float(((self._state-previous).norm(dim=-1)/self._anchor.norm(dim=-1).clamp_min(1e-8)).mean()),
                'tangent_coverage':float(mask.float().mean()),
                'tangent_angle':float(torch.where(mask,angle,torch.zeros_like(angle)).sum()/mask.sum().clamp_min(1)),
                'candidate_tangent_fraction':float((tangent_norm/candidate.norm(dim=-1,keepdim=True).clamp_min(1e-8)).mean())})
