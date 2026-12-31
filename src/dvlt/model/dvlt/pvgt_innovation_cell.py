"""Causal late PVGT cell using only newly observed Global-head information at K10."""
from __future__ import annotations
import torch
from torch import Tensor
from .pvgt_late_persistent_cell import PVGTLatePersistentCell

class PVGTInnovationCell(PVGTLatePersistentCell):
    """At K10 replace raw head output with h10-stopgrad(h8), or matched controls.

    ``current`` is exactly the parent raw-accumulation implementation. ``roll``
    shifts only the K8 patch source within each view, preserving its distribution.
    The separate inherited ``mode`` controls whether K8 state persists at K10.
    """
    def __init__(self, *args, source_mode: str = 'innovation', **kwargs):
        if source_mode not in ('innovation', 'current', 'roll'):
            raise ValueError(source_mode)
        super().__init__(*args, **kwargs)
        self.source_mode=source_mode
        self._h8=None

    def clear(self):
        super().clear()
        self._h8=None

    def _roll_h8(self, h: Tensor, tokens_per_view: int, special_tokens: int):
        batch, heads, tokens, dim=h.shape
        if tokens!=self._views*tokens_per_view or tokens_per_view!=special_tokens+self._patches:
            raise RuntimeError('innovation token layout')
        width=self._grid_width;height=self._patches//width
        z=h.reshape(batch,heads,self._views,tokens_per_view,dim)
        special=z[:,:,:,:special_tokens]
        patches=z[:,:,:,special_tokens:].reshape(batch,heads,self._views,height,width,dim)
        shifted=torch.roll(patches,shifts=width//2,dims=4)
        return torch.cat((special,shifted.reshape(batch,heads,self._views,self._patches,dim)),dim=3).reshape_as(h)

    def capture_head_output(self, head_output: Tensor, step: int,
                            tokens_per_view: int, special_tokens: int):
        if step==8 and self.enabled:
            if self._h8 is not None:raise RuntimeError('stale K8 head state')
            self._h8=head_output.detach()
            return super().capture_head_output(head_output,step,tokens_per_view,special_tokens)
        if step==10 and self.enabled:
            if self._h8 is None or self._h8.shape!=head_output.shape:
                raise RuntimeError('K8 head state missing or mismatched')
            if self.source_mode=='current':
                feature=head_output
            else:
                old=self._h8
                if self.source_mode=='roll':old=self._roll_h8(old,tokens_per_view,special_tokens)
                feature=head_output.float()-old.float()
            self._h8=None
            return super().capture_head_output(feature,step,tokens_per_view,special_tokens)
        return super().capture_head_output(head_output,step,tokens_per_view,special_tokens)
