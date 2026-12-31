import torch
from dvlt.model.dvlt.pvgt_joint_loop_lora import SharedLateQKVLora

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
        active=slice(None) if getattr(self,'all_values',False) else slice(cut,None)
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
