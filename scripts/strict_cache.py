"""Store the exact RGB grid consumed by make_batch and preserve native calibration."""
from pathlib import Path
import os,cv2
import numpy as np

def cached(root,seed,warm,j,scene,fn):
    folder=root/'grid_cache'/str(seed)/('warm' if warm else 'joint')/str(j//500)
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/f'{j}_{scene}.npz'
    if not path.exists():
        w=fn()
        _,h,b,_=w['rgb'].shape
        height=max(14,round(h*504/b/14)*14)
        assert height==378
        sx,sy=504/b,height/h
        resize=np.array([[sx,0,(sx-1)/2],[0,sy,(sy-1)/2],[0,0,1]],dtype=np.float32)
        w['intrinsics']=np.stack([resize@k for k in w['intrinsics']])
        w['rgb']=np.stack([cv2.resize(im,(504,height),interpolation=cv2.INTER_AREA) for im in w['rgb']])
        tmp=path.with_suffix(f'.{os.getpid()}.{os.environ.get("SLURM_JOB_ID","local")}.tmp.npz')
        np.savez(tmp,**{k:w[k] for k in ('rgb','depth_m','intrinsics','camera_to_world','frame_ids')})
        tmp.replace(path)
        return w
    with np.load(path) as z:return dict(z)
