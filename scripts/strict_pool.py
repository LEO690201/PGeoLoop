from data.scannetpp_iphone_stream import *
from concurrent.futures import ThreadPoolExecutor,as_completed
import os,hashlib
root=Path('outputs/strict')
ids=sorted(set((root/'train.txt').read_text().split()))
t=int(os.environ['SLURM_ARRAY_TASK_ID'])
assert len(ids)==856 and not set(ids)&set(Path('data/manifests/nvs_sem_val_1226.txt').read_text().split())
def inspect(s):
    p=ROOT/s/'iphone'
    info=dict(scene=s)
    try:
        assert (p/'depth.bin').stat().st_size>0
        m=json.loads((p/'pose_intrinsic_imu.json').read_text())
        cap=cv2.VideoCapture(str(p/'rgb.mkv'))
        n=min(len(m),int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        cap.release()
        info['n']=n
        poses=np.asarray([m[f'frame_{i:06d}']['aligned_pose'] for i in range(n)]).reshape(n,4,4)
        info['span']=float(np.linalg.norm(np.ptp(poses[:,:3,3],axis=0)))
        assert n>=600 and np.isfinite(poses).all() and info['span']<100
    except Exception as e:info['error']=repr(e)[:100]
    return info
with ThreadPoolExecutor(5) as pool,open(root/f'pool{t}.jsonl','w') as f:
    for task in as_completed([pool.submit(inspect,s) for s in ids[t::3]]):
        print(json.dumps(task.result()),file=f,flush=True)
