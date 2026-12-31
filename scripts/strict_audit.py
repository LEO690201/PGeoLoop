from data.scannetpp_iphone_stream import *
from concurrent.futures import ThreadPoolExecutor
cv2.setNumThreads(1)
val=set(Path('data/manifests/nvs_sem_val_1226.txt').read_text().split())
def inspect(p):
    a=p/'iphone'
    info=dict(scene=p.name,val=p.name in val,sem=(p/'scans/segments_anno.json').exists())
    try:
        m=json.loads((a/'pose_intrinsic_imu.json').read_text())
        cap=cv2.VideoCapture(str(a/'rgb.mkv'))
        n=min(len(m),int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),len(depth_offsets(a/'depth.bin')))
        cap.release()
        info['n']=n
        pose=np.array([m[f'frame_{i:06d}']['aligned_pose'] for i in range(n)]).reshape(n,4,4)
        info['span']=float(np.linalg.norm(np.ptp(pose[:,:3,3],axis=0)))
        if n<12: raise ValueError(n)
        windows=[]
        for k in range(2):
            end=min(n,1200)
            ids=np.linspace(end*(2+k)//4,end*(3+k)//4-1,12,dtype=int)
            if p.name in val or k==0:
                w=read_window(p.name,ids)
                info['valid'+str(k)]=float((w['depth_m']>.05).mean())
            windows.append(ids.tolist())
        info['windows']=windows
    except Exception as e:info['error']=str(e)[:120]
    return info
with ThreadPoolExecutor(8) as pool,open('outputs/strict/audit.jsonl','w') as out:
    for r in pool.map(inspect,sorted(ROOT.iterdir(),key=lambda p:(p.name not in val,p.name))):
        print(json.dumps(r),file=out,flush=True)
