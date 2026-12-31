from pathlib import Path
import numpy as np,json,torch
root=Path('outputs/strict')
data={}
grid=list(range(0,9001,1000))
for t in range(4):
    rows=list(map(json.loads,(root/f'dev0_{t}.jsonl').read_text().splitlines()))
    assert len(rows)==32
    for r in rows:
        assert r['dev'] and r['steps']==grid
        k=r['ds'],r['scene'],r['seed']
        assert k not in data
        data[k]=[r['metrics'][f'{u}_12']['pointmap_depth_inlier_5cm']*100 for u in grid]
scores={}
for ds in ['scan','phone']:
    arr=np.array([v for k,v in data.items() if k[0]==ds])
    assert arr.shape==(64,len(grid)) and np.isfinite(arr).all()
    scores[ds]=arr.mean(0).tolist()
scores['mean']=np.mean(list(scores.values()),0).tolist()
u=grid[np.argmax(scores['mean'])]
print(scores,u)
for seed in (43,2026):
    prev=None
    payload=torch.load(root/f'start{seed}.pt',map_location='cpu',weights_only=True)
    for branch in ['reader','loop']:
        p=root/f'{branch}{seed}'
        h=torch.load(p/'state.pt',map_location='cpu',weights_only=False)['history']
        ids=[(r['scene'],r['ids']) for r in h]
        assert len(ids)==9000 and (prev is None or prev==ids)
        prev=ids
        for offset,ds in enumerate(('scan','phone')):
            split=json.loads((root/f'{ds}.json').read_text())
            assert set(r[0] for r in ids[offset::2])==set(split['fit'])
        if u:payload[branch]=torch.load(p/f'u{u}.pt',map_location='cpu',weights_only=True)
    payload['joint_updates']=u
    torch.save(payload,root/f'joint{u}_seed{seed}.pt')
(root/'selected.json').write_text(json.dumps(dict(grid=grid,scores=scores,updates=u)))
