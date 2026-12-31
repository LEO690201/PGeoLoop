from pathlib import Path
import hashlib,json,os,torch
from dvlt.model.dvlt.pvgt_reconstruction import PVGTLoopCells,LoopCellTransport,InferencePatchRegister
root=Path("outputs/strict")
def rank(s):return hashlib.sha256(('pg30:'+s).encode()).hexdigest()
def split_scan():
    index=json.loads((Path(os.environ['PGEOL_SCANNET_INDEX']) / 'train_val.json').read_text())['sensors']
    scans=sorted(k for k,v in index.items() if v['split']=='train')
    rooms=sorted({s.split('_')[0] for s in scans},key=rank)
    dev=rooms[:32]
    val=sorted(k for k,v in index.items() if v['split']=='val')
    fit=[s for s in scans if s.split('_')[0] not in dev]
    assert len(scans)==1201 and len(val)==312 and not set(rooms)&{s.split('_')[0] for s in val}
    assert not set(fit)&set(val)
    return dict(fit=fit,dev=[min(s for s in scans if s.split('_')[0]==r) for r in dev],val=val)
def init(seed):
    torch.manual_seed(seed)
    steps=list(range(12))
    meta=dict(mode='recurrent',cell_dim=32,cell_grid=[3,4],active_steps=steps,writeback_scale=1.,
              use_pvgt_norms=True,qkv_residual_budget=None,writeback_rule='normalized_additive',
              use_depth_readout=True,cell_input_mode='pooled_rgb',memory_path_interventions={'qkv':'reset','depth':'last'})
    source=PVGTLoopCells(768,12,64,'recurrent',seed,active_steps=tuple(steps),use_pvgt_norms=True,
                         writeback_rule='normalized_additive',use_depth_readout=True)
    reader=LoopCellTransport(mode='terminal',topk=8,depth_budget=.02,query_temperature=4.)
    loop=InferencePatchRegister(dim=768,rank=2,scale=1.,reader=reader,reg_query=True,active_steps=(0,1,2))
    torch.save(dict(version=1,seed=seed,metadata=meta,source=source.state_dict(),reader=reader.state_dict(),loop=loop.state_dict()),root/f'init{seed}.pt')
if __name__=='__main__':
    split=split_scan()
    print({k:len(v) for k,v in split.items()})
    (root/'scan.json').write_text(json.dumps(split))
    for seed in (43,2026):init(seed)
