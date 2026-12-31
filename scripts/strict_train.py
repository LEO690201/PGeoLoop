"""Equal-source joint training with synchronized branch sampling."""
import random,cv2,shutil
from concurrent.futures import ThreadPoolExecutor
from pgeoloop_common import *
from train_utils import add_rays,make_input,move
from types import SimpleNamespace
from pvgt_scannet_data import build_scannet,SensorReader,scannet_window_ids
domain='joint'
root=Path('outputs/strict')
branch=os.environ.get('CONTROL') or ('reader' if T<2 else 'loop')
windows={'loop':(0,1,2),'allE':(0,1,2),'allL':(8,9,10),'middle':(4,5,6),'late':(8,9,10)}
def scan_window(sampler,scan,index):
    ids=scannet_window_ids(sampler,scan,random.Random(S*10000000+index))
    with np.load(sampler['cache']/'frames'/(scan+'.npz')) as z:
        w=SensorReader(sampler['raw'],sampler['index'],scan).multiview(ids,offsets=z['offsets'])
    w['intrinsics']=np.repeat(w['intrinsics'][None],12,axis=0)
    return w
@cli(config_path=str(Path(__file__).resolve().parents[1]/'src/dvlt/config/experiments'),config_name='dvlt',version_base=None)
def main(config):
    device=Accelerator(mixed_precision='bf16').device
    assert torch.cuda.get_device_name()==os.environ.get('PGEOL_GPU_NAME','NVIDIA A100-SXM4-80GB')
    torch.manual_seed(S)
    cv2.setNumThreads(1)
    sampler,_,val=build_scannet(config,12,S)
    sampler['window_style']='stratified_full_scan_12'
    patches=972
    scan=json.loads((root/'scan.json').read_text())
    scenes=scan['fit']
    assert set(scenes)<=set(sampler['choices']) and not set(scenes)&set(val.scans)
    warm=os.environ.get("WARM")=="1"
    if not warm:
        counts=json.loads((root/'phone.json').read_text())['fit']
        phone=sorted(counts)
    n=int(os.environ.get('UPDATES','1200' if warm else '9000'))
    if branch not in ('reader','loop') and not warm:
        n=json.loads((root/'selected.json').read_text())['updates']
    def cycle(items,offset):
        return sum([np.random.default_rng(S+offset+1000003*e).permutation(items).tolist() for e in range(n//len(items)+1)],[])[:n]
    order=cycle(scenes,17) if warm else [s for pair in zip(cycle(scenes,70301),cycle(phone,90503)) for s in pair][:n]
    def uncached(j):
        scene=order[j]
        if warm or j%2==0:return scan_window(sampler,scene,(0 if warm else 500000)+j)
        start=random.Random(S*10000000+500000+j).randrange(counts[scene]-599)
        ids=np.linspace(start,start+599,12,dtype=int)
        try:return read_window(scene,ids)
        except RuntimeError as e:
            if not str(e).startswith(('RGB frame ','RGB seek landed')):raise
            print('fallback',scene,j,flush=True)
            return read_window(scene,np.linspace(0,599,12,dtype=int))
    from strict_cache import cached
    def fetch(j):
        return cached(root,S,warm,j,order[j],lambda:uncached(j))
    dest=root/(('warm' if warm else '')+branch+str(S))
    dest.mkdir(exist_ok=True)
    bundle=root/(('init' if warm else 'start')+str(S)+'.pt')
    m=instantiate(config.model,load_patch_embed_weights=False)
    m.load_pretrained(os.environ.get('PGEOL_BASE_MODEL','nvidia/dvlt'),revision='c4e33d824c3f997d39bb9cbbde4e2cc4f1dd8846',strict=True)
    core=m.model.to(device).eval().requires_grad_(False)
    att=core.recurrent_blocks[0].global_attn.attn
    if branch=='reader':
        core=install(core,bundle)
        att.phase_lora=None
        module=core.pvgt_cell_transport
        lr=1.e-4 if warm else 1.e-5
        if warm:
            # Keep the RGB cell anchor differentiable only during encoder initialization.
            original=module.initialize
            def anchor(z,a,b,v,c):
                original(z,a,b,v,c)
                module.anchor=a.reshape(b,v,-1,module.heads,module.cell_dim)[:,:,c:]
            module.initialize=anchor
    else:
        layout=SimpleNamespace(views=12,patches=patches,special=core.patch_start_idx)
        module=PatchRegister(reader=layout,reg_query=True,query_target='all' if branch.startswith('all') else 'register',dim=768,rank=2,scale=1.,active_steps=windows[branch]).to(device)
        module.all_values=branch.startswith('all')
        if warm or branch=='loop':
            module.load_state_dict(torch.load(bundle,map_location='cpu',weights_only=True)['loop'])
        else:
            prior=torch.load(root/f'warm{branch}{S}/state.pt',map_location='cpu',weights_only=False)
            assert len(prior['history'])==1200
            module.load_state_dict(prior['module'])
        att.phase_lora=module
        lr=1e-4
    module.requires_grad_(True)
    assert sum(p.numel() for p in core.parameters() if p.requires_grad)==(605349 if branch=='reader' else 6144)
    params=list(module.parameters())
    if warm and branch=='reader':
        src=core.pvgt_loop_cells
        for layer in (src.pixel_encoder,src.pixel_input_norm):
            params+=list(layer.requires_grad_(True).parameters())
    opt=torch.optim.AdamW(params,lr=lr,weight_decay=1e-4)
    ck=dest/'state.pt'
    hist=[]
    if ck.exists():
        payload=torch.load(ck,map_location='cpu',weights_only=False)
        assert payload['order']==order[:len(payload['order'])] and payload['base']==sha(bundle)
        module.load_state_dict(payload['module'])
        if warm and branch=='reader':src.load_state_dict(payload['source'])
        opt.load_state_dict(payload['optimizer'])
        hist=payload['history']
    assert [h['scene'] for h in hist]==order[:len(hist)]
    def update(scene,w):
        batch=add_rays(move(make_batch(scene,w),device))
        if branch=='reader':
            module.clear()
            core.pvgt_loop_cells.clear_state()
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            z,rope,kv,b,s,h,width=make_input(core,batch[DataField.IMAGES])
            assert s==12 and z.shape[1]==patches+core.patch_start_idx
            core.inference_steps=12
            z=core._solve_inference(z,rope,b,s,global_kv_indices=kv,image_size=(h,width))
            raw=core._decode(z,h,width,b,s,rope)
        gtbatch,p=g.metric_preprocess(m,batch,raw,keep_direct_grad=True)
        pred=p[PredictionField.WORLD_POINTS_DIRECT].float()
        gt=gtbatch[DataField.WORLD_POINTS].float()
        valid=gtbatch[DataField.POINT_MASKS].bool() & (gt.norm(dim=-1)>0)
        loss=((pred-gt).norm(dim=-1)/gt.norm(dim=-1).clamp_min(1e-8))[valid].mean()
        assert torch.isfinite(loss)
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        if warm and branch=='reader' and len(hist)==1:
            assert src.pixel_encoder[0].weight.grad.abs().sum()>0
        assert grad>0
        opt.step()
        return dict(scene=scene,ids=w['frame_ids'].tolist(),loss=loss.item(),grad=grad.item())
    if n==0:
        torch.save(module.state_dict(),dest/'u0.pt')
    with ThreadPoolExecutor(6) as pool:
      todo={}
      for i in range(len(hist),len(order)):
        for j in range(i,min(i+10,len(order))):
            if j not in todo:todo[j]=pool.submit(fetch,j)
        if i>=6000:opt.param_groups[0]["lr"]=lr*(0.3 if i<8000 else 0.1)
        hist.append(update(order[i],todo.pop(i).result()))
        if len(hist)%25==0 or len(hist) in (1,2,len(order)):
            print(domain,branch,S,len(hist),hist[-1],flush=True)
            torch.save(dict(source=src.state_dict() if warm and branch=='reader' else None,module=module.state_dict(),optimizer=opt.state_dict(),order=order,base=sha(bundle),history=hist),dest/'temp.pt')
            (dest/'temp.pt').replace(ck)
            if len(hist)%1000==0:
                torch.save(module.state_dict(),dest/'weights.tmp')
                (dest/'weights.tmp').replace(dest/f'u{len(hist)}.pt')
if __name__=='__main__':main()
