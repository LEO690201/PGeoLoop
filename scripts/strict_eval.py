from pgeoloop_common import *
@cli(config_path=str(Path(__file__).resolve().parents[1]/'src/dvlt/config/experiments'),config_name='dvlt',version_base=None)
def main(config):
    device=Accelerator(mixed_precision='bf16').device
    assert torch.cuda.get_device_name()==os.environ.get('PGEOL_GPU_NAME','NVIDIA A100-SXM4-80GB')
    m=instantiate(config.model,load_patch_embed_weights=False)
    m.load_pretrained(os.environ.get('PGEOL_BASE_MODEL','nvidia/dvlt'),revision='c4e33d824c3f997d39bb9cbbde4e2cc4f1dd8846',strict=True)
    m.model.to(device).eval()
    bundle=Path(f'outputs/strict/start{S}.pt')
    core=install(m.model,bundle)
    reader,adapter=core.pvgt_cell_transport,core.pvgt_loop_cells
    loop=core.recurrent_blocks[0].global_attn.attn.phase_lora
    initial=torch.load(bundle,map_location='cpu',weights_only=True)
    root=Path('outputs/strict')
    phase=os.environ.get('PHASE','dev')
    steps=list(map(int,os.environ.get('CHECKS','0,1000,2000,3000,4000,5000,6000').replace(':',',').split(',')))
    assert phase in ('dev','final')
    sampler,_,val=build_scannet(config,12,S)
    sampler['window_style']='stratified_full_scan_12'
    phone=json.loads((root/'phone.json').read_text())
    sv=json.loads((root/'scan.json').read_text())
    dev={x.split('_')[0] for x in sv['dev']}|set(phone['dev'])
    assert not dev&set(phone['val']) and not dev&{x.split('_')[0] for x in val.scans}
    if phase=='final':
        u=json.loads((root/'selected.json').read_text())['updates']
        steps=[u]
        native=instantiate(config.model,load_patch_embed_weights=False)
        native.load_pretrained(os.environ.get('PGEOL_BASE_MODEL','nvidia/dvlt'),revision='c4e33d824c3f997d39bb9cbbde4e2cc4f1dd8846',strict=True)
        native.model.to(device).eval()
    def inputs():
        if phase=='dev':
            for scene in phone['dev'][T//2::2]:
                yield 'phone',scene,0,lambda scene=scene:read_window(scene,np.linspace(0,299,12,dtype=int))
        else:
            for scene,windows in phone['val'].items():
                yield 'phone',scene,W,lambda scene=scene,ids=windows[W-1]:read_window(scene,ids)
        for scene in sv['val' if phase=='final' else 'dev'][T//2::2]:
            yield 'scan',scene,0,lambda scene=scene:scan_window(sampler,scene)
    tuned={u:{a:torch.load(root/f'{a}{S}/u{u}.pt',map_location='cpu',weights_only=True) if u else initial[a] for a in ['reader','loop']} for u in steps}
    def aligned(row,k,b,p,valid,e):
        gt=b[DataField.WORLD_POINTS].float()
        extra['ir']=float(((e/gt.norm(dim=-1).clamp_min(1e-8))[valid]<.03).float().mean())
    path=root/f'{phase}{steps[0]}_{T}.jsonl'
    prev=path.read_text().splitlines() if path.exists() else []
    from concurrent.futures import ThreadPoolExecutor
    import cv2
    cv2.setNumThreads(1)
    rows=list(inputs())
    with torch.inference_mode(),path.open('a') as f,ThreadPoolExecutor(4) as pool:
        todo={}
        for i,(ds,scene,window,fn) in enumerate(rows):
            if i<len(prev):
                old=json.loads(prev[i])
                assert old['scene']==scene and old['steps']==steps
                continue
            for j in range(i,min(i+6,len(rows))):
                if j not in todo:todo[j]=pool.submit(rows[j][3])
            w=todo.pop(i).result()
            row=dict(scene=scene,sequence=scene,batch=make_batch(scene,w))
            scores={}
            for u in steps:
                reader.load_state_dict(tuned[u]['reader'])
                loop.load_state_dict(tuned[u]['loop'])
                for k in ((12,14,16) if phase=='final' else (12,)):
                    reader.clear()
                    adapter.clear_state()
                    reader.stages=(3,7,k-1)
                    extra={}
                    with terminal_inference(adapter,reader):
                        rec=g.evaluate_geometry(m,core,[row],device,steps=(k,),after_aligned=aligned)[str(k)]['records'][0]
                    scores[f'{u}_{k}']=dict(rec,**extra)
                    if phase=='final':
                        extra={}
                        rec=g.evaluate_geometry(native,native.model,[row],device,steps=(k,),after_aligned=aligned)[str(k)]['records'][0]
                        scores[f'n{k}']=dict(rec,**extra)
            dg=hashlib.sha256(b''.join(w[key].tobytes() for key in ('rgb','depth_m','intrinsics','camera_to_world'))).hexdigest()
            f.write(json.dumps(dict(digest=dg,ds=ds,scene=scene,dev=scene.split('_')[0] in dev,win=window,seed=S,steps=steps,ids=w['frame_ids'].tolist(),metrics=scores),allow_nan=False)+'\n')
            f.flush()
            if i%10==0:print(i,scene,flush=True)
if __name__=='__main__':main()
