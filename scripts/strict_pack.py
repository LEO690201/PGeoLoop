from pathlib import Path
import json,torch,sys
root=Path('outputs/strict')
for seed in [43,2026]:
    init=torch.load(root/f'init{seed}.pt',map_location='cpu',weights_only=True)
    previous=None
    for b in ('reader','loop'):
        ck=torch.load(root/f'warm{b}{seed}/state.pt',map_location='cpu',weights_only=False)
        assert len(ck['history'])==1200
        hist=[(r['scene'],r['ids']) for r in ck['history']]
        if previous is not None:assert previous==hist
        previous=hist
        assert set(r[0] for r in hist)==set(json.loads((root/'scan.json').read_text())['fit'])
        if b=='reader':
            assert not torch.equal(init['source']['pixel_encoder.0.weight'],ck['source']['pixel_encoder.0.weight'])
            init['source']=ck['source']
        init[b]=ck['module']
    torch.save(init,root/f'start{seed}.pt')
