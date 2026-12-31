from pathlib import Path
import json,hashlib,math
root=Path('outputs/strict')
def rank(s):return hashlib.sha256(('pg30:'+s).encode()).hexdigest()
v={r['scene']:r for r in map(json.loads,(root/'audit.jsonl').read_text().splitlines()) if r['val']}
a={r['scene']:r for p in root.glob('pool*.jsonl') for r in map(json.loads,p.read_text().splitlines())}
assert set(a)==set((root/'train.txt').read_text().split()) and len(a)==856
assert set(v)==set(Path('data/manifests/nvs_sem_val_1226.txt').read_text().split()) and len(v)==50
assert not set(a)&set(v)
good=sorted([s for s,r in a.items() if 'error' not in r and math.isfinite(r['span'])],key=rank)
assert len(good)>700
split=dict(fit={s:a[s]['n'] for s in good[32:]},dev=good[:32],val={s:v[s]['windows'] for s in sorted(v)},bad_pose=[s for s in v if v[s]['span']>=100],excluded=[a[s] for s in sorted(a) if s not in good])
print({k:len(t) for k,t in split.items()})
(root/'phone.json').write_text(json.dumps(split,sort_keys=True))
