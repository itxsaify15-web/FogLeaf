import csv, json, hashlib, math
from pathlib import Path
from collections import Counter
run=Path(__file__).resolve().parent
root=run.parents[1]
def rows(p):
    with (run/p).open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def digest(p):return hashlib.sha256((run/p).read_bytes()).hexdigest()
hashes=json.loads((run/'sha256.json').read_text())
for p,h in hashes.items():assert hashlib.sha256((root/p).read_bytes()).hexdigest()==h,p
print(len(hashes),'Drive checksums matched')
config=json.loads((run/'config.json').read_bytes())
assert digest('verified.csv')==config['manifest']
manifest=rows('verified.csv')
for field in ('group','sha224rgb'):
    assert len({r[field] for r in manifest})==len({(r[field],r['split']) for r in manifest})
truth={r['path']:r for r in manifest if r['split']=='test'}
print(Counter(r['split'] for r in manifest))
summary=rows('../summary.csv')
assert len(summary)==40
files={}
for r in summary:
    p="controlled/predictions_"+r['density']+"_"+r['auto']+".csv"
    if p not in files:files[p]=rows(p)
    data=[d for d in files[p] if d['arm']==r['arm']]
    assert len(data)==len(truth) and {d['path'] for d in data}==set(truth)
    unique={}
    for d in data:
        t=truth[d['path']]
        assert d['true']==t['label'] and d['group']==t['group']
        if not d['group'].startswith('unknown:'):unique.setdefault(d['group'],d)
    if r['subset']=='one_per_group':data=list(unique.values())
    tp=Counter(d['true'] for d in data if d['true']==d['pred'])
    y=Counter(d['true'] for d in data)
    pred=Counter(d['pred'] for d in data)
    f1=sum(2*tp[k]/(v+pred[k]) for k,v in y.items())/len(y)
    assert len(data)==int(r['n']) and sum(tp.values())==int(r['correct'])
    assert math.isclose(f1,float(r['macro_f1'])) and math.isclose(sum(tp.values())/len(data),float(r['accuracy']))
print(sum(map(len,files.values())),'predictions checked. Accuracy and macro-F1 match all 40 rows.')
import torch
from torchvision.models import efficientnet_b0
torch.set_num_threads(2)
model=efficientnet_b0(weights=None,num_classes=12)
for arm in ('baseline','fog'):
    hist=rows(arm+'_history.csv')
    state=torch.load((root/'demo' if arm=='fog' else run)/(arm+'_best.pt'),weights_only=True,map_location='cpu')
    model.load_state_dict(state['model'],strict=True)
    assert state['labels']==config['labels']
    assert len(hist)==8
    assert state['epoch']==int(max(hist,key=lambda h:float(h['val_macro_f1']))['epoch'])
    print(arm,'best epoch',state['epoch'])
print('Both best checkpoints loaded and selection epochs matched.')
