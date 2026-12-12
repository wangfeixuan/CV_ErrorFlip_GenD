"""Frozen same-checkpoint HDA inference; run from the CV project root."""
import csv
import json
from pathlib import Path
import numpy as np
import torch
from src.train_hda import (load_hda_features, ReliabilityAdapter,
    evaluation_suites, compose_pattern_batch, TYPE_BLUR, TYPE_JPEG, TYPE_RESIZE)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results_hda_controlled'
OUT.mkdir(exist_ok=True)
data = load_hda_features(ROOT/'artifacts/features_blur_k9.npz',
                         ROOT/'artifacts/features_jpeg_q30.npz',
                         ROOT/'artifacts/features_resize_25.npz')
device = torch.device('cpu')
clean = torch.from_numpy(data['clean']).to(device)
degs = {t: torch.from_numpy(data['degradations'][n]).to(device) for t,n in
        [(TYPE_BLUR,'blur'),(TYPE_JPEG,'jpeg'),(TYPE_RESIZE,'resize')]}
rows=[]
checks=[]
for seed in (2026,2027,2028):
    cp_path=ROOT/f'runs_hda/hda_learned_seed{seed}/best.pt'
    cp=torch.load(cp_path,map_location='cpu',weights_only=False)
    assert cp['method']=='hda_learned' and cp['seed']==seed
    cfg=cp['config']['model']
    model=ReliabilityAdapter(clean.shape[-1],int(cfg['bottleneck']),
         float(cfg['dropout']),float(cfg['scale_init']),int(cfg['reliability_hidden']))
    model.load_state_dict(cp['state_dict'],strict=True)
    model.eval()
    ix=np.array([i for i,v in enumerate(data['video_ids']) if cp['split_by_video'][str(v)]=='test'])
    assert len(ix)==78
    groups=set(str(data['group_ids'][i]) for i in ix)
    assert len(groups)==52
    suites={'clean':torch.zeros((1,4),dtype=torch.long),**evaluation_suites(device)}
    with torch.inference_mode():
      for suite,patterns in suites.items():
       for mask_id,pattern in enumerate(patterns):
        mixed=compose_pattern_batch(clean[ix],{t:v[ix] for t,v in degs.items()},pattern[None,:].expand(len(ix),-1))
        adapted=model.adapter(mixed)
        logits=model.head(adapted)
        frames=logits.softmax(-1)[...,1]
        entropy=-(logits.softmax(-1)*logits.log_softmax(-1)).sum(-1)
        inv=1/(entropy+0.05)
        weights={'uniform':torch.full_like(frames,.25),
                 'confidence':inv/inv.sum(-1,keepdim=True),
                 'learned':model.scorer(adapted).squeeze(-1).softmax(-1)}
        for method,w in weights.items():
         probs=(frames*w).sum(-1).numpy()
         for j,i in enumerate(ix):
          row=dict(seed=seed,suite=suite,mask_id=mask_id,
              mask=''.join(str(int(x)) for x in pattern.tolist()),method=method,
              video_id=str(data['video_ids'][i]),group_id=str(data['group_ids'][i]),
              label=int(data['label_index'][i]),probability=float(probs[j]),
              prediction=int(probs[j]>=.5))
          row.update({f'p{k+1}':float(frames[j,k]) for k in range(4)})
          row.update({f'w{k+1}':float(w[j,k]) for k in range(4)})
          rows.append(row)
       if suite!='clean':
        actual=np.mean([int(r['prediction']==r['label']) for r in rows if r['seed']==seed and r['suite']==suite and r['method']=='learned'])
        old=json.loads((ROOT/f'runs_hda/hda_learned_seed{seed}/eval_{suite}.json').read_text())['adapter_mean_accuracy']
        checks.append(dict(seed=seed,suite=suite,videos=len(ix),groups=len(groups),masks=len(patterns),
                           events=len(ix)*len(patterns),reproduced=actual,historical=old,delta=actual-old,
                           passed=abs(actual-old)<1e-7))
keys=list(rows[0]);
with (OUT/'controlled_predictions.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
with (OUT/'reproducibility_checks.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(checks[0]));w.writeheader();w.writerows(checks)
print('rows',len(rows),'checks',checks)
