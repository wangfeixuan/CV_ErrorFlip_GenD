"""Frozen HDA inference on the historical validation split only."""
from pathlib import Path
import csv
import numpy as np
import torch
from src.train_hda import load_hda_features,ReliabilityAdapter,evaluation_suites,compose_pattern_batch,TYPE_BLUR,TYPE_JPEG,TYPE_RESIZE

R=Path(__file__).resolve().parents[1];O=R/'results_disagreement_gating';O.mkdir(exist_ok=True)
data=load_hda_features(R/'artifacts/features_blur_k9.npz',R/'artifacts/features_jpeg_q30.npz',R/'artifacts/features_resize_25.npz')
clean=torch.from_numpy(data['clean']);degs={t:torch.from_numpy(data['degradations'][n]) for t,n in [(TYPE_BLUR,'blur'),(TYPE_JPEG,'jpeg'),(TYPE_RESIZE,'resize')]}
rows=[]
for seed in (2026,2027,2028):
 cp=torch.load(R/f'runs_hda/hda_learned_seed{seed}/best.pt',map_location='cpu',weights_only=False)
 assert cp['seed']==seed and cp['method']=='hda_learned'
 cfg=cp['config']['model'];model=ReliabilityAdapter(clean.shape[-1],int(cfg['bottleneck']),float(cfg['dropout']),float(cfg['scale_init']),int(cfg['reliability_hidden']))
 model.load_state_dict(cp['state_dict'],strict=True);model.eval()
 ix=np.array([i for i,v in enumerate(data['video_ids']) if cp['split_by_video'][str(v)]=='validation'])
 assert len(ix)==78 and len(set(map(str,data['group_ids'][ix])))==60
 suites={'clean':torch.zeros((1,4),dtype=torch.long),**evaluation_suites(torch.device('cpu'))}
 with torch.inference_mode():
  for suite,patterns in suites.items():
   for mask_id,pat in enumerate(patterns):
    mixed=compose_pattern_batch(clean[ix],{t:v[ix] for t,v in degs.items()},pat[None,:].expand(len(ix),-1))
    adapted=model.adapter(mixed);logits=model.head(adapted);frames=logits.softmax(-1)[...,1]
    entropy=-(logits.softmax(-1)*logits.log_softmax(-1)).sum(-1);inv=1/(entropy+.05)
    weights={'uniform':torch.full_like(frames,.25),'confidence':inv/inv.sum(-1,keepdim=True),'learned':model.scorer(adapted).squeeze(-1).softmax(-1)}
    for method,w in weights.items():
     probs=(frames*w).sum(-1).numpy()
     for j,i in enumerate(ix):
      row=dict(seed=seed,suite=suite,mask_id=mask_id,mask=''.join(str(int(z)) for z in pat),method=method,
               video_id=str(data['video_ids'][i]),group_id=str(data['group_ids'][i]),label=int(data['label_index'][i]),
               probability=float(probs[j]),prediction=int(probs[j]>=.5))
      row.update({f'p{k+1}':float(frames[j,k]) for k in range(4)})
      row.update({f'w{k+1}':float(w[j,k]) for k in range(4)})
      rows.append(row)
with (O/'validation_predictions.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print('validation rows',len(rows))
