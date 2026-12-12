"""Recompute two video prediction rules using cached frame logits or frozen adapter."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from src.adapter import GenDAdapter

R=Path(__file__).resolve().parents[1];O=R/'results_paired_analysis'
rows=[]
for seed in (2026,2027,2028):
 cp=torch.load(R/f'runs_final/uniform_seed{seed}/best.pt',map_location='cpu',weights_only=False)
 model=GenDAdapter.from_pretrained_head(torch.from_numpy(cp['head_weight']),torch.from_numpy(cp['head_bias']),
     bottleneck=int(cp['config']['model']['bottleneck']),dropout=float(cp['config']['model']['dropout']),
     scale_init=float(cp['config']['model']['scale_init']))
 model.load_state_dict(cp['state_dict']);model.eval()
 with torch.inference_mode():
  for condition,cache_name,feature_key,logit_key in [('clean','blur_k9','features_original','base_logits'),('blur_1111','blur_k9','features_blur','base_logits_blur'),('jpeg_1111','jpeg_q30','features_blur','base_logits_blur'),('resize_1111','resize_25','features_blur','base_logits_blur')]:
   with np.load(R/f'artifacts/features_{cache_name}.npz',allow_pickle=False) as cache:
    ix=np.array([i for i,v in enumerate(cache['video_ids']) if cp['split_by_video'][str(v)]=='test'])
    features=cache[feature_key][ix];base_logits=cache[logit_key][ix]
   base=torch.from_numpy(base_logits)
   adapted=model(torch.from_numpy(features))[0]
   for method,logits in [('GenD',base),('Uniform_Adapter',adapted)]:
    mean_logit_class=(logits.mean(1).argmax(-1)).numpy()
    mean_probability=logits.softmax(-1)[...,1].mean(-1).numpy()
    probability_class=(mean_probability>=.5).astype(int)
    rows.append(dict(seed=seed,condition=condition,model=method,videos=len(ix),
      disagreement_count=int((mean_logit_class!=probability_class).sum()),
      disagreement_rate=float((mean_logit_class!=probability_class).mean()),
      rule_a='argmax of mean frame logits',rule_b='mean frame fake probability >= 0.5'))
pd.DataFrame(rows).to_csv(O/'corrected_frame_rule_disagreement.csv',index=False)
print(pd.DataFrame(rows).to_string(index=False))
