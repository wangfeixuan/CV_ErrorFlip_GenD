"""Select paired demo cases from observed event and video-level states."""
from pathlib import Path
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parents[1];O=R/'results_paired_analysis'
d=pd.read_csv(O/'paired_predictions.csv',dtype={'mask':str});d['mask']=d['mask'].str.zfill(4)
p=pd.read_csv(O/'position_sensitivity.csv')
x=d.merge(p[['seed','condition','video_id','G_position_flip','A_position_flip','G_strict_worst_accuracy','A_strict_worst_accuracy','G_mean_mask_accuracy','A_mean_mask_accuracy']],on=['seed','condition','video_id'],validate='many_to_one')
rules={
 'gend_degradation_error_recovered':x.G_correct_clean&~x.G_correct&x.A_correct,
 'position_flip_stably_corrected':x.G_position_flip&x.A_strict_worst_accuracy,
 'adapter_clean_correct_degraded_wrong':x.A_correct_clean&~x.A_correct,
 'adapter_new_error':x.G_correct&~x.A_correct,
 'both_stably_correct':x.G_strict_worst_accuracy&x.A_strict_worst_accuracy,
 'both_stably_wrong':(x.G_mean_mask_accuracy==0)&(x.A_mean_mask_accuracy==0)}
cases=[]
for name,flag in rules.items():
 v=x[flag].copy();v['seed_frequency']=v.groupby(['condition','video_id']).seed.transform('nunique')
 v=v.sort_values(['seed_frequency','video_id','mask'],ascending=[False,True,True]).drop_duplicates(['condition','video_id','seed']).head(3)
 v['case_type']=name;cases.append(v)
out=pd.concat(cases,ignore_index=True)
out[['case_type','seed','condition','video_id','label','mask','seed_frequency','base_probability','adapter_probability','G_pred','A_pred','G_position_flip','A_position_flip','G_strict_worst_accuracy','A_strict_worst_accuracy']].to_csv(O/'demo_case_candidates.csv',index=False)
summary=p.groupby('condition').agg({k:['mean','std'] for k in ['G_position_flip','A_position_flip','G_strict_worst_accuracy','A_strict_worst_accuracy','G_mean_mask_accuracy','A_mean_mask_accuracy','stable_correction','newly_unstable']})
summary.columns=['_'.join(k) for k in summary.columns];summary.reset_index().to_csv(O/'position_sensitivity_summary.csv',index=False)
print(out.groupby('case_type').size().to_string())
